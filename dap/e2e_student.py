"""Depth student trained by DAgger toward the frozen teacher
(docs/e2e_student_design.md).

The student sees only the `pixels` observation: our arm's `proprio` (31) and
the last three delivered head-camera depth frames. The frozen teacher
(dap.teacher.load_teacher) labels every visited state from
`info["privileged"]`, which is latency-matched to the student's newest frame.

  - Round 0: the teacher drives; every step is stored with its label.
  - Rounds 1..R: the student drives (deterministically), the teacher labels,
    the steps join the dataset, and the student is refitted on all of it,
    continuing from its weights (DAgger, Ross et al. 2011).
  - The dataset is capped (`Dataset.cap` steps): past it, the oldest student
    round is dropped; round 0 and the newest round are always kept (Ours).
    Each episode's depth frames are stored once, as float16.

Three networks share the depth encoder: `StudentNet` (arch "stack", no
memory), `SpatialSoftmaxNet` (arch "spatial", the stack with spatial-softmax
keypoints instead of flatten) and `RecurrentStudentNet` (arch "gru", a GRU
over the episode, trained on whole episodes from a zero state, as it runs).
The published-style variants `PublishedStyleSpatialNet` ("spatial_pub") and
`PublishedStyleStackNet` ("stack_pub") change the input, layers and
hold-until-frame (section 7g).

    student = load_student("results/student/<run>/ckpt_round5.pt")
    student.reset()                  # at the start of every episode
    action = student(obs)            # a policy for dap.policy_eval (obs_mode "pixels")
"""

import gc
import queue
import threading
import time

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F

from dap.camera import HeadCameraConfig
from dap.envs.dap_env import FRAME_STACK, PRIVILEGED_DIM, PROPRIO_DIM, DapEnv

EPS = 1e-8
NO_LABEL = -2  # palm pixel count when the label is not rendered
CLIP_OBS = 10.0  # as for the teacher's observations (dap.teacher)


# -- network -------------------------------------------------------------------

class _DepthEncoder(nn.Module):
    """The shared input encoder (docs/e2e_student_design.md, section 2): a CNN
    on the 3-frame depth stack divided by z_far (0 = no return stays 0),
    concatenated with proprio normalized by frozen statistics (round 0's)
    and clipped to +-10."""

    arch = None
    hold_until_frame = False  # act (and train) only once a frame has arrived

    def __init__(self, proprio_mean, proprio_std, z_far, shape):
        super().__init__()
        self.shape, self.z_far = tuple(shape), float(z_far)
        self.register_buffer("p_mean", th.as_tensor(proprio_mean, dtype=th.float32))
        self.register_buffer("p_std", th.as_tensor(proprio_std, dtype=th.float32))
        self.cnn = self._make_cnn()
        with th.no_grad():
            self.n_features = (self.image_features(th.zeros(1, FRAME_STACK, *self.shape)).shape[1]
                               + PROPRIO_DIM)

    def _make_cnn(self):
        return nn.Sequential(
            nn.Conv2d(FRAME_STACK, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten())

    def normalize(self, depth):
        """depth (N, 3, H, W) metres -> the CNN's input."""
        return depth / self.z_far

    def image_features(self, x):
        """x (N, 3, H, W) = `normalize(depth)` -> (N, F)."""
        return self.cnn(x)

    def encode(self, depth, proprio):
        """depth (N, 3, H, W) metres, proprio (N, 31) raw -> (N, n_features)."""
        p = th.clamp((proprio - self.p_mean) / self.p_std, -CLIP_OBS, CLIP_OBS)
        return th.cat([self.image_features(self.normalize(depth)), p], dim=1)

    def config(self):
        return dict(arch=self.arch, proprio_mean=self.p_mean.cpu().numpy(),
                    proprio_std=self.p_std.cpu().numpy(), z_far=self.z_far, shape=self.shape)


class StudentNet(_DepthEncoder):
    """The frame-stack CNN with no memory: the encoder, then an MLP 256-256
    to 7 actions in (-1, 1) (tanh). With `aux_mean`/`aux_std`, also a pose
    head on the same encoder (training only): MLP 256 to the `aux_targets`
    kind of AUX_TARGETS ("relative": the 15 `pose_targets`; "world": the 12
    world-frame partner values), normalized by those statistics. With
    `aux_mask`, the pose head's copy of the normalized proprio is zeroed on
    that fraction of training samples (the action head always gets it)."""

    arch, recurrent = "stack", False
    act_fn = nn.ReLU  # the hidden layers' activation

    def __init__(self, proprio_mean, proprio_std, z_far, shape, aux_mean=None, aux_std=None,
                 aux_targets="relative", aux_mask=0.0):
        super().__init__(proprio_mean, proprio_std, z_far, shape)
        self.aux_targets, self.aux_mask = aux_targets, float(aux_mask)
        self.mlp = nn.Sequential(nn.Linear(self.n_features, 256), self.act_fn(),
                                 nn.Linear(256, 256), self.act_fn(), nn.Linear(256, 7), nn.Tanh())
        self.has_aux = aux_mean is not None
        if self.has_aux:
            self.register_buffer("aux_mean", th.as_tensor(aux_mean, dtype=th.float32))
            self.register_buffer("aux_std", th.as_tensor(aux_std, dtype=th.float32))
            self.aux_head = nn.Sequential(nn.Linear(self.n_features, 256), self.act_fn(),
                                          nn.Linear(256, len(aux_mean)))

    def forward(self, depth, proprio, lengths=None, aux=False):
        """depth (N, 3, H, W) metres, proprio (N, 31) raw -> (N, 7), and with
        `aux` also the normalized pose prediction."""
        x = self.encode(depth, proprio)
        if not aux:
            return self.mlp(x)
        xa = x
        if self.training and self.aux_mask:
            keep = (th.rand(len(x), 1, device=x.device) >= self.aux_mask).to(x.dtype)
            xa = th.cat([x[:, :-PROPRIO_DIM], x[:, -PROPRIO_DIM:] * keep], dim=1)
        return self.mlp(x), self.aux_head(xa)

    def config(self):
        c = super().config()
        if self.has_aux:
            c.update(aux_mean=self.aux_mean.cpu().numpy(), aux_std=self.aux_std.cpu().numpy())
            if (self.aux_targets, self.aux_mask) != ("relative", 0.0):
                c.update(aux_targets=self.aux_targets, aux_mask=self.aux_mask)
        return c

    def initial_state(self):
        return None

    def act(self, depth, proprio, h):
        """One step: depth (3, H, W), proprio (31,) -> (action (7,), state)."""
        return self(depth[None], proprio[None])[0], h


class SpatialSoftmaxNet(StudentNet):
    """StudentNet with spatial-softmax keypoints in place of flatten
    (docs/e2e_student_design.md, section 7e). Four convs as in the stack,
    the last two at stride 1, so the maps stay at a quarter of the image
    (30 x 53 at 212 x 120, the grid of the published student's heatmap).
    Each of the 64 channels becomes a keypoint: a softmax over its map
    (no temperature, as Levine et al. 2016, section 5.1), then the expected
    image position (x, y in [-1, 1], robomimic's grid) and the expected
    depth / z_far in each of the 3 frames, read from the frame pooled to the
    same grid by its nearest return per 4 x 4 block (0 = no return stays 0).
    320 image features, then the proprio and StudentNet's heads."""

    arch = "spatial"
    POOL = 4  # the two stride-2 convs

    def _make_cnn(self):
        return nn.Sequential(
            nn.Conv2d(FRAME_STACK, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU())

    def image_features(self, x):
        f = self.cnn(x)
        N, C, h, w = f.shape
        att = th.softmax(f.reshape(N, C, h * w), dim=-1)  # (N, C, hw)
        ys, xs = th.meshgrid(th.linspace(-1, 1, h, device=x.device),
                             th.linspace(-1, 1, w, device=x.device), indexing="ij")
        xy = att @ th.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)  # (N, C, 2)
        z = att @ self.depth_grid(x).reshape(N, -1, h * w).transpose(1, 2)  # (N, C, 3)
        return th.cat([xy.reshape(N, -1), z.reshape(N, -1)], dim=1)

    def depth_grid(self, x):
        """The input pooled to the keypoint grid by nearest return."""
        return nearest_return(x, self.POOL)


class PublishedStyleSpatialNet(SpatialSoftmaxNet):
    """SpatialSoftmaxNet with the published student's input and layers
    (docs/e2e_student_design.md, section 7g; dap/student.py and
    dap/student_spatial.py, imported in idea only):
      - depth with no return (0) set to the 3 m far plane, then
        (depth - 1.5) / 0.75, at full resolution (no 2 x 2 pooling);
      - Conv -> GroupNorm(4, out) -> SiLU after every conv (their `conv`),
        with the stack's kernels, strides and channels; SiLU in the heads;
      - the keypoints' expected depths read from that normalized input, so
        a hole reads as the far plane (the nearest return per 4 x 4 block
        is then just its minimum);
      - a zero action until the first frame has arrived (their `forward`),
        and those steps left out of the action loss (`fit`)."""

    arch = "spatial_pub"
    act_fn = nn.SiLU
    hold_until_frame = True
    FAR = 3.0  # m: pack_depth's value for no return (= the camera's z_far)

    def _make_cnn(self):
        def conv(i, o, k, s):
            return [nn.Conv2d(i, o, k, stride=s, padding=k // 2), nn.GroupNorm(4, o), nn.SiLU()]
        return nn.Sequential(*conv(FRAME_STACK, 32, 5, 2), *conv(32, 64, 3, 2),
                             *conv(64, 64, 3, 1), *conv(64, 64, 3, 1))

    def normalize(self, depth):
        return (th.where(depth > 0, depth, self.FAR) - 1.5) / 0.75

    def depth_grid(self, x):
        return -F.max_pool2d(-x, self.POOL, self.POOL, ceil_mode=True)


class PublishedStyleStackNet(StudentNet):
    """The stack (flatten, all four convs at stride 2) with
    PublishedStyleSpatialNet's input, layers and hold-until-frame: the
    spatial_pub student without spatial softmax (docs/e2e_student_design.md,
    section 7i, a leave-one-out probe)."""

    arch = "stack_pub"
    act_fn = nn.SiLU
    hold_until_frame = True
    FAR = PublishedStyleSpatialNet.FAR
    normalize = PublishedStyleSpatialNet.normalize

    def _make_cnn(self):
        def conv(i, o, k, s):
            return [nn.Conv2d(i, o, k, stride=s, padding=k // 2), nn.GroupNorm(4, o), nn.SiLU()]
        return nn.Sequential(*conv(FRAME_STACK, 32, 5, 2), *conv(32, 64, 3, 2),
                             *conv(64, 64, 3, 2), *conv(64, 64, 3, 2), nn.Flatten())


def has_frame(depth):
    """(..., 3, H, W) stacks -> whether the newest frame has arrived (is not
    all zeros, as dap/student.py tests it)."""
    return (depth[..., -1, :, :] != 0).flatten(-2).any(-1)


def nearest_return(x, k):
    """The smallest positive value in each k x k block (partial blocks at
    the far edges included), 0 where the block has no return."""
    m = -F.max_pool2d(-th.where(x > 0, x, th.inf), k, k, ceil_mode=True)
    return th.where(th.isinf(m), 0.0, m)


class RecurrentStudentNet(_DepthEncoder):
    """The encoder, a linear layer to 256 (ReLU), a GRU (256), then an MLP
    256 to 7 actions in (-1, 1) (tanh). The GRU's size follows Robot
    Parkour's CNN -> GRU (256) -> MLP depth student (Zhuang et al. 2023, V);
    the rest is ours. The state starts at zero at every episode."""

    arch, recurrent = "gru", True

    def __init__(self, proprio_mean, proprio_std, z_far, shape, hidden=256):
        super().__init__(proprio_mean, proprio_std, z_far, shape)
        self.hidden = hidden
        self.enc = nn.Sequential(nn.Linear(self.n_features, 256), nn.ReLU())
        self.gru = nn.GRU(256, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, 7), nn.Tanh())

    def forward(self, depth, proprio, lengths):
        """Whole episodes, flattened in order: depth (N, 3, H, W), proprio
        (N, 31), `lengths` the episodes' step counts (summing to N), each
        run from a zero state -> (N, 7). Padding comes after each episode's
        last step, so it never reaches a real step's output."""
        x = self.enc(self.encode(depth, proprio)).split(list(lengths))
        out, _ = self.gru(nn.utils.rnn.pad_sequence(x, batch_first=True))
        return self.head(th.cat([out[i, :n] for i, n in enumerate(lengths)]))

    def initial_state(self):
        return th.zeros(1, 1, self.hidden)

    def act(self, depth, proprio, h):
        x = self.enc(self.encode(depth[None], proprio[None]))
        out, h = self.gru(x[:, None], h)
        return self.head(out[:, 0])[0], h

    def config(self):
        return dict(super().config(), hidden=self.hidden)


NETS = {"stack": StudentNet, "gru": RecurrentStudentNet, "spatial": SpatialSoftmaxNet,
        "spatial_pub": PublishedStyleSpatialNet, "stack_pub": PublishedStyleStackNet}
POSE_DIM = 15


def pose_targets(privileged):
    """(..., 43) privileged vectors -> (..., 15): the partner palm relative
    to ours (3), its velocity (3) and R_err (9): the partner quantities the
    teacher acts on (dap.teacher.teacher_features), as old as the student's
    newest frame. Targets of the auxiliary pose loss."""
    from dap.teacher import _S, teacher_features

    f = teacher_features(privileged)
    v = np.asarray(privileged, np.float32)[..., _S["partner_v"]]
    return np.concatenate([f[..., PRIVILEGED_DIM:PRIVILEGED_DIM + 3], v, f[..., -9:]], axis=-1)


def world_targets(privileged):
    """(..., 43) privileged vectors -> (..., 12): the partner palm's position,
    velocity, normal and finger direction in the world frame
    (PARTNER_TRUTH_LAYOUT), as old as the student's newest frame: what the
    published student estimates (dap/student.py). They do not depend on our
    arm, so the arm state cannot stand in for the image."""
    return np.asarray(privileged, np.float32)[..., PROPRIO_DIM:]


AUX_TARGETS = {"relative": pose_targets, "world": world_targets}


def build_net(config):
    """A network from `config()` (checkpoints without "arch" are stacks)."""
    config = dict(config)
    return NETS[config.pop("arch", "stack")](**config)


def random_shift(depth, pad_h, pad_w, generator=None, lengths=None):
    """DrQ-v2's random shift (Yarats et al. 2021, section 3.1) for a
    non-square image: pad by replicating the border, then crop back at a
    random integer offset, the same offset for every frame of a sample.
    With `lengths` (episodes flattened in order), one offset per episode,
    the same for all its steps (Ours: a shift that jumps between steps
    would look like motion to a recurrent student). Integer offsets land on
    pixel centres, so values are copied, not blended."""
    B, C, H, W = depth.shape
    x = F.pad(depth, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
    Hp, Wp = H + 2 * pad_h, W + 2 * pad_w
    G = B if lengths is None else len(lengths)
    dy = th.randint(0, 2 * pad_h + 1, (G, 1, 1), generator=generator)
    dx = th.randint(0, 2 * pad_w + 1, (G, 1, 1), generator=generator)
    if lengths is not None:
        rep = th.as_tensor(list(lengths))
        dy, dx = dy.repeat_interleave(rep, dim=0), dx.repeat_interleave(rep, dim=0)
    dy, dx = dy.to(depth.device), dx.to(depth.device)
    ys = th.arange(H, device=depth.device).view(1, H, 1) + dy
    xs = th.arange(W, device=depth.device).view(1, 1, W) + dx
    # grid_sample with align_corners=False: pixel p of size S sits at (2p + 1) / S - 1.
    grid = th.stack([((2 * xs + 1) / Wp - 1).expand(B, H, W),
                     ((2 * ys + 1) / Hp - 1).expand(B, H, W)], dim=-1).to(depth.dtype)
    return F.grid_sample(x, grid, mode="nearest", align_corners=False)


class Student:
    """A trained student acting deterministically on the `pixels`
    observation: the method (it never sees ground truth)."""

    obs_mode = "pixels"

    def __init__(self, net):
        self.net = net.cpu().eval()
        self.reset()

    def reset(self):
        self.h = self.net.initial_state()

    def __call__(self, obs):
        depth = th.as_tensor(obs["depth"])
        if self.net.hold_until_frame and not has_frame(depth):
            return np.zeros(7)
        with th.no_grad():
            a, self.h = self.net.act(depth, th.as_tensor(obs["proprio"]), self.h)
        return a.numpy().astype(np.float64)


def save_student(net, path):
    th.save(dict(state_dict={k: v.cpu() for k, v in net.state_dict().items()},
                 config=net.config()), path)


def load_student(path):
    ckpt = th.load(path, map_location="cpu", weights_only=False)
    net = build_net(ckpt["config"])
    net.load_state_dict(ckpt["state_dict"])
    return Student(net)


# -- rollouts --------------------------------------------------------------------

class VisibilityEnv(DapEnv):
    """The pixel env, also counting at every capture how many pixels of the
    partner palm the head camera sees (from the renderer's label image).
    Ground truth for the error-by-phase diagnostic only, never an input.
    With `palm_label=False` the label is not rendered (a quarter of the
    collection time, **E**) and every count is NO_LABEL."""

    def __init__(self, *args, palm_label=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.palm_label = palm_label

    def reset(self, **kwargs):
        self._palm_px = {}
        return super().reset(**kwargs)

    def _advance_world(self):
        due = self.frames.due(self.t)
        super()._advance_world()
        if due and self.palm_label:  # the frame just pushed was rendered at these poses
            frame = self.frames.pending[-1][2][0]
            label = self.scene.render_label()
            self._palm_px[id(frame)] = int(np.sum(label == self.scene.palm_label()))

    def newest_palm_px(self):
        """Palm pixels in the newest delivered frame (-1 before the first)."""
        if not self.palm_label:
            return NO_LABEL
        return self._palm_px[id(self.stack[-1])] if self.stack else -1


def _episode(env, obs, info, teacher, net, noise=None):
    """Runs one episode from (obs, info). Returns its record and the next
    reset's (obs, info). Frames are stored once each: `idx` holds, per step,
    the episode-local indices of the stacked frames (-1 = the zero padding).
    With `noise` = (L, rng) and no `net`, the teacher drives with Gaussian
    noise L @ N(0, I) added to its action, clipped to [-1, 1] as the env
    does (DART, Laskey et al. 2017): `drove` is the noisy action executed,
    `act` (the label) stays the teacher's clean action."""
    frames, last = [], None
    h = net.initial_state() if net is not None else None
    rec = {k: [] for k in ("idx", "proprio", "priv", "act", "drove", "palm_px")}
    done = False
    while not done:
        stack = list(env.stack)
        k = next((i for i in range(len(stack) - 1, -1, -1) if stack[i] is last), -1)
        frames += [f.astype(np.float16) for f in stack[k + 1:]]  # frames delivered since
        last = stack[-1] if stack else None
        F_ = len(frames)
        rec["idx"].append([-1] * (FRAME_STACK - len(stack)) + list(range(F_ - len(stack), F_)))
        label = teacher.label(info["privileged"])
        if net is None:
            a = label
            if noise is not None:
                L, rng = noise
                a = np.clip(label + L @ rng.standard_normal(len(label)), -1.0, 1.0)
        elif net.hold_until_frame and not has_frame(th.as_tensor(obs["depth"])):
            a = np.zeros(7, np.float32)  # as Student does
        else:
            with th.no_grad():
                a, h = net.act(th.as_tensor(obs["depth"]), th.as_tensor(obs["proprio"]), h)
            a = a.numpy()
        rec["proprio"].append(obs["proprio"])
        rec["priv"].append(info["privileged"])
        rec["act"].append(label)
        rec["drove"].append(a)
        rec["palm_px"].append(env.newest_palm_px())
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    H, W = env.camera_cfg.height, env.camera_cfg.width
    ep = dict(frames=np.array(frames, np.float16).reshape(-1, H, W),
              idx=np.array(rec["idx"], np.int32), proprio=np.array(rec["proprio"], np.float32),
              priv=np.array(rec["priv"], np.float32),
              act=np.array(rec["act"], np.float32), drove=np.array(rec["drove"], np.float32),
              palm_px=np.array(rec["palm_px"], np.int32), success=bool(info["success"]),
              outcome=info["event"] or "timeout")
    return ep, env.reset()


def _segment(args, beat):
    """Part of one collection job, in a fresh process (see `collect`): the
    job's episodes (from `env.reset(seed=seed)`, whole episodes until
    `n_steps` steps or `max_episodes`) from where the previous part stopped,
    at most `seg_eps` of them. Returns (episodes, None) when the job is
    done, else (episodes, the env's RNG state for the next part).

    A job's episodes differ only through the env's RNG, which only resets
    draw from (bank index, sensor and camera noise seeds; dap.envs.dap_env).
    So restoring the RNG state from before the next reset continues the job
    exactly as one process would (checked in tests/test_e2e_speed.py)."""
    from dap.e2e_runner import lazy_bank
    from dap.teacher import load_teacher

    (bank, teacher_path, state, n_steps, max_episodes, seg_eps, seed, rng_state, palm_label,
     noise_L, ep0) = args
    th.set_num_threads(1)
    env = VisibilityEnv(obs_mode="pixels", bank=lazy_bank(bank), palm_label=palm_label)
    # (Loaded here: a teacher pickled in the parent labelled up to 3e-5 differently, **E**.)
    teacher = load_teacher(teacher_path)
    net = None
    if state is not None:
        net = build_net(state["config"])
        net.load_state_dict(state["state_dict"])
        net.eval()
    if rng_state is None:
        obs, info = env.reset(seed=seed)
    else:
        rng = np.random.Generator(getattr(np.random, rng_state["bit_generator"])())
        rng.bit_generator.state = rng_state
        env.np_random = rng
        obs, info = env.reset()
    episodes, n = [], 0
    while n < n_steps and len(episodes) < max_episodes:
        before = env.np_random.bit_generator.state  # = before the next reset (steps draw nothing)
        noise = None
        if noise_L is not None:  # one stream per episode of the job, whichever part runs it
            noise = (np.asarray(noise_L), np.random.default_rng([seed, ep0 + len(episodes)]))
        ep, (obs, info) = _episode(env, obs, info, teacher, net, noise)
        gc.collect()  # old scenes sit in reference cycles (see `collect`)
        episodes.append(ep)
        n += len(ep["act"])
        beat.value = time.time()
        if len(episodes) == seg_eps and n < n_steps and len(episodes) < max_episodes:
            return episodes, before
    return episodes, None


def collect(n_steps, bank, teacher_path, net=None, workers=8, seed=0, job_steps=800,
            job_episodes=40, palm_label=True, noise_cov=None):
    """About `n_steps` steps in whole episodes on the bank: teacher-driven
    when `net` is None, else driven by `net` (a CPU copy, deterministic).
    With `noise_cov` (7 x 7) and no `net`, the teacher's executed actions get
    Gaussian noise of that covariance (`_episode`), the same for any
    `workers`. Every step carries the frozen teacher's clean label. Returns
    the episodes in job order (the same for any `workers`).

    Work is split into jobs of at most `job_steps` steps and `job_episodes`
    episodes (job i seeded seed * 1000 + i). Every reset builds a new scene
    whose VTK renderer leaks GPU resources until its process exits, and too
    many leaked scenes alive at once deadlock the driver (dap.e2e_runner).
    So each job runs in parts of at most SCENE_BUDGET // RENDER_SLOTS
    episodes, each in a fresh process, the RNG state carried from one part
    to the next (`_segment`): the same episodes as one process per job."""
    from dap.e2e_runner import lazy_bank_path, run_jobs, scenes_per_job

    state = None
    if net is not None:
        state = dict(state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                     config=net.config())
    if noise_cov is not None and net is not None:
        raise ValueError("noise is for teacher-driven collection")
    noise_L = None if noise_cov is None else np.linalg.cholesky(np.asarray(noise_cov, float))
    lazy = str(lazy_bank_path(bank))
    seg_eps = scenes_per_job()
    episodes, n, j = [], 0, 0
    while n < n_steps:  # short jobs (episode cap) can leave a remainder
        k = -(-(n_steps - n) // job_steps)
        args = [(lazy, str(teacher_path), state, job_steps, job_episodes, seg_eps,
                 seed * 1000 + j + i, None, palm_label, noise_L, 0) for i in range(k)]
        job_of = list(range(k))
        j += k

        def follow(i, result):
            eps, rng_state = result
            if rng_state is None:
                return None
            a = args[i]
            nxt = (*a[:3], a[3] - sum(len(e["act"]) for e in eps), a[4] - len(eps), a[5], a[6],
                   rng_state, a[8], a[9], a[10] + len(eps))
            args.append(nxt)
            job_of.append(job_of[i])
            return nxt

        parts = {}
        preload = ("dap.e2e_student", "dap.teacher", "stable_baselines3")
        for i, (eps, _) in run_jobs(_segment, args, workers, follow=follow, preload=preload):
            parts[i] = eps
        for i in sorted(parts, key=lambda i: (job_of[i], i)):  # a job's parts in order
            episodes += parts[i]
            n += sum(len(e["act"]) for e in parts[i])
    return episodes


# -- the aggregated dataset -------------------------------------------------------

def _concat(episodes, k):
    """One round's episodes as one block (frame indices made block-global)."""
    off, idx = 0, []
    for e in episodes:
        idx.append(np.where(e["idx"] >= 0, e["idx"] + off, -1))
        off += len(e["frames"])
    return dict(round=k, ep_len=np.array([len(e["act"]) for e in episodes]),
                frames=np.concatenate([e["frames"] for e in episodes]),
                idx=np.concatenate(idx), proprio=np.concatenate([e["proprio"] for e in episodes]),
                priv=np.concatenate([e["priv"] for e in episodes]),
                act=np.concatenate([e["act"] for e in episodes]),
                palm_px=np.concatenate([e["palm_px"] for e in episodes]))


class Dataset:
    """Aggregated DAgger data, one block per round, capped at `cap` steps."""

    def __init__(self, cap):
        self.cap, self.blocks = cap, []

    def __len__(self):
        return sum(len(b["act"]) for b in self.blocks)

    def add(self, k, episodes):
        """Adds round `k`; returns the rounds dropped to stay under the cap."""
        self.blocks.append(_concat(episodes, k))
        dropped = []
        while len(self) > self.cap:
            old = [b for b in self.blocks[:-1] if b["round"] > 0]
            if not old:
                break
            self.blocks.remove(old[0])
            dropped.append(old[0]["round"])
        return dropped

    def nbytes(self):
        return sum(v.nbytes for b in self.blocks for v in b.values() if isinstance(v, np.ndarray))

    def episodes(self):
        """(global first step, length) of every stored episode, in order."""
        out, start = [], 0
        for b in self.blocks:
            first = start + np.concatenate([[0], np.cumsum(b["ep_len"])[:-1]])
            out += list(zip(first.tolist(), b["ep_len"].tolist()))
            start += len(b["act"])
        return out

    def proprio_stats(self):
        p = np.concatenate([b["proprio"] for b in self.blocks]).astype(np.float64)
        return p.mean(0), np.sqrt(p.var(0) + EPS)

    def batch(self, ids):
        """Global step ids -> (depth (n, 3, H, W) float16, proprio, priv, act,
        palm_px)."""
        out = {k: [] for k in ("depth", "proprio", "priv", "act", "palm_px")}
        start = 0
        for b in self.blocks:
            n = len(b["act"])
            loc = ids[(ids >= start) & (ids < start + n)] - start
            start += n
            if not len(loc):
                continue
            fi = b["idx"][loc]
            d = b["frames"][np.maximum(fi, 0)]
            d[fi < 0] = 0
            out["depth"].append(d)
            for k in ("proprio", "priv", "act", "palm_px"):
                out[k].append(b[k][loc])
        return {k: np.concatenate(v) for k, v in out.items()}


def _episode_batches(data, batch_size, rng):
    """Whole episodes in random order, grouped until each batch holds at
    least `batch_size` steps: (step ids, episode lengths) per batch."""
    eps = data.episodes()
    group, n = [], 0
    for i in rng.permutation(len(eps)):
        group.append(eps[i])
        n += eps[i][1]
        if n >= batch_size:
            yield _flatten(group)
            group, n = [], 0
    if group:
        yield _flatten(group)


def _flatten(group):
    group = sorted(group)  # Dataset.batch returns steps in id order
    return (np.concatenate([np.arange(s, s + n) for s, n in group]), [n for _, n in group])


def _prefetch(items, depth=2):
    """Iterates `items` in a background thread, `depth` ahead (the batch
    gathering overlaps the GPU step; the order and every value are kept)."""
    q, end = queue.Queue(depth), object()

    def run():
        try:
            for x in items:
                q.put(x)
            q.put(end)
        except BaseException as e:  # noqa: BLE001  (re-raised below)
            q.put(e)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not end:
        if isinstance(x, BaseException):
            raise x
        yield x


def fit(net, data, epochs, batch_size=256, lr=3e-4, shift=(6, 10), device="cpu", seed=0,
        aux_weight=0.0, channels_last=False):
    """Refits `net` (continuing from its weights) on all of `data` by MSE to
    the teacher's labels, with random shifts. A recurrent net trains on
    whole episodes (batches of at least `batch_size` steps), each from a
    zero state. With `aux_weight`, the loss adds that times the pose head's
    MSE to its normalized targets (`AUX_TARGETS`). A net that holds still
    until its first frame (`hold_until_frame`) leaves the steps without a
    frame out of the action loss, since it never acts on them (the pose
    loss keeps them). Returns the last epoch's per-step squared action
    errors (mean over the 7 actions; trained steps only), palm pixel counts, and
    mean normalized pose error (nan without the pose loss), all augmented
    as trained (the fit diagnostic). `channels_last` stores conv weights
    and inputs channels-last: on MPS 1.26x faster, the same outputs, and
    gradients within 1.5e-8 relative (summation order; **E**, 2026-11-30)."""
    net.to(device).train()
    if channels_last:
        net.to(memory_format=th.channels_last)
    opt = th.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    gen = th.Generator().manual_seed(seed)
    err, px, aux = [], [], []

    def batches():  # built in a background thread, in the same order (`_prefetch`)
        for ep in range(epochs):
            if net.recurrent:
                groups = _episode_batches(data, batch_size, rng)
            else:
                perm = rng.permutation(len(data))
                groups = ((np.sort(perm[i:i + batch_size]), None)
                          for i in range(0, len(perm), batch_size))
            for ids, lengths in groups:
                b = data.batch(ids)
                if aux_weight:
                    b["pose"] = AUX_TARGETS[net.aux_targets](b["priv"])
                b["keep"] = (b["depth"][:, -1] != 0).reshape(len(ids), -1).any(1)
                yield ep, lengths, b

    for ep, lengths, b in _prefetch(batches()):
        depth = th.as_tensor(b["depth"]).to(device).float()
        if shift:
            depth = random_shift(depth, *shift, generator=gen, lengths=lengths)
        if channels_last:
            depth = depth.contiguous(memory_format=th.channels_last)
        proprio = th.as_tensor(b["proprio"]).to(device)
        if aux_weight:
            a, pose = net(depth, proprio, lengths, aux=True)
            target = (th.as_tensor(b["pose"]).to(device) - net.aux_mean) / net.aux_std
            pose_err = ((pose - target) ** 2).mean()
        else:
            a = net(depth, proprio, lengths)
        per = ((a - th.as_tensor(b["act"]).to(device)) ** 2).mean(dim=1)
        if net.hold_until_frame:
            keep = th.as_tensor(b["keep"]).to(device)
            action_loss = (per * keep).sum() / keep.sum().clamp(min=1)
        else:
            action_loss = per.mean()
        loss = action_loss + (aux_weight * pose_err if aux_weight else 0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep == epochs - 1:
            m = b["keep"] if net.hold_until_frame else slice(None)
            err.append(per.detach().cpu().numpy()[m])
            px.append(b["palm_px"][m])
            if aux_weight:
                aux.append(pose_err.item())
    net.eval()
    if str(device).startswith("mps"):
        th.mps.empty_cache()  # cached blocks of every batch shape otherwise pile up
    if not err:
        return np.zeros(0), np.zeros(0), float("nan")
    return np.concatenate(err), np.concatenate(px), float(np.mean(aux)) if aux else float("nan")


def action_error_cov(net, episodes, batch_size=512):
    """The covariance (7 x 7) of `net`'s action errors to the teacher's
    labels over `episodes` (deterministic, no augmentation): DART's noise
    for squared loss, the empirical covariance of the current policy's
    errors on held-out supervisor states (Laskey et al. 2017, section 4.1
    and its appendix, with alpha = T tr(Sigma), i.e. no rescaling, as in
    their MuJoCo runs)."""
    data = Dataset(cap=10**9)
    data.add(0, episodes)
    net.cpu().eval()
    err = []
    with th.no_grad():
        for i in range(0, len(data), batch_size):
            b = data.batch(np.arange(i, min(i + batch_size, len(data))))
            a = net(th.as_tensor(b["depth"]).float(), th.as_tensor(b["proprio"]))
            err.append(a.numpy() - b["act"])
    e = np.concatenate(err).astype(np.float64)
    return e.T @ e / len(e)  # DART's (1/T) sum of e e^T: about 0, not the errors' mean


def pose_error(net, data, block=-1, batch_size=512, device="cpu"):
    """Mean normalized pose error of `net`'s pose head on one dataset block
    (default the newest: the round just collected, before refitting), with
    no augmentation."""
    start = sum(len(b["act"]) for b in data.blocks[:block % len(data.blocks)])
    n = len(data.blocks[block]["act"])
    net.to(device).eval()
    total = 0.0
    with th.no_grad():
        for i in range(start, start + n, batch_size):
            b = data.batch(np.arange(i, min(i + batch_size, start + n)))
            _, pose = net(th.as_tensor(b["depth"]).to(device).float(),
                          th.as_tensor(b["proprio"]).to(device), aux=True)
            target = AUX_TARGETS[net.aux_targets](b["priv"])
            target = (th.as_tensor(target).to(device) - net.aux_mean) / net.aux_std
            total += float(((pose - target) ** 2).mean(dim=1).sum())
    return total / n


def phase_stats(prefix, err, palm_px, hidden_px):
    """Mean squared error overall and split by whether the partner palm is
    hidden (fewer than `hidden_px` pixels in the newest frame, or no frame
    yet) or visible."""
    if len(palm_px) and np.all(palm_px == NO_LABEL):  # not rendered: no split
        nan = float("nan")
        return {f"{prefix}_mse": float(np.mean(err)), f"{prefix}_frac_hidden": nan,
                f"{prefix}_mse_hidden": nan, f"{prefix}_mse_visible": nan}
    hidden = palm_px < hidden_px
    out = {f"{prefix}_mse": float(np.mean(err)) if len(err) else float("nan"),
           f"{prefix}_frac_hidden": float(np.mean(hidden)) if len(err) else float("nan")}
    for name, m in (("hidden", hidden), ("visible", ~hidden)):
        out[f"{prefix}_mse_{name}"] = float(np.mean(err[m])) if m.any() else float("nan")
    return out


def new_student(data, arch="stack", aux=False, camera=None, aux_targets="relative",
                aux_mask=0.0):
    """A fresh network (`NETS[arch]`) with proprio statistics from `data`
    (round 0); with `aux`, a feedforward net with a pose head (targets
    AUX_TARGETS[aux_targets], proprio masked on `aux_mask` of its training
    samples) whose target statistics come from `data` too."""
    cam = camera or HeadCameraConfig().scaled(0.25)
    mean, std = data.proprio_stats()
    kw = {}
    if aux:
        t = AUX_TARGETS[aux_targets](np.concatenate([b["priv"] for b in data.blocks]))
        t = t.astype(np.float64)
        kw = dict(aux_mean=t.mean(0), aux_std=np.sqrt(t.var(0) + EPS), aux_targets=aux_targets,
                  aux_mask=aux_mask)
    return NETS[arch](mean, std, cam.z_far, (cam.height, cam.width), **kw)
