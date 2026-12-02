"""The depth student's plumbing (dap/e2e_student.py): the random shift, frames
stored once per episode, the capped dataset, the refit, collection with the
teacher's labels, and scoring through dap.policy_eval. Nothing here checks
that the student learns the task."""

import json

import numpy as np
import pytest
import torch as th

from dap.bank import build_bank, save_bank
from dap.envs.dap_env import FRAME_STACK, PRIVILEGED_DIM, PRIVILEGED_LAYOUT, PROPRIO_DIM
from dap.experiment import Condition, ExperimentConfig
from dap.policy_eval import run_policy_trial
from dap.e2e_student import (POSE_DIM, Dataset, PublishedStyleSpatialNet, PublishedStyleStackNet,
                             RecurrentStudentNet,
                             SpatialSoftmaxNet, Student, StudentNet, VisibilityEnv, _episode, _episode_batches,
                             action_error_cov, collect, fit, load_student, nearest_return,
                             new_student, phase_stats, pose_error, pose_targets, random_shift,
                             save_student, world_targets)
from dap.teacher import teacher_features
from dap.teacher import ParallelPPO


def test_random_shift_copies_pixels_with_one_offset_per_sample():
    B, H, W = 8, 12, 20
    x = th.arange(H * W, dtype=th.float32).view(1, 1, H, W) + 1000 * th.arange(3).view(1, 3, 1, 1)
    x = x.expand(B, 3, H, W).contiguous()
    assert th.equal(random_shift(x, 0, 0), x)
    y = random_shift(x, 2, 3, generator=th.Generator().manual_seed(0))
    assert y.shape == x.shape
    assert th.equal(y[:, 1] - y[:, 0], th.full((B, H, W), 1000.0))  # same shift on every frame
    assert th.isin(y, x).all()  # values copied, never blended
    assert not all(th.equal(y[i], y[0]) for i in range(B))  # offsets differ across samples
    # Interior pixels move by at most the padding.
    for i in range(B):
        r, c = divmod(int(y[i, 0, H // 2, W // 2]), W)
        assert abs(r - H // 2) <= 2 and abs(c - W // 2) <= 3


def test_random_shift_keeps_one_offset_per_episode():
    H, W = 12, 20
    x = th.arange(H * W, dtype=th.float32).view(1, 1, H, W).expand(9, 3, H, W).contiguous()
    y = random_shift(x, 2, 3, generator=th.Generator().manual_seed(1), lengths=[4, 5])
    assert all(th.equal(y[i], y[0]) for i in range(4))
    assert all(th.equal(y[i], y[4]) for i in range(4, 9))


def test_recurrent_net_trains_as_it_acts():
    """Whole flattened episodes through forward() give the same actions as
    stepping act() from a zero state, as in a rollout."""
    th.manual_seed(0)
    net = RecurrentStudentNet(np.zeros(PROPRIO_DIM), np.ones(PROPRIO_DIM), 3.0, (24, 32)).eval()
    lengths = [5, 2, 7]
    depth, proprio = th.rand(sum(lengths), 3, 24, 32) * 3, th.randn(sum(lengths), PROPRIO_DIM)
    with th.no_grad():
        flat = net(depth, proprio, lengths)
        stepped, i = [], 0
        for n in lengths:
            h = net.initial_state()
            for _ in range(n):
                a, h = net.act(depth[i], proprio[i], h)
                stepped.append(a)
                i += 1
    assert flat.shape == (14, 7) and th.allclose(flat, th.stack(stepped), atol=1e-5)
    # The state carries information: a step depends on the steps before it.
    with th.no_grad():
        alone = net(depth[6:7], proprio[6:7], [1])
    assert not th.allclose(alone, flat[6:7])


def test_nearest_return_pools_the_smallest_positive_depth():
    x = th.tensor([[[[0.0, 2.0, 0.0, 0.0, 5.0],
                     [1.5, 0.0, 0.0, 0.0, 0.0]]]])
    out = nearest_return(x, 2)
    assert out.shape == (1, 1, 1, 3)  # the partial block at the edge is kept
    assert th.equal(out, th.tensor([[[[1.5, 0.0, 5.0]]]]))  # no return stays 0


def test_spatial_net_keypoints_follow_the_image():
    """Shapes, keypoints in [-1, 1], expected depths within the frame's
    range, and a keypoint that moves with what it attends to."""
    th.manual_seed(0)
    net = SpatialSoftmaxNet(np.zeros(PROPRIO_DIM), np.ones(PROPRIO_DIM), 3.0, (24, 32)).eval()
    assert net.n_features == 64 * 5 + PROPRIO_DIM
    x = th.rand(2, 3, 24, 32) * 0.9 + 0.1
    with th.no_grad():
        f = net.image_features(x)
        xy, z = f[:, :128].view(2, 64, 2), f[:, 128:].view(2, 64, 3)
        assert f.shape == (2, 320) and xy.abs().max() <= 1
        assert z.min() >= 0.1 - 1e-6 and z.max() <= 1.0 + 1e-6
        # One channel that only fires on a bright spot: its keypoint lands there.
        for m in net.cnn:
            if isinstance(m, th.nn.Conv2d):
                m.weight.zero_(), m.bias.zero_()
                m.weight[0, 0, m.kernel_size[0] // 2, m.kernel_size[1] // 2] = 1.0
        img = th.zeros(1, 3, 24, 32)
        img[0, 0, 20:22, 28:30] = 50.0  # bottom right
        kp = net.image_features(img)[0, :2]
    assert kp[0] > 0.7 and kp[1] > 0.6  # x, y toward +1, +1


def test_spatial_net_fits_saves_and_loads(tmp_path):
    data = Dataset(cap=1000)
    data.add(0, [_fake_episode(64, H=24, W=32)])
    net = new_student(data, "spatial", aux=True, camera=_SmallCamera())
    assert isinstance(net, SpatialSoftmaxNet) and net.has_aux
    before, _, _ = fit(net, data, epochs=1, lr=0.0, shift=None, aux_weight=1.0)
    after, _, pose = fit(net, data, epochs=60, batch_size=32, lr=1e-3, shift=None, aux_weight=1.0)
    assert np.isfinite(pose) and after.mean() < 0.5 * before.mean()
    save_student(net, tmp_path / "spatial.pt")
    student = load_student(tmp_path / "spatial.pt")
    assert isinstance(student.net, SpatialSoftmaxNet)
    obs = dict(depth=np.ones((3, 24, 32), np.float32), proprio=np.zeros(PROPRIO_DIM, np.float32))
    with th.no_grad():
        want = net.cpu()(th.as_tensor(obs["depth"])[None], th.as_tensor(obs["proprio"])[None])
    assert np.allclose(student(obs), want[0].numpy(), atol=1e-6)


def test_world_targets_are_the_partner_truth():
    priv = _privileged(np.random.default_rng(1), 3)
    t = world_targets(priv)
    assert t.shape == (3, 12) and np.array_equal(t, priv[:, 31:43])
    assert np.array_equal(t[:, 3:6], priv[:, 34:37])  # partner velocity (PRIVILEGED_LAYOUT)


def test_pose_head_masks_proprio_on_its_fraction_of_training_samples(tmp_path):
    data = Dataset(cap=1000)
    data.add(0, [_fake_episode(32, H=24, W=32)])
    net = new_student(data, "spatial", aux=True, camera=_SmallCamera(), aux_targets="world",
                      aux_mask=0.35)
    assert net.aux_head[-1].out_features == 12
    seen = {}
    net.aux_head[0].register_forward_hook(lambda m, i, o: seen.__setitem__("aux", i[0]))
    net.mlp[0].register_forward_hook(lambda m, i, o: seen.__setitem__("act", i[0]))
    th.manual_seed(0)
    depth, proprio = th.rand(4000, 3, 24, 32) * 3, th.randn(4000, PROPRIO_DIM) + 5
    with th.no_grad():
        net.train()(depth, proprio, aux=True)
        masked = (seen["aux"][:, -PROPRIO_DIM:] == 0).all(1)
        assert abs(masked.float().mean().item() - 0.35) < 0.03
        assert th.equal(seen["aux"][~masked], seen["act"][~masked])  # otherwise the same input
        assert not (seen["act"][:, -PROPRIO_DIM:] == 0).all(1).any()  # the action head: never
        net.eval()(depth[:500], proprio[:500], aux=True)
        assert th.equal(seen["aux"], seen["act"])  # no masking outside training
    _, _, pose = fit(net, data, epochs=2, batch_size=16, shift=None, aux_weight=1.0)
    assert np.isfinite(pose) and np.isfinite(pose_error(net, data))
    save_student(net, tmp_path / "e3.pt")
    loaded = load_student(tmp_path / "e3.pt").net
    assert (loaded.aux_targets, loaded.aux_mask) == ("world", 0.35)


class _FakeEnv:
    """Just enough of the pixel env for _episode: 5 steps, one frame each."""

    class camera_cfg:
        height, width = 4, 5

    def __init__(self):
        self.stack, self.executed, self.t = [], [], 0

    def _out(self):
        pad = [np.zeros((4, 5), np.float32)] * (FRAME_STACK - len(self.stack))
        obs = dict(depth=np.stack(pad + self.stack), proprio=np.zeros(PROPRIO_DIM, np.float32))
        info = dict(privileged=np.full(PRIVILEGED_DIM, self.t, np.float32), success=False,
                    event=None)
        return obs, info

    def reset(self):
        self.stack, self.t = [], 0
        return self._out()

    def newest_palm_px(self):
        return 0

    def step(self, a):
        self.executed.append(np.array(a))
        self.t += 1
        self.stack = (self.stack + [np.full((4, 5), self.t, np.float32)])[-FRAME_STACK:]
        obs, info = self._out()
        return obs, 0.0, self.t >= 5, False, info


def test_noisy_teacher_executes_noise_but_stores_clean_labels():
    env = _FakeEnv()
    obs, info = env.reset()
    L = np.linalg.cholesky(np.diag(np.full(7, 0.04)))
    ep, _ = _episode(env, obs, info, _StubTeacher(), None, (L, np.random.default_rng(0)))
    assert np.all(ep["act"] == np.float32(0.1))  # the teacher's clean action is the label
    assert np.allclose(ep["drove"], np.array(env.executed))  # the noisy action is what ran
    assert not np.allclose(ep["drove"], ep["act"]) and np.abs(ep["drove"]).max() <= 1
    # The same stream gives the same noise (collection is the same for any workers).
    env2 = _FakeEnv()
    ep2, _ = _episode(env2, *env2.reset(), _StubTeacher(), None, (L, np.random.default_rng(0)))
    assert np.array_equal(ep["drove"], ep2["drove"])
    clean, _ = _episode(env2, *env2.reset(), _StubTeacher(), None, None)
    assert np.array_equal(clean["drove"], clean["act"])


def test_action_error_cov_is_the_second_moment_of_the_errors():
    eps = [_fake_episode(40, H=24, W=32, seed=s) for s in (0, 1)]
    data = Dataset(cap=1000)
    data.add(0, eps)
    net = StudentNet(*data.proprio_stats(), z_far=3.0, shape=(24, 32)).eval()
    cov = action_error_cov(net, eps, batch_size=7)
    b = data.batch(np.arange(len(data)))
    with th.no_grad():
        e = (net(th.as_tensor(b["depth"]).float(), th.as_tensor(b["proprio"])).numpy()
             - b["act"]).astype(np.float64)
    assert cov.shape == (7, 7) and np.allclose(cov, e.T @ e / len(e), atol=1e-6)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def _pub_net(shape=(24, 32), aux=False):
    th.manual_seed(0)
    kw = dict(aux_mean=np.zeros(12), aux_std=np.ones(12), aux_targets="world") if aux else {}
    return PublishedStyleSpatialNet(np.zeros(PROPRIO_DIM), np.ones(PROPRIO_DIM), 3.0, shape, **kw)


def test_published_style_input_sends_holes_to_the_far_plane():
    net = _pub_net()
    d = th.tensor([[[[0.0, 1.5], [3.0, 0.75]]]])
    assert th.allclose(net.normalize(d), th.tensor([[[[2.0, 0.0], [2.0, -1.0]]]]))
    # The keypoints' depth readout: the nearest return per block, a hole block as the far plane.
    x = net.normalize(th.tensor([[[[0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0],
                                   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.25, 0.0],
                                   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]]))
    assert th.equal(net.depth_grid(x), th.tensor([[[[2.0, 0.0]]]]))
    # Keypoint depths lie in the normalized range, holes included.
    with th.no_grad():
        z = net.image_features(net.normalize(th.zeros(2, 3, 24, 32)))[:, 128:]
    assert th.allclose(z, th.full_like(z, 2.0))


def test_published_style_layers_are_groupnorm_and_silu():
    net = _pub_net(aux=True)
    convs = [m for m in net.cnn if isinstance(m, th.nn.Conv2d)]
    norms = [m for m in net.cnn if isinstance(m, th.nn.GroupNorm)]
    assert [(c.in_channels, c.out_channels, c.kernel_size, c.stride) for c in convs] == [
        (3, 32, (5, 5), (2, 2)), (32, 64, (3, 3), (2, 2)), (64, 64, (3, 3), (1, 1)),
        (64, 64, (3, 3), (1, 1))]  # the stack's kernels and channels, spatial's strides
    assert [(g.num_groups, g.num_channels) for g in norms] == [(4, 32), (4, 64), (4, 64), (4, 64)]
    kinds = [type(m) for m in net.cnn]
    assert kinds == [th.nn.Conv2d, th.nn.GroupNorm, th.nn.SiLU] * 4
    for head in (net.mlp, net.aux_head):
        assert not any(isinstance(m, th.nn.ReLU) for m in head)
        assert any(isinstance(m, th.nn.SiLU) for m in head)
    assert isinstance(net.mlp[-1], th.nn.Tanh)
    # The other nets keep ReLU (their checkpoints act as before).
    assert isinstance(StudentNet(np.zeros(PROPRIO_DIM), np.ones(PROPRIO_DIM), 3.0, (24, 32)).mlp[1],
                      th.nn.ReLU)


def test_published_style_student_holds_still_until_the_first_frame():
    net = _pub_net().eval()
    student = Student(net)
    obs = dict(depth=np.zeros((3, 24, 32), np.float32),
               proprio=np.ones(PROPRIO_DIM, np.float32))
    assert np.array_equal(student(obs), np.zeros(7))
    obs["depth"][-1] = 1.0  # the first frame has arrived (older slots still padding)
    with th.no_grad():
        want = net(th.as_tensor(obs["depth"])[None], th.as_tensor(obs["proprio"])[None])[0]
    assert np.any(student(obs) != 0) and np.allclose(student(obs), want.numpy(), atol=1e-6)
    # In collection: the student drives, and before its first frame it holds still.
    env = _FakeEnv()
    ep, _ = _episode(env, *env.reset(), _StubTeacher(), _pub_net(shape=(4, 5)).eval())
    assert not np.any(ep["drove"][0]) and not np.any(env.executed[0])
    assert np.all(np.any(ep["drove"][1:] != 0, axis=1))  # frames from step 1 on
    assert np.all(ep["act"] == np.float32(0.1))  # labelled throughout


def test_no_frame_steps_are_left_out_of_the_action_loss():
    import copy

    ep = _fake_episode(48, H=24, W=32)
    ep["frames"][::4] = 0  # every 4th frame has no return anywhere
    data_a, data_b = Dataset(cap=1000), Dataset(cap=1000)
    data_a.add(0, [ep])
    ep_b = dict(ep, act=ep["act"].copy())
    no_frame = np.array([ep["frames"][i[-1]].max() == 0 if i[-1] >= 0 else True for i in ep["idx"]])
    assert 0 < no_frame.sum() < len(no_frame)
    ep_b["act"][no_frame] = -ep_b["act"][no_frame]  # different labels only where there is no frame
    data_b.add(0, [ep_b])
    net_a = _pub_net()
    net_b = copy.deepcopy(net_a)
    err_a, px, _ = fit(net_a, data_a, epochs=3, batch_size=16, lr=1e-3, shift=None)
    err_b, _, _ = fit(net_b, data_b, epochs=3, batch_size=16, lr=1e-3, shift=None)
    assert len(err_a) == len(px) == (~no_frame).sum()  # the diagnostic covers trained steps only
    for (k, a), b in zip(net_a.state_dict().items(), net_b.state_dict().values()):
        assert th.equal(a, b), k  # the no-frame labels changed nothing
    # The stack trains on every step, as before.
    stack = StudentNet(*data_a.proprio_stats(), z_far=3.0, shape=(24, 32))
    err, _, _ = fit(stack, data_a, epochs=1, lr=0.0, shift=None)
    assert len(err) == len(no_frame)


def test_published_style_net_fits_saves_and_loads(tmp_path):
    data = Dataset(cap=1000)
    data.add(0, [_fake_episode(64, H=24, W=32)])
    net = new_student(data, "spatial_pub", aux=True, camera=_SmallCamera(), aux_targets="world",
                      aux_mask=0.35)
    before, _, _ = fit(net, data, epochs=1, lr=0.0, shift=None, aux_weight=1.0)
    after, _, pose = fit(net, data, epochs=60, batch_size=32, lr=1e-3, shift=None, aux_weight=1.0)
    assert np.isfinite(pose) and after.mean() < 0.5 * before.mean()
    save_student(net, tmp_path / "pub.pt")
    student = load_student(tmp_path / "pub.pt")
    assert isinstance(student.net, PublishedStyleSpatialNet) and student.net.aux_mask == 0.35
    obs = dict(depth=np.ones((3, 24, 32), np.float32), proprio=np.zeros(PROPRIO_DIM, np.float32))
    with th.no_grad():
        want = net.cpu()(th.as_tensor(obs["depth"])[None], th.as_tensor(obs["proprio"])[None])
    assert np.allclose(student(obs), want[0].numpy(), atol=1e-6)


def test_published_style_stack_is_spatial_pub_without_spatial_softmax(tmp_path):
    shape = (24, 32)
    th.manual_seed(0)
    net = PublishedStyleStackNet(np.zeros(PROPRIO_DIM), np.ones(PROPRIO_DIM), 3.0, shape,
                                 aux_mean=np.zeros(POSE_DIM), aux_std=np.ones(POSE_DIM))
    stack = StudentNet(np.zeros(PROPRIO_DIM), np.ones(PROPRIO_DIM), 3.0, shape)
    convs = [(c.kernel_size, c.stride, c.padding, c.out_channels) for c in net.cnn
             if isinstance(c, th.nn.Conv2d)]
    assert convs == [(c.kernel_size, c.stride, c.padding, c.out_channels) for c in stack.cnn
                     if isinstance(c, th.nn.Conv2d)]  # the stack's convs, all at stride 2
    assert [type(m) for m in net.cnn] == [th.nn.Conv2d, th.nn.GroupNorm, th.nn.SiLU] * 4 + [
        th.nn.Flatten]
    assert net.n_features == stack.n_features  # flatten, no keypoints
    assert isinstance(net.mlp[1], th.nn.SiLU) and isinstance(net.aux_head[1], th.nn.SiLU)
    d = th.tensor([[[[0.0, 1.5], [3.0, 0.75]]]])
    assert th.equal(net.normalize(d), _pub_net().normalize(d))  # holes to the far plane
    # Holds still until its first frame, as spatial_pub.
    obs = dict(depth=np.zeros((3, *shape), np.float32), proprio=np.ones(PROPRIO_DIM, np.float32))
    assert np.array_equal(Student(net.eval())(obs), np.zeros(7))
    # Fits, saves and loads as itself.
    data = Dataset(cap=1000)
    data.add(0, [_fake_episode(64, H=24, W=32)])
    net = new_student(data, "stack_pub", aux=True, camera=_SmallCamera())
    before, _, _ = fit(net, data, epochs=1, lr=0.0, shift=None, aux_weight=1.0)
    after, _, pose = fit(net, data, epochs=60, batch_size=32, lr=1e-3, shift=None, aux_weight=1.0)
    assert np.isfinite(pose) and after.mean() < 0.5 * before.mean()
    save_student(net, tmp_path / "stack_pub.pt")
    student = load_student(tmp_path / "stack_pub.pt")
    assert isinstance(student.net, PublishedStyleStackNet) and student.net.hold_until_frame
    obs["depth"][:] = 1.0
    with th.no_grad():
        want = net.cpu()(th.as_tensor(obs["depth"])[None], th.as_tensor(obs["proprio"])[None])
    assert np.allclose(student(obs), want[0].numpy(), atol=1e-6)


class _StubTeacher:
    def label(self, privileged):
        return np.full(7, 0.1, np.float32)


def test_episode_stores_each_frame_once_and_rebuilds_the_stack():
    bank = build_bank(2, "nominal", first_seed=0)
    env = VisibilityEnv(obs_mode="pixels", bank=bank)
    seen, step = [], env.step

    def recording_step(a):
        out = step(a)
        seen.append(out[0]["depth"])
        return out

    obs, info = env.reset(seed=0)
    seen.append(obs["depth"])
    env.step = recording_step
    ep, _ = _episode(env, obs, info, _StubTeacher(), None)
    n = len(ep["act"])
    assert ep["idx"].shape == (n, FRAME_STACK) and ep["proprio"].shape == (n, PROPRIO_DIM)
    assert np.array_equal(ep["act"], ep["drove"])  # the teacher drove
    assert ep["priv"].shape == (n, PRIVILEGED_DIM)
    assert len(ep["frames"]) < n * FRAME_STACK  # stored once each, not per step
    for t in range(n):
        idx = ep["idx"][t]
        rebuilt = np.where((idx >= 0)[:, None, None], ep["frames"][np.maximum(idx, 0)], 0)
        assert np.allclose(rebuilt, seen[t], atol=2e-3)  # float16 at <= 3 m
    assert ep["palm_px"][0] == -1 and np.all(ep["palm_px"][1:] >= 0)


def _privileged(rng, n):
    """Random privileged vectors with unit palm normals and finger directions."""
    out = []
    for _ in range(n):
        parts = {}
        for side in ("palm", "partner"):
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            parts.update({f"{side}_x": R[:, 0], f"{side}_n": R[:, 2],
                          f"{side}_p": rng.uniform(-1, 1, 3)})
        parts["partner_v"] = rng.normal(size=3)
        out.append(np.concatenate([np.asarray(parts.get(k, rng.normal(size=m)), float)
                                   for k, m in PRIVILEGED_LAYOUT]))
    return np.array(out, np.float32)


def test_pose_targets_are_what_the_teacher_sees():
    priv = _privileged(np.random.default_rng(0), 4)
    t = pose_targets(priv)
    f = teacher_features(priv)
    assert t.shape == (4, POSE_DIM)
    assert np.allclose(t[:, :3], f[:, PRIVILEGED_DIM:PRIVILEGED_DIM + 3])  # relative position
    assert np.allclose(t[:, 3:6], priv[:, 34:37])  # partner velocity
    assert np.allclose(t[:, 6:], f[:, -9:])  # R_err


def test_pose_loss_trains_the_pose_head_and_round_trips(tmp_path):
    data = Dataset(cap=1000)
    data.add(0, [_fake_episode(64, H=24, W=32)])
    net = new_student(data, aux=True, camera=_SmallCamera())
    assert net.has_aux and net.aux_std.shape == (POSE_DIM,)
    before = pose_error(net, data)
    _, _, fitted = fit(net, data, epochs=60, batch_size=32, lr=1e-3, shift=(2, 3), aux_weight=1.0)
    after = pose_error(net, data)
    assert np.isfinite(fitted) and after < 0.5 * before
    save_student(net, tmp_path / "aux.pt")
    student = load_student(tmp_path / "aux.pt")
    assert student.net.has_aux
    obs = dict(depth=np.ones((3, 24, 32), np.float32), proprio=np.zeros(PROPRIO_DIM, np.float32))
    with th.no_grad():
        want = net.cpu()(th.as_tensor(obs["depth"])[None], th.as_tensor(obs["proprio"])[None])
    assert np.allclose(student(obs), want[0].numpy(), atol=1e-6)


class _SmallCamera:
    z_far, height, width = 3.0, 24, 32


def _fake_episode(n, H=8, W=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.array([[i if i >= 0 else -1 for i in (t - 2, t - 1, t)] for t in range(n)],
                   np.int32)
    return dict(frames=rng.uniform(0.5, 2.0, (n, H, W)).astype(np.float16), idx=idx,
                proprio=rng.normal(size=(n, PROPRIO_DIM)).astype(np.float32),
                priv=_privileged(rng, n),
                act=rng.uniform(-1, 1, (n, 7)).astype(np.float32),
                drove=np.zeros((n, 7), np.float32), palm_px=rng.integers(0, 60, n),
                success=True, outcome="contact")


def test_resume_rebuilds_the_capped_dataset_and_checks_each_round(tmp_path):
    import argparse

    import scripts.train_e2e_student as T

    steps = {0: 50, 1: 30, 2: 30, 3: 30}  # per round; a cap of 100 keeps rounds 0 and 3

    def episodes(j):  # what round j collects: two episodes, one failing in odd rounds
        a, b = _fake_episode(steps[j] - 10, seed=j), _fake_episode(10, seed=10 + j)
        b["success"] = j % 2 == 0
        return [a, b]

    rows, data = [], Dataset(cap=100)
    for j in steps:  # rounds.jsonl as the training loop writes it
        eps = episodes(j)
        rows.append(dict(round=j, episodes=len(eps),
                         rollout_success=float(np.mean([e["success"] for e in eps])),
                         dropped_rounds=data.add(j, eps), n=len(data)))
    (tmp_path / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert T.kept_rounds(rows, 2) == [0, 2] and T.kept_rounds(rows, 3) == [0, 3]

    calls = []

    def fake_collect(n, bank, teacher, net, workers, seed, palm_label):
        calls.append((n, net, seed))
        return episodes(seed - 300)

    class _Loaded:
        def __init__(self, path):
            self.net = path.name

    args = argparse.Namespace(cap=100, warm_steps=500, round_steps=300, bank="b", teacher="t",
                              workers=8, seed=3, no_palm_label=True)
    rebuilt = T.rebuild_dataset(tmp_path, 3, args, fake_collect, _Loaded)
    # Only the kept rounds, each with its own seed and driver (round 0: the teacher).
    assert calls == [(500, None, 300), (300, "ckpt_round2.pt", 303)]
    assert [b["round"] for b in rebuilt.blocks] == [0, 3] and len(rebuilt) == rows[3]["n"]
    for a, b in zip(rebuilt.blocks, data.blocks):
        assert np.array_equal(a["act"], b["act"]) and np.array_equal(a["frames"], b["frames"])
    # A round that comes back different stops the resume.
    rows[3]["rollout_success"] = 0.25
    (tmp_path / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="round 3 collected again"):
        T.rebuild_dataset(tmp_path, 3, args, fake_collect, _Loaded)

    # The resume check: same arguments apart from --rounds/--workers, from the last round.
    saved = dict(vars(args), rounds=3, warm_noise_steps=0, warm_drivers=[])
    (tmp_path / "config.json").write_text(json.dumps(dict(args={k: str(v) for k, v in
                                                               saved.items()})))
    T._resume_check(tmp_path, 3, argparse.Namespace(**dict(saved, rounds=15, workers=4,
                                                         resume_from=3)))
    with pytest.raises(SystemExit, match="different arguments"):
        T._resume_check(tmp_path, 3, argparse.Namespace(**dict(saved, rounds=15, cap=99)))
    with pytest.raises(SystemExit, match="last round"):
        T._resume_check(tmp_path, 2, argparse.Namespace(**dict(saved, rounds=15)))
    with pytest.raises(SystemExit, match="nothing after"):
        T._resume_check(tmp_path, 3, argparse.Namespace(**saved))


def test_dataset_caps_by_dropping_the_oldest_student_round():
    data = Dataset(cap=100)
    assert data.add(0, [_fake_episode(30), _fake_episode(20)]) == []
    assert data.add(1, [_fake_episode(30)]) == []
    assert data.add(2, [_fake_episode(30)]) == [1]  # 110 > 100: round 1 goes, round 0 stays
    assert [b["round"] for b in data.blocks] == [0, 2] and len(data) == 80
    assert data.add(3, [_fake_episode(60)]) == [2]
    assert [b["round"] for b in data.blocks] == [0, 3] and len(data) == 110  # newest is kept
    b = data.batch(np.arange(len(data)))
    assert b["depth"].shape == (110, 3, 8, 10) and b["act"].shape == (110, 7)
    # Padding reads as zeros; round 0's second episode reads its own frames.
    assert np.all(b["depth"][0, :2] == 0) and np.all(b["depth"][0, 2] > 0)
    blk = data.blocks[0]
    assert np.array_equal(b["depth"][32, 2], blk["frames"][32]) and blk["idx"][32, 2] == 32


def test_episode_index_and_batches_cover_every_step_once():
    data = Dataset(cap=100)
    data.add(0, [_fake_episode(30), _fake_episode(20)])
    data.add(1, [_fake_episode(30)])
    data.add(2, [_fake_episode(15), _fake_episode(25)])  # drops round 1
    assert data.episodes() == [(0, 30), (30, 20), (50, 15), (65, 25)]
    batches = list(_episode_batches(data, 40, np.random.default_rng(0)))
    ids = np.concatenate([i for i, _ in batches])
    assert np.array_equal(np.sort(ids), np.arange(len(data)))
    for i, lengths in batches:
        assert len(i) == sum(lengths) and np.all(np.diff(i) > 0)
        assert sum(lengths[:-1]) < 40  # a batch closes once it reaches 40 steps


def test_fit_lowers_the_error_on_its_data():
    data = Dataset(cap=1000)
    data.add(0, [_fake_episode(64, H=24, W=32)])
    net = StudentNet(*data.proprio_stats(), z_far=3.0, shape=(24, 32))
    before, _, nan = fit(net, data, epochs=1, lr=0.0, shift=None)
    after, px, _ = fit(net, data, epochs=60, batch_size=32, lr=1e-3, shift=(2, 3))
    assert np.isnan(nan)  # no pose loss
    assert len(after) == len(px) == 64 and after.mean() < 0.5 * before.mean()
    gru = RecurrentStudentNet(*data.proprio_stats(), z_far=3.0, shape=(24, 32))
    before, _, _ = fit(gru, data, epochs=1, lr=0.0, shift=None)
    after, _, _ = fit(gru, data, epochs=60, batch_size=32, lr=1e-3, shift=(2, 3))
    assert after.mean() < 0.5 * before.mean()
    s = phase_stats("fit", after, px, 20)
    assert set(s) == {"fit_mse", "fit_frac_hidden", "fit_mse_hidden", "fit_mse_visible"}


def test_collect_label_save_and_score(tmp_path):
    bank = build_bank(2, "nominal", first_seed=0)
    save_bank(bank, tmp_path / "bank.pkl")
    model = ParallelPPO(1, dict(bank=bank), seed=0, n_steps=64, batch_size=64)
    try:
        model.save_checkpoint(tmp_path / "teacher")
    finally:
        model.close()
    args = (tmp_path / "bank.pkl", tmp_path / "teacher")
    episodes = collect(60, *args, workers=2, seed=0, job_steps=20, job_episodes=1)
    assert sum(len(e["act"]) for e in episodes) >= 60 and len(episodes) >= 3  # several jobs
    assert all(np.array_equal(e["act"], e["drove"]) for e in episodes)
    # DART noise through the jobs: executed actions differ, labels stay the teacher's.
    noisy = collect(20, *args, workers=1, seed=0, job_steps=20, job_episodes=1,
                    noise_cov=0.01 * np.eye(7))
    assert np.array_equal(noisy[0]["act"][0], episodes[0]["act"][0])  # same job, same first state
    assert not np.array_equal(noisy[0]["act"], noisy[0]["drove"])
    assert np.abs(noisy[0]["drove"]).max() <= 1
    data = Dataset(cap=10_000)
    data.add(0, episodes)
    net = new_student(data)
    rolled = collect(10, *args, net, workers=1, seed=1)
    assert not np.array_equal(rolled[0]["act"], rolled[0]["drove"])  # the student drove
    save_student(net, tmp_path / "student.pt")
    student = load_student(tmp_path / "student.pt")
    obs = dict(depth=np.ones((3, 120, 212), np.float32), proprio=np.zeros(PROPRIO_DIM, np.float32))
    with th.no_grad():
        want = net.cpu()(th.as_tensor(obs["depth"])[None], th.as_tensor(obs["proprio"])[None])
    assert np.allclose(student(obs), want[0].numpy(), atol=1e-6)
    cfg = ExperimentConfig(name="t", split="val", n_seeds=1)
    r = run_policy_trial(cfg, Condition("student", 1.0), 0, student)
    assert not r.error and r.outcome in ("contact", "collision", "timeout")
    # The recurrent student: drives a rollout, saves, loads and scores.
    gru = new_student(data, "gru")
    rolled = collect(10, *args, gru, workers=1, seed=2)
    assert not np.array_equal(rolled[0]["act"], rolled[0]["drove"])
    save_student(gru, tmp_path / "gru.pt")
    student = load_student(tmp_path / "gru.pt")
    assert isinstance(student.net, RecurrentStudentNet)
    r = run_policy_trial(cfg, Condition("student", 1.0), 0, student)
    assert not r.error and r.outcome in ("contact", "collision", "timeout")
