"""The depth student's plumbing (dap/e2e_student.py): the random shift, frames
stored once per episode, the capped dataset, the refit, collection with the
teacher's labels, and scoring through dap.policy_eval. Nothing here checks
that the student learns the task."""

import numpy as np
import torch as th

from dap.bank import build_bank, save_bank
from dap.envs.dap_env import FRAME_STACK, PRIVILEGED_DIM, PRIVILEGED_LAYOUT, PROPRIO_DIM
from dap.experiment import Condition, ExperimentConfig
from dap.policy_eval import run_policy_trial
from dap.e2e_student import (POSE_DIM, Dataset, RecurrentStudentNet, StudentNet, VisibilityEnv,
                         _episode, _episode_batches, collect, fit, load_student, new_student,
                         phase_stats, pose_error, pose_targets, random_shift, save_student)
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
