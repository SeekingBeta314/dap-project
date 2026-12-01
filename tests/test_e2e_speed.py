"""The e2e student's faster collection and evaluation (dap/e2e_runner.py)
give the same results as the straightforward way."""

import pickle

import numpy as np
import torch as th

from dap import e2e_runner
from dap.bank import ScenarioBank, build_bank, save_bank
from dap.e2e_student import VisibilityEnv, _episode, collect
from dap.experiment import Condition, ExperimentConfig
from dap.policy_eval import run_policy_trial
from dap.teacher import ParallelPPO, load_teacher

KEYS = ("frames", "idx", "proprio", "priv", "act", "drove", "palm_px", "success", "outcome")


def _one_process(bank, teacher_path, seed, n_episodes):
    """A collection job as one process runs it (the reference)."""
    th.set_num_threads(1)
    env = VisibilityEnv(obs_mode="pixels", bank=bank)
    teacher = load_teacher(teacher_path)
    obs, info = env.reset(seed=seed)
    out = []
    for _ in range(n_episodes):
        ep, (obs, info) = _episode(env, obs, info, teacher, None)
        out.append(ep)
    return out


def _square(x, beat):
    return x * x


def _follow_up(x, beat):
    return x


def test_run_jobs_keeps_order_and_runs_follow_ups():
    assert e2e_runner.run_ordered(_square, [3, 1, 2], workers=2) == [9, 1, 4]
    got = dict(e2e_runner.run_jobs(_follow_up, [5, 2], workers=2,
                                   follow=lambda i, r: r - 1 if r > 0 else None))
    assert sorted(got.values()) == [0, 0, 1, 1, 2, 2, 3, 4, 5]


def test_lazy_bank_rebuilds_the_same_scenarios(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e_runner, "CACHE", tmp_path / "cache")
    bank = build_bank(3, "nominal", first_seed=0)
    save_bank(bank, tmp_path / "bank.pkl")
    lazy = e2e_runner.lazy_bank(e2e_runner.lazy_bank_path(tmp_path / "bank.pkl"))
    full = ScenarioBank(tmp_path / "bank.pkl")
    assert len(lazy) == len(full) == 3 and lazy.preset == full.preset
    for i in range(3):
        assert pickle.dumps(lazy.specs[i]) == pickle.dumps(full.specs[i])


def test_collection_in_parts_equals_one_process(tmp_path, monkeypatch):
    """A job split over several processes (the env's RNG carried between
    them) gives exactly the episodes one process gives."""
    monkeypatch.setattr(e2e_runner, "CACHE", tmp_path / "cache")
    # 2 episodes per process
    monkeypatch.setattr(e2e_runner, "SCENE_BUDGET", 2 * e2e_runner.RENDER_SLOTS)
    bank = build_bank(4, "nominal", first_seed=0)
    save_bank(bank, tmp_path / "bank.pkl")
    model = ParallelPPO(1, dict(bank=bank), seed=0, n_steps=64, batch_size=64)
    try:
        model.save_checkpoint(tmp_path / "teacher")
    finally:
        model.close()
    got = collect(1, tmp_path / "bank.pkl", tmp_path / "teacher", workers=1, seed=3,
                  job_steps=10**6, job_episodes=5)
    want = _one_process(ScenarioBank(tmp_path / "bank.pkl"), tmp_path / "teacher", 3000, 5)
    assert len(got) == len(want) == 5
    for a, b in zip(got, want):
        for k in KEYS:
            assert np.array_equal(a[k], b[k]), k


class _Zero:
    obs_mode = "pixels"

    def __call__(self, obs):
        return np.zeros(7)


def test_frozen_validation_scenarios_give_the_same_trials(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e_runner, "CACHE", tmp_path / "cache")
    frozen = e2e_runner.frozen_scenarios("nominal", "val", [0, 1], workers=2)
    cfg = ExperimentConfig(name="t", split="val", n_seeds=2)
    volatile = {"wall_time_s", "step_ms_mean", "step_ms_p95", "step_ms_max", "sample_s"}
    for s in (0, 1):
        a = run_policy_trial(cfg, Condition("student", 1.0), s, _Zero()).to_dict()
        b = run_policy_trial(cfg, Condition("student", 1.0), s, _Zero(),
                             frozen_scenario=frozen[s]).to_dict()
        assert {k: str(v) for k, v in a.items() if k not in volatile} == \
            {k: str(v) for k, v in b.items() if k not in volatile}
