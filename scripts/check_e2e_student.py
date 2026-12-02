"""The student check (docs/e2e_student_design.md section 3): the selected student,
servo_depth (the classical controller on the same frames), servo_gt_cam
(servo_depth with perfect perception) and the frozen teacher on the same
validation seeds of the `student_check` config below (100-299, disjoint
from the 0-99 rounds are chosen on; defined here rather than in
dap.experiment.CONFIGS, whose source hash the published perception study
records), then scripts/analyze.py's tables (Wilson
intervals, exact McNemar, paired loss). A check, not H1: the evaluation seeds
are not touched.

    python scripts/check_e2e_student.py results/student/dagger_a1/ckpt_round15.pt

Every trial runs on its frozen scenario (dap.e2e_runner.frozen_scenarios:
the same trial as sampling afresh), and the three planners that do not
depend on the student are rerun only when their code changes
(`_baseline_cache`; --fresh-baselines reruns them anyway).

Writes results/student_check/<run>_<checkpoint>/: config.json, trials.jsonl,
and analyze.py's summary.csv, paired.csv, by_speed.csv and figures.
"""

import argparse
import gc
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dap.e2e_runner import CACHE, frozen_scenarios, run_jobs, scenes_per_job  # noqa: E402
from dap.experiment import Condition, ExperimentConfig  # noqa: E402
from scripts.analyze import DEFAULT_SPEED_BINS, analyze  # noqa: E402

PLANNERS = ("student", "servo_depth", "servo_gt_cam", "teacher")
TEACHER = ROOT / "results" / "teacher" / "dagger_15" / "ckpt_dagger13"
CONFIG = ExperimentConfig(name="student_check", n_seeds=200, split="val", first_seed=100,
                          notes="Student check on validation seeds 100-299, not a result.")


def _run_one(args):
    planner, seed, ckpt, frozen = args
    from dap.policy_eval import run_policy_trial

    gc.collect()  # the previous trial's scene (the renderer leak, dap.e2e_student.collect)
    cfg, cond = CONFIG, Condition(planner, 1.0)
    if planner in ("servo_depth", "servo_gt_cam"):
        from dap import baselines
        from dap.trial import run_trial

        factory = getattr(baselines, f"{planner}_factory")
        return run_trial(cfg, cond, seed, camera=baselines.SERVO_DEPTH_CAMERA,
                         controller_factory=factory, frozen_scenario=frozen).to_dict()
    if planner == "student":
        import torch as th

        from dap.e2e_student import load_student

        th.set_num_threads(1)
        return run_policy_trial(cfg, cond, seed, load_student(ckpt),
                                frozen_scenario=frozen).to_dict()
    from dap.teacher import load_teacher

    return run_policy_trial(cfg, cond, seed, load_teacher(str(TEACHER)),
                            allow_privileged=True, frozen_scenario=frozen).to_dict()


def _run_many(jobs, beat):
    """Trials in one fresh process (dap.e2e_runner.run_jobs)."""
    rows = []
    for job in jobs:
        rows.append(_run_one(job))
        beat.value = time.time()
    return rows


def _baseline_cache():
    """Where the rows of the planners other than the student are kept: they
    do not depend on the student, so a check reuses them while nothing they
    depend on has changed (the key hashes every dap module but the e2e
    student's, the models, this script, the teacher checkpoint and the
    Drake version)."""
    import importlib.metadata

    h = hashlib.sha256(importlib.metadata.version("drake").encode())
    files = [f for f in sorted(ROOT.glob("dap/**/*.py")) + sorted(ROOT.glob("models/**/*"))
             + [Path(__file__).resolve()] + sorted(TEACHER.parent.glob(TEACHER.name + ".*"))
             if f.is_file() and f.name not in ("e2e_student.py", "e2e_runner.py")]
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return CACHE / f"check_baselines_{h.hexdigest()[:16]}.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, help="a student checkpoint (.pt)")
    ap.add_argument("--workers", type=int, default=8,
                    help="rendering processes (results do not depend on it)")
    ap.add_argument("--fresh-baselines", action="store_true",
                    help="rerun the other planners instead of reusing their cached rows")
    args = ap.parse_args()

    cfg = CONFIG
    out = ROOT / "results" / "student_check" / f"{args.checkpoint.parent.name}_{args.checkpoint.stem}"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(
        {"config": cfg.name, "seeds": [cfg.first_seed, cfg.first_seed + cfg.n_seeds - 1],
         "checkpoint": str(args.checkpoint), "teacher": str(TEACHER), "planners": PLANNERS,
         "baseline_cache": _baseline_cache().name,
         "started": datetime.now().isoformat(timespec="seconds")}, indent=2))
    seeds = list(cfg.seeds())
    frozen = frozen_scenarios(cfg.scenario, cfg.split, seeds, args.workers)
    cache = _baseline_cache()
    rows = {}
    if cache.exists() and not args.fresh_baselines:
        for line in open(cache):
            r = json.loads(line)
            rows[r["planner"], r["seed"]] = r
        print(f"reusing {len(rows)} baseline rows from {cache.name}", flush=True)
    jobs = [(p, s, str(args.checkpoint), frozen[s]) for p in PLANNERS for s in seeds
            if p == "student" or (p, s) not in rows]
    # Fresh processes of at most SCENE_BUDGET // RENDER_SLOTS trials: each
    # rendered scene leaks GPU resources and many outstanding scenes hang
    # the renderer (dap.e2e_runner).
    size = min(scenes_per_job(), -(-len(jobs) // args.workers))
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
    done = 0
    for _, part in run_jobs(_run_many, chunks, args.workers,
                            preload=("dap.policy_eval", "dap.trial", "dap.e2e_student")):
        for r in part:
            rows[r["planner"], r["seed"]] = r
        done += len(part)
        print(f"{done}/{len(jobs)} trials", flush=True)
    new_baselines = [rows[p, s] for p, s, _, _ in jobs if p != "student"]
    if new_baselines:
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(cache, "a") as f:
            for r in new_baselines:
                f.write(json.dumps(r) + "\n")
    with open(out / "trials.jsonl", "w") as f:
        for p in PLANNERS:
            for s in seeds:
                f.write(json.dumps(rows[p, s]) + "\n")
    analyze(out, [float(v) for v in DEFAULT_SPEED_BINS.split(",")])


if __name__ == "__main__":
    main()
