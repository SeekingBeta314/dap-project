"""The student check (docs/e2e_student_design.md section 3): the selected student,
servo_depth (the classical controller on the same frames), servo_gt_cam
(servo_depth with perfect perception) and the frozen teacher on the same
validation seeds of the `student_check` config below (100-299, disjoint
from the 0-99 rounds are chosen on; defined here rather than in
dap.experiment.CONFIGS, whose source hash the published perception study
records), then scripts/analyze.py's tables (Wilson
intervals, exact McNemar, paired loss). A check, not H1: the evaluation seeds
are not touched.

    python scripts/check_e2e_student.py results/student/dagger_a1/ckpt_round15.pt --workers 4

Writes results/student_check/<run>_<checkpoint>/: config.json, trials.jsonl,
and analyze.py's summary.csv, paired.csv, by_speed.csv and figures.
"""

import argparse
import gc
import json
import sys
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dap.experiment import Condition, ExperimentConfig  # noqa: E402
from scripts.analyze import DEFAULT_SPEED_BINS, analyze  # noqa: E402

PLANNERS = ("student", "servo_depth", "servo_gt_cam", "teacher")
TEACHER = ROOT / "results" / "teacher" / "dagger_15" / "ckpt_dagger13"
CONFIG = ExperimentConfig(name="student_check", n_seeds=200, split="val", first_seed=100,
                          notes="Student check on validation seeds 100-299, not a result.")


def _run_one(args):
    planner, seed, ckpt = args
    from dap.policy_eval import run_policy_trial

    gc.collect()  # the previous trial's scene (the renderer leak, dap.e2e_student.collect)
    cfg, cond = CONFIG, Condition(planner, 1.0)
    if planner in ("servo_depth", "servo_gt_cam"):
        from dap import baselines
        from dap.trial import run_trial

        factory = getattr(baselines, f"{planner}_factory")
        return run_trial(cfg, cond, seed, camera=baselines.SERVO_DEPTH_CAMERA,
                         controller_factory=factory).to_dict()
    if planner == "student":
        import torch as th

        from dap.e2e_student import load_student

        th.set_num_threads(1)
        return run_policy_trial(cfg, cond, seed, load_student(ckpt)).to_dict()
    from dap.teacher import load_teacher

    return run_policy_trial(cfg, cond, seed, load_teacher(str(TEACHER)),
                            allow_privileged=True).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, help="a student checkpoint (.pt)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = CONFIG
    out = ROOT / "results" / "student_check" / f"{args.checkpoint.parent.name}_{args.checkpoint.stem}"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(
        {"config": cfg.name, "seeds": [cfg.first_seed, cfg.first_seed + cfg.n_seeds - 1],
         "checkpoint": str(args.checkpoint), "teacher": str(TEACHER), "planners": PLANNERS,
         "started": datetime.now().isoformat(timespec="seconds")}, indent=2))
    jobs = [(p, s, str(args.checkpoint)) for p in PLANNERS for s in cfg.seeds()]
    # Fresh workers every 25 trials: each rendered scene leaks GPU resources
    # and many outstanding scenes hang the renderer (dap.e2e_student.collect).
    with get_context("spawn").Pool(args.workers, maxtasksperchild=25) as pool, \
            open(out / "trials.jsonl", "w") as f:
        for i, row in enumerate(pool.imap_unordered(_run_one, jobs), 1):
            f.write(json.dumps(row) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} trials", flush=True)
    analyze(out, [float(v) for v in DEFAULT_SPEED_BINS.split(",")])


if __name__ == "__main__":
    main()
