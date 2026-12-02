"""Paired comparison of the two depth students, both teachers and the
camera baselines on fresh validation seeds (a check, not an evaluation:
evaluation seeds are not touched).

  e2e_student      ours, depth to joint velocities (dap/e2e_student.py)
  spatial_student  the published pose-bottleneck student (models/policies/student.pt)
  teacher_ours     results/teacher/dagger_15/ckpt_dagger13 (privileged)
  teacher_pub      models/policies/teacher (privileged)
  servo_gt_cam     the servo given the true palm at camera timing
  servo_depth      the same servo on the depth frames

Validation seeds 1000-1399: no earlier work used validation seeds above 571.

Beyond scripts/analyze.py's tables it reports "palm_ok": a contact with the
palm normals antiparallel within the success tolerance (angle_err <= 15 deg),
the finger roll ignored. palm_ok and not success = the palms met properly but
the finger direction was off.

    python scripts/compare_students.py results/student/dagger_a1/ckpt_round15.pt --workers 8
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
from dap.scoring import ROT_TOL_DEFAULT  # noqa: E402
from scripts.analyze import DEFAULT_SPEED_BINS, analyze, load  # noqa: E402

PLANNERS = ("e2e_student", "spatial_student", "teacher_ours", "teacher_pub",
            "servo_gt_cam", "servo_depth")
TEACHERS = {"teacher_ours": ROOT / "results" / "teacher" / "dagger_15" / "ckpt_dagger13",
            "teacher_pub": ROOT / "models" / "policies" / "teacher"}
SPATIAL = ROOT / "models" / "policies" / "student.pt"
CONFIG = ExperimentConfig(name="student_compare", n_seeds=400, split="val", first_seed=1000,
                          notes="Paired student comparison on validation seeds 1000-1399, "
                                "not a result.")


def _run_one(args):
    planner, seed, ckpt = args
    from dap.policy_eval import run_policy_trial

    gc.collect()  # the previous trial's scene (the renderer leak, dap.e2e_student.collect)
    cfg, cond = CONFIG, Condition(planner, 1.0)
    if planner in ("servo_depth", "servo_gt_cam"):
        from dap import baselines
        from dap.trial import run_trial

        return run_trial(cfg, cond, seed, camera=baselines.SERVO_DEPTH_CAMERA,
                         controller_factory=getattr(baselines, f"{planner}_factory")).to_dict()
    import torch as th

    th.set_num_threads(1)
    if planner == "e2e_student":
        from dap.e2e_student import load_student

        return run_policy_trial(cfg, cond, seed, load_student(ckpt)).to_dict()
    if planner == "spatial_student":
        from dap.student import load_student

        return run_policy_trial(cfg, cond, seed, load_student(SPATIAL)).to_dict()
    from dap.teacher import load_teacher

    return run_policy_trial(cfg, cond, seed, load_teacher(str(TEACHERS[planner])),
                            allow_privileged=True).to_dict()


def palm_tables(out):
    """Success / palm_ok / finger-only failure per planner (Wilson), and
    exact McNemar on success and on palm_ok for every pair."""
    import itertools

    import pandas as pd

    from dap.stats import holm, mcnemar_exact, wilson

    df, _ = load(out)
    df["palm_ok"] = (df.outcome == "contact") & (df.angle_err <= ROT_TOL_DEFAULT)
    df["finger_only"] = df.palm_ok & ~df.success
    rows = []
    for p in PLANNERS:
        g = df[df.planner == p]
        row = {"planner": p, "n": len(g)}
        for col in ("success", "palm_ok", "finger_only"):
            k = int(g[col].sum())
            lo, hi = wilson(k, len(g))
            row.update({col: k, f"{col}_rate": k / len(g), f"{col}_lo": lo, f"{col}_hi": hi})
        row.update({"contact": int((g.outcome == "contact").sum()),
                    "collision": int((g.outcome == "collision").sum()),
                    "timeout": int((g.outcome == "timeout").sum())})
        rows.append(row)
    rates = pd.DataFrame(rows)
    pairs = []
    for a, b in itertools.combinations(PLANNERS, 2):
        A = df[df.planner == a].set_index("seed")
        B = df[df.planner == b].set_index("seed")
        seeds = A.index.intersection(B.index)
        for col in ("success", "palm_ok"):
            mc = mcnemar_exact(A.loc[seeds, col].values, B.loc[seeds, col].values)
            pairs.append({"metric": col, "a": a, "b": b, "n_pairs": len(seeds),
                          "a_rate": A.loc[seeds, col].mean(), "b_rate": B.loc[seeds, col].mean(),
                          "a_only": mc["a_only"], "b_only": mc["b_only"], "p": mc["p"]})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = holm(pairs.p.to_numpy(float))
    rates.to_csv(out / "palm_rates.csv", index=False)
    pairs.to_csv(out / "palm_paired.csv", index=False)
    print("\nsuccess, palm_ok (normals within 15 deg, roll ignored), finger-only failures:")
    print(rates.round(3).to_string(index=False))
    print("\nexact McNemar (Holm over these tests):")
    print(pairs.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, help="our e2e student checkpoint (.pt)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-seeds", type=int, default=CONFIG.n_seeds, help="fewer for a smoke test")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    CONFIG.n_seeds = args.n_seeds
    out = args.out or ROOT / "results" / "student_compare" / (
        f"{args.checkpoint.parent.name}_{args.checkpoint.stem}")
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    seeds = list(CONFIG.seeds())
    (out / "config.json").write_text(json.dumps(
        {"config": CONFIG.name, "split": CONFIG.split, "seeds": [seeds[0], seeds[-1]],
         "e2e_checkpoint": str(args.checkpoint), "spatial_checkpoint": str(SPATIAL),
         "teachers": {k: str(v) for k, v in TEACHERS.items()}, "planners": PLANNERS,
         "started": datetime.now().isoformat(timespec="seconds")}, indent=2))
    jobs = [(p, s, str(args.checkpoint)) for p in PLANNERS for s in seeds]
    # Fresh workers every 25 trials: each rendered scene leaks renderer
    # resources (dap.e2e_student.collect).
    with get_context("spawn").Pool(args.workers, maxtasksperchild=25) as pool, \
            open(out / "trials.jsonl", "w") as f:
        for i, row in enumerate(pool.imap_unordered(_run_one, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} trials", flush=True)
    analyze(out, [float(v) for v in DEFAULT_SPEED_BINS.split(",")])
    palm_tables(out)


if __name__ == "__main__":
    main()
