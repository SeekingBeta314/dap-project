"""The final comparison of the end-to-end students and the published student
on EVALUATION seeds (docs/e2e_student_design.md section 7i): one look per
method, after every method was fixed on validation seeds. Each method runs
once on the same frozen scenarios; the output folder must not exist, so the
evaluation cannot be repeated by accident.

    python scripts/final_eval_e2e.py \
        --method dagger_c1=results/student/dagger_c1/ckpt_round13.pt ... \
        --published published_student=models/policies/student.pt

Writes results/final_eval/<name>/: config.json (methods, checkpoint SHA-256,
seeds, start time), trials.jsonl, and scripts/analyze.py's tables.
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
from dap.e2e_runner import frozen_scenarios, run_jobs, scenes_per_job  # noqa: E402
from dap.experiment import Condition, ExperimentConfig  # noqa: E402
from scripts.analyze import DEFAULT_SPEED_BINS, analyze  # noqa: E402

FIRST_SEED, N_SEEDS = 2000, 400  # evaluation split; untouched before (section 7i)


def _config():
    return ExperimentConfig(name="e2e_final_eval", split="eval", first_seed=FIRST_SEED,
                            n_seeds=N_SEEDS, notes="Final e2e comparison, section 7i.")


def _run_one(job):
    cfg, name, kind, ckpt, seed, frozen = job
    import torch as th

    from dap.policy_eval import run_policy_trial

    gc.collect()  # the previous trial's scene (the renderer leak, dap.e2e_runner)
    th.set_num_threads(1)
    if kind == "e2e":
        from dap.e2e_student import load_student
    else:
        from dap.student import load_student
    return run_policy_trial(cfg, Condition(name, 1.0), seed, load_student(ckpt),
                            frozen_scenario=frozen).to_dict()


def _run_many(jobs, beat):
    rows = []
    for job in jobs:
        rows.append(_run_one(job))
        beat.value = time.time()
    return rows


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(cfg, methods, out, workers=8):
    """Runs every (name, checkpoint, kind) in `methods` on `cfg`'s seeds,
    each on the same frozen scenario, into the new folder `out`."""
    out.mkdir(parents=True)  # fails if it exists: one look
    (out / "config.json").write_text(json.dumps(dict(
        config=cfg.name, split=cfg.split, seeds=[cfg.first_seed, cfg.first_seed + cfg.n_seeds - 1],
        methods=[dict(name=n, checkpoint=c, kind=k, sha256=_sha256(ROOT / c))
                 for n, c, k in methods],
        started=datetime.now().isoformat(timespec="seconds")), indent=2))
    seeds = list(cfg.seeds())
    frozen = frozen_scenarios(cfg.scenario, cfg.split, seeds, workers)
    jobs = [(cfg, n, k, str(ROOT / c), s, frozen[s]) for n, c, k in methods for s in seeds]
    size = min(scenes_per_job(), -(-len(jobs) // workers))
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
    rows, done = {}, 0
    for _, part in run_jobs(_run_many, chunks, workers,
                            preload=("dap.policy_eval", "dap.e2e_student", "dap.student")):
        for r in part:
            rows[r["planner"], r["seed"]] = r
        done += len(part)
        print(f"{done}/{len(jobs)} trials", flush=True)
    with open(out / "trials.jsonl", "w") as f:
        for n, _, _ in methods:
            for s in seeds:
                f.write(json.dumps(rows[n, s]) + "\n")
    analyze(out, [float(v) for v in DEFAULT_SPEED_BINS.split(",")])
    print("wrote", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e2e_2000_2399")
    ap.add_argument("--method", action="append", default=[], metavar="NAME=CKPT",
                    help="an end-to-end student (dap.e2e_student)")
    ap.add_argument("--published", action="append", default=[], metavar="NAME=CKPT",
                    help="a published student (dap.student)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    methods = [(*m.split("=", 1), "e2e") for m in args.method] + \
              [(*m.split("=", 1), "published") for m in args.published]
    evaluate(_config(), methods, ROOT / "results" / "final_eval" / args.name, args.workers)


if __name__ == "__main__":
    main()
