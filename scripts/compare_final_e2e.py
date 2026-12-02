"""Tables for the final e2e comparison (docs/e2e_student_design.md section
7i): per method, success, contact without collision, collision and timeout
with Wilson 95% intervals, mean loss with a bootstrap interval, and the
median rotation error at contact; then the five pre-specified paired
comparisons (exact McNemar on success, paired bootstrap on loss), each
family Holm-corrected across the five; then, as an exploratory table, the
same tests for every pair of methods, Holm-corrected across all 15.

    python scripts/compare_final_e2e.py val      # validation seeds 100-299 (the checks)
    python scripts/compare_final_e2e.py eval     # evaluation seeds 2000-2399

Methods and checkpoints are fixed in section 7i before the evaluation.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dap.scoring import dap_loss  # noqa: E402
from dap.stats import bootstrap_mean_ci, holm, mcnemar_exact, paired_bootstrap, wilson  # noqa: E402

# name: (checkpoint, its folder under results/student_check) -- the fixed methods
METHODS = {
    "dagger_c1": "dagger_c1_ckpt_round13",
    "dagger_c1_noE4": "dagger_c1_noE4_ckpt_round15",
    "dagger_c1_noE4_noE3": "dagger_c1_noE4_noE3_ckpt_round15",
    "dagger_c1_noE4_noE3_stack": "dagger_c1_noE4_noE3_stack_ckpt_round13",
    "dagger_a1": "dagger_a1_ckpt_round15",
    "published_student": "published_student",
}
COMPARISONS = [("dagger_c1", "dagger_c1_noE4"), ("dagger_c1_noE4", "dagger_c1_noE4_noE3"),
               ("dagger_c1_noE4_noE3", "dagger_c1_noE4_noE3_stack"),
               ("dagger_c1_noE4_noE3_stack", "dagger_a1"), ("dagger_c1", "published_student")]
EVAL = ROOT / "results" / "final_eval" / "e2e_2000_2399" / "trials.jsonl"


def load(which):
    """{method: {seed: row}}."""
    out = {}
    if which == "eval":
        for r in map(json.loads, open(EVAL)):
            out.setdefault(r["planner"], {})[r["seed"]] = r
        return out
    for name, folder in METHODS.items():
        rows = map(json.loads, open(ROOT / "results" / "student_check" / folder / "trials.jsonl"))
        out[name] = {r["seed"]: r for r in rows if r["planner"] in ("student", name)}
    return out


def table(rows):
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def main():
    which = sys.argv[1]
    data = load(which)
    seeds = sorted(next(iter(data.values())))
    for name in METHODS:
        assert sorted(data[name]) == seeds, name
    print(f"{which}: seeds {seeds[0]}-{seeds[-1]} (n = {len(seeds)})\n")
    print("| Method | Success | Contact | Collision | Timeout | Loss | Median rot err at contact |")
    print("|---|---|---|---|---|---|---|")
    loss = {}
    for name in METHODS:
        rows = [data[name][s] for s in seeds]
        t = table(rows)
        n = len(rows)
        cells = []
        for k in (int(t["success"].sum()), *(int((t["outcome"] == o).sum())
                                             for o in ("contact", "collision", "timeout"))):
            lo, hi = wilson(k, n)
            cells.append(f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]")
        loss[name] = dap_loss(t)
        m, lo, hi = bootstrap_mean_ci(loss[name])
        rot = t["rot_err"][t["outcome"] == "contact"].astype(float)
        err = [o for o in t["outcome"] if o not in ("contact", "collision", "timeout")]
        print(f"| {name} | " + " | ".join(cells) + f" | {m:.2f} [{lo:.2f}, {hi:.2f}] | "
              f"{np.median(rot):.1f}° |" + (f" ({len(err)} other outcomes)" if err else ""))
    print("\nPaired (first minus second; Holm across the five, per family):\n")
    res = [_paired(data, seeds, loss, a, b) for a, b in COMPARISONS]
    _paired_table(res)
    print("\nExploratory, not pre-specified: every pair (Holm across all of them, per family):\n")
    names = list(METHODS)
    _paired_table([_paired(data, seeds, loss, a, b)
                   for i, a in enumerate(names) for b in names[i + 1:]])


def _paired(data, seeds, loss, a, b):
    sa = [data[a][s]["success"] for s in seeds]
    sb = [data[b][s]["success"] for s in seeds]
    return a, b, mcnemar_exact(sa, sb), paired_bootstrap(loss[a], loss[b])


def _paired_table(res):
    p_succ = holm([m["p"] for *_, m, _ in res])
    p_loss = holm([pb["p_boot"] for *_, pb in res])
    print("| Comparison | Only first / only second | Success diff | McNemar p | Holm p "
          "| Loss diff [95%] | Bootstrap p | Holm p |")
    print("|---|---|---|---|---|---|---|---|")
    for (a, b, m, pb), hs, hl in zip(res, p_succ, p_loss):
        print(f"| {a} vs {b} | {m['a_only']} / {m['b_only']} | {100 * m['diff']:+.1f} pts "
              f"| {m['p']:.2g} | {hs:.2g} | {pb['mean_diff']:+.2f} [{pb['lo']:+.2f}, "
              f"{pb['hi']:+.2f}] | {pb['p_boot']:.2g} | {hl:.2g} |")


if __name__ == "__main__":
    main()
