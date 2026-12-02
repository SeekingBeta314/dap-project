"""Train the depth student by DAgger toward the frozen teacher
(docs/e2e_student_design.md).

    python scripts/train_e2e_student.py --name s1 --rounds 15 --workers 4
    python scripts/train_e2e_student.py --name g1 --arch gru    # the same, with a GRU
    python scripts/train_e2e_student.py --name a1 --aux-weight 1   # with the pose loss
    # spatial softmax, no shift, world-frame masked pose loss, mixed round 0 (section 7g)
    python scripts/train_e2e_student.py --name c1 --arch spatial_pub --shift 0 0 \
        --no-channels-last --aux-weight 1 --aux-targets world --aux-mask 0.35 \
        --warm-steps 10000 --warm-noise-steps 10000 \
        --noise-from results/student/dagger_e2a/ckpt_round0.pt \
        --warm-drivers results/student/dagger_a1/ckpt_round1.pt \
                       results/student/dagger_a1/ckpt_round3.pt --warm-driver-steps 5000

Round 0 can also mix in teacher-driven steps with DART noise on the executed
actions (--warm-noise-steps; labels stay clean) and steps driven by earlier
student checkpoints (--warm-drivers), all labelled by the teacher.

A finished run continues to more rounds in its own folder with the same
arguments, a larger --rounds and --resume-from <its last round>: the rounds
the dataset cap kept are collected again (each must match rounds.jsonl) and
training goes on from that round's checkpoint (resume_round<K>.json records
the resume).

Round 0 is the teacher driving (--warm-steps steps, fitted for
--warm-epochs); each later round the student drives for --round-steps steps,
the teacher labels them, and the student is refitted on the whole capped
dataset for --epochs. After every round the student is checkpointed and
scored by dap.policy_eval on VALIDATION seeds 0..N-1 (selection: success,
then mean loss); evaluation seeds are never touched here.

Writes results/student/<name>/: config.json (arguments, git commit, bank
SHA-256), rounds.jsonl (per round: gap = the pre-refit student's squared
error to the teacher on its own new states; fit = the last epoch's training
error over the dataset; each split by whether the partner palm is hidden in
the newest frame; with --aux-weight, the pose head's normalized error on the
new states before refitting (gap_pose_mse) and in training (fit_pose_mse);
rollout outcomes; dataset size; timings), ckpt_round<k>.pt,
and val.jsonl (one row per validation trial, with the round and the mean
|a_t - a_t-1|; not a harness score).
"""

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dap.bank import provenance  # noqa: E402
from dap.experiment import Condition, ExperimentConfig  # noqa: E402
from dap.scoring import dap_loss  # noqa: E402
from dap.e2e_runner import frozen_scenarios, run_ordered, scenes_per_job  # noqa: E402
from dap.e2e_student import (Dataset, action_error_cov, collect, fit, load_student,  # noqa: E402
                             new_student, phase_stats, pose_error, save_student)
from scripts.train_teacher import _sha256  # noqa: E402


class _Recorder:
    """Passes the student through and keeps its actions (for smoothness)."""

    obs_mode = "pixels"

    def __init__(self, student):
        self.student, self.actions = student, []

    def __call__(self, obs):
        a = self.student(obs)
        self.actions.append(a)
        return a


def _eval_one(args):
    ckpt, seed, n_val, frozen = args
    from dap.policy_eval import run_policy_trial
    from dap.e2e_student import load_student

    th.set_num_threads(1)
    gc.collect()  # the previous trial's scene (dap.e2e_student.collect)
    cfg = ExperimentConfig(name="student_val", split="val", n_seeds=n_val)
    policy = _Recorder(load_student(ckpt))
    row = run_policy_trial(cfg, Condition("student", 1.0), seed, policy,
                           frozen_scenario=frozen).to_dict()
    a = np.array([np.zeros(7), *policy.actions])  # the env starts from a zero action
    row["mean_action_change"] = float(np.mean(np.linalg.norm(np.diff(a, axis=0), axis=1)))
    return row


def _eval_many(jobs, beat):
    """Validation trials in one fresh process (dap.e2e_runner.run_jobs)."""
    rows = []
    for job in jobs:
        rows.append(_eval_one(job))
        beat.value = time.time()
    return rows


def _teacher_val(teacher):
    """The teacher's own validation rows, by seed (from its training run)."""
    path = Path(teacher).parent / "val.jsonl"
    name = Path(teacher).name.removeprefix("ckpt_")
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in open(path)]
    return {r["seed"]: r for r in rows if str(r["checkpoint"]) == name}


def validate(out, ckpt, k, seeds, workers, teacher_rows, frozen):
    """Scores `ckpt` on `seeds`, each trial on its frozen scenario
    (dap.e2e_runner.frozen_scenarios: the same trial as sampling afresh),
    in seed order."""
    jobs = [(str(ckpt), s, len(seeds), frozen[s]) for s in seeds]
    size = min(scenes_per_job(), -(-len(jobs) // workers))
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
    rows = [r for part in run_ordered(_eval_many, chunks, workers,
                                      preload=("dap.policy_eval", "dap.e2e_student"))
            for r in part]
    with open(out / "val.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(dict(r, round=k)) + "\n")
    table = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    stats = dict(val_success=float(np.mean(table["success"])),
                 val_loss=float(np.nanmean(dap_loss(table))),
                 val_mean_action_change=float(np.mean(table["mean_action_change"])))
    for o in ("contact", "collision", "timeout"):
        stats[f"val_frac_{o}"] = float(np.mean(table["outcome"] == o))
    paired = [(teacher_rows[r["seed"]]["success"], r["success"]) for r in rows
              if r["seed"] in teacher_rows]
    if paired:  # discordant pairs against the teacher on the same seeds
        stats["val_only_teacher"] = sum(t and not s for t, s in paired)
        stats["val_only_student"] = sum(s and not t for t, s in paired)
    return stats


def kept_rounds(rows, k):
    """The rounds the dataset cap still holds after round `k`, from the
    `dropped_rounds` recorded in rounds.jsonl `rows`."""
    dropped = {j for r in rows[:k + 1] for j in r["dropped_rounds"]}
    return [j for j in range(k + 1) if j not in dropped]


def rebuild_dataset(out, k, args, collect_fn=collect, load_fn=load_student):
    """The capped dataset as it was after round `k` of the run in `out`:
    each round the cap kept is collected again with its own seed and driver
    (round 0 the teacher, round j the checkpoint of round j - 1), and must
    match the episode count and rollout success recorded for it."""
    rows = [json.loads(line) for line in open(out / "rounds.jsonl")]
    data = Dataset(args.cap)
    for j in kept_rounds(rows, k):
        net = None if j == 0 else load_fn(out / f"ckpt_round{j - 1}.pt").net
        episodes = collect_fn(args.warm_steps if j == 0 else args.round_steps, args.bank,
                              args.teacher, net, args.workers, seed=args.seed * 100 + j,
                              palm_label=not args.no_palm_label)
        got = (len(episodes), float(np.mean([e["success"] for e in episodes])))
        want = (rows[j]["episodes"], rows[j]["rollout_success"])
        if got != want:
            raise SystemExit(f"round {j} collected again: (episodes, rollout_success) {got}, "
                             f"recorded {want}; not resuming")
        if data.add(j, episodes):
            raise SystemExit(f"the cap dropped a round while rebuilding round {j}")
        print(f"rebuilt round {j}: {got[0]} episodes, rollout_success {got[1]:.4g}", flush=True)
    if len(data) != rows[k]["n"]:
        raise SystemExit(f"rebuilt dataset has {len(data)} steps, recorded {rows[k]['n']}")
    return data


def _resume_check(out, k, args):
    """Refuses a resume whose arguments differ from the run's (apart from
    --rounds and --workers), or that does not start from its last round."""
    saved = json.loads((out / "config.json").read_text())["args"]
    now = {key: str(v) for key, v in vars(args).items()}
    diff = {key: (saved[key], now[key]) for key in saved
            if key not in ("rounds", "workers", "resume_from") and saved[key] != now.get(key)}
    if diff:
        raise SystemExit(f"--resume-from with different arguments (saved, given): {diff}")
    if args.warm_noise_steps or args.warm_drivers:
        raise SystemExit("--resume-from does not rebuild a mixed round 0")
    done = [json.loads(line)["round"] for line in open(out / "rounds.jsonl")]
    if done != list(range(k + 1)) or (out / f"ckpt_round{k + 1}.pt").exists():
        raise SystemExit(f"{out} holds rounds {done}; --resume-from must be its last round")
    if k >= args.rounds:
        raise SystemExit(f"--rounds {args.rounds} leaves nothing after round {k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--teacher", type=Path,
                    default=ROOT / "results" / "teacher" / "dagger_15" / "ckpt_dagger13")
    ap.add_argument("--bank", type=Path, default=ROOT / "banks" / "train_nominal_20000.pkl")
    ap.add_argument("--workers", type=int, default=8,
                    help="rendering processes (results do not depend on it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=("stack", "gru", "spatial", "spatial_pub", "stack_pub"),
                    default="stack",
                    help="frame-stack CNN; the same encoder with a GRU; the stack with "
                         "spatial-softmax keypoints; or that with the published student's "
                         "input, GroupNorm + SiLU and hold-until-frame; or the stack with "
                         "those (dap.e2e_student.NETS)")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="weight of the auxiliary pose loss (stack or spatial; 0: off)")
    ap.add_argument("--aux-targets", choices=("relative", "world"), default="relative",
                    help="pose-loss targets: the 15 teacher quantities relative to our palm, or "
                         "the 12 world-frame partner values (dap.e2e_student.AUX_TARGETS)")
    ap.add_argument("--aux-mask", type=float, default=0.0,
                    help="fraction of training samples whose proprio the pose head does not see")
    ap.add_argument("--warm-steps", type=int, default=30_000, help="round 0, teacher-driven")
    ap.add_argument("--warm-noise-steps", type=int, default=0,
                    help="round 0 also: steps driven by the teacher plus DART noise (labels clean)")
    ap.add_argument("--noise-from", type=Path,
                    help="student checkpoint whose action-error covariance on held-out "
                         "teacher-driven steps sets the noise (dap.e2e_student.action_error_cov)")
    ap.add_argument("--noise-heldout-steps", type=int, default=3000,
                    help="teacher-driven steps the covariance is measured on (not trained on)")
    ap.add_argument("--warm-drivers", type=Path, nargs="*", default=[],
                    help="round 0 also: student checkpoints that drive, the teacher labelling")
    ap.add_argument("--warm-driver-steps", type=int, default=0, help="steps per --warm-drivers")
    ap.add_argument("--warm-epochs", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=15, help="student-driven rounds after round 0")
    ap.add_argument("--round-steps", type=int, default=30_000)
    ap.add_argument("--epochs", type=int, default=5, help="epochs over the dataset per round")
    ap.add_argument("--batch-size", type=int, default=256,
                    help="steps per batch (gru: whole episodes, at least this many steps)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cap", type=int, default=150_000, help="dataset cap in steps")
    ap.add_argument("--shift", type=int, nargs=2, default=(6, 10), metavar=("PAD_H", "PAD_W"),
                    help="random shift padding in px (0 0: none)")
    ap.add_argument("--hidden-px", type=int, default=20,
                    help="the palm counts as hidden below this many pixels (diagnostic only)")
    ap.add_argument("--val-seeds", type=int, default=100, help="validation seeds 0..N-1")
    ap.add_argument("--no-palm-label", action="store_true",
                    help="skip the palm label render (diagnostic only; faster collection; "
                         "the hidden/visible splits become nan)")
    ap.add_argument("--no-channels-last", action="store_true",
                    help="train in the default memory layout (slower; see dap.e2e_student.fit)")
    ap.add_argument("--device", default="mps" if th.backends.mps.is_available() else "cpu")
    ap.add_argument("--resume-from", type=int, metavar="K",
                    help="continue the run --name from its ckpt_round<K>.pt (its last round), "
                         "the same arguments apart from --rounds and --workers")
    args = ap.parse_args()

    out = ROOT / "results" / "student" / args.name
    resume = args.resume_from is not None
    if resume:
        _resume_check(out, args.resume_from, args)
    elif out.exists():
        raise SystemExit(f"{out} exists; pick another --name")
    else:
        out.mkdir(parents=True)
    meta = dict(args={k: str(v) for k, v in vars(args).items()}, provenance=provenance(),
                bank_sha256=_sha256(args.bank),
                started=datetime.now().isoformat(timespec="seconds"))
    meta_file = out / (f"resume_round{args.resume_from}.json" if resume else "config.json")
    meta_file.write_text(json.dumps(meta, indent=2))
    print(f"bank sha256 {meta['bank_sha256']}", flush=True)

    if args.aux_weight and args.arch == "gru":
        raise SystemExit("--aux-weight needs a feedforward --arch (stack or spatial)")
    if args.warm_noise_steps and not args.noise_from:
        raise SystemExit("--warm-noise-steps needs --noise-from")
    shift = tuple(args.shift) if any(args.shift) else None
    teacher_rows = _teacher_val(args.teacher)
    frozen = frozen_scenarios(ExperimentConfig(name="student_val", split="val").scenario, "val",
                              range(args.val_seeds), args.workers)
    if resume:
        data = rebuild_dataset(out, args.resume_from, args)
        net = load_student(out / f"ckpt_round{args.resume_from}.pt").net
        start = args.resume_from + 1
    else:
        data, net, start = Dataset(args.cap), None, 0
    for k in range(start, args.rounds + 1):
        t0 = time.perf_counter()
        episodes = collect(args.warm_steps if k == 0 else args.round_steps, args.bank,
                           args.teacher, net, args.workers, seed=args.seed * 100 + k,
                           palm_label=not args.no_palm_label)
        warm = {}
        if k == 0:  # the other round-0 drivers (seeds 89-99 stay clear of the rounds')
            warm["teacher"] = len(episodes)
            if args.warm_noise_steps:
                held = collect(args.noise_heldout_steps, args.bank, args.teacher, None,
                               args.workers, seed=args.seed * 100 + 89, palm_label=False)
                cov = action_error_cov(load_student(args.noise_from).net, held)
                np.save(out / "noise_cov.npy", cov)
                print(f"noise covariance from {args.noise_from}: per-joint std "
                      f"{np.sqrt(np.diag(cov)).round(3).tolist()}", flush=True)
                del held
                more = collect(args.warm_noise_steps, args.bank, args.teacher, None, args.workers,
                               seed=args.seed * 100 + 90, palm_label=not args.no_palm_label,
                               noise_cov=cov)
                warm["noise"] = len(more)
                episodes += more
            for i, path in enumerate(args.warm_drivers):
                more = collect(args.warm_driver_steps, args.bank, args.teacher,
                               load_student(path).net, args.workers, seed=args.seed * 100 + 91 + i,
                               palm_label=not args.no_palm_label)
                warm[path.parent.name + "/" + path.stem] = len(more)
                episodes += more
        t_collect = time.perf_counter() - t0
        stats = dict(round=k, episodes=len(episodes),
                     rollout_success=float(np.mean([e["success"] for e in episodes])),
                     rollout_collision=float(np.mean([e["outcome"] == "collision"
                                                      for e in episodes])))
        if len(warm) > 1:  # rollout success per round-0 driver, in collection order
            i = 0
            for name, n in warm.items():
                stats[f"warm_{name}"] = dict(episodes=n, success=float(np.mean(
                    [e["success"] for e in episodes[i:i + n]])))
                i += n
        if k > 0:  # the student drove: its error to the teacher on its own states
            err = np.concatenate([((e["drove"] - e["act"]) ** 2).mean(1) for e in episodes])
            px = np.concatenate([e["palm_px"] for e in episodes])
            stats.update(phase_stats("gap", err, px, args.hidden_px))
        stats["dropped_rounds"] = data.add(k, episodes)
        del episodes
        if net is None:
            net = new_student(data, args.arch, aux=args.aux_weight > 0,
                              aux_targets=args.aux_targets, aux_mask=args.aux_mask)
            stats["params"] = sum(p.numel() for p in net.parameters())
        elif args.aux_weight:  # pose error on the student's own new states
            stats["gap_pose_mse"] = pose_error(net, data, device=args.device)
        t1 = time.perf_counter()
        err, px, pose = fit(net, data, args.warm_epochs if k == 0 else args.epochs,
                            args.batch_size, args.lr, shift, args.device, seed=args.seed + k,
                            aux_weight=args.aux_weight, channels_last=not args.no_channels_last)
        t_fit = time.perf_counter() - t1
        stats.update(phase_stats("fit", err, px, args.hidden_px))
        if args.aux_weight:
            stats["fit_pose_mse"] = pose
        stats.update(n=len(data), dataset_gb=data.nbytes() / 1e9)
        ckpt = out / f"ckpt_round{k}.pt"
        save_student(net, ckpt)
        t2 = time.perf_counter()
        stats.update(validate(out, ckpt, k, range(args.val_seeds), args.workers,
                              teacher_rows, frozen))
        stats.update(t_collect=t_collect, t_fit=t_fit, t_val=time.perf_counter() - t2)
        with open(out / "rounds.jsonl", "a") as f:
            f.write(json.dumps(stats) + "\n")
        print(f"round {k}: " + ", ".join(
            f"{key} {v:.4g}" if isinstance(v, float) else f"{key} {v}"
            for key, v in stats.items()), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
