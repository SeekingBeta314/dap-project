"""Running rendering jobs fast and safely on macOS, for the e2e student
(dap.e2e_student, scripts/train_e2e_student.py, scripts/check_e2e_student.py).

Three constraints shape this (measured on the M3 Pro, 2026-11-30, **E**):
  - Every new scene's VTK renderer leaks GPU resources that are freed only
    when its process exits.
  - Too many leaked scenes alive at once, across all processes, deadlock
    the GPU driver inside the next render (a stack sample showed
    NSOpenGLContext update -> IOGPUGLDrawableCreate -> IOServiceOpen).
    8 processes x 20 scenes and 4 x 40 ran; 8 x 40 hung. So at most
    RENDER_SLOTS processes render at once on the machine (over all runs
    using this module), each in a fresh process with at most
    SCENE_BUDGET // RENDER_SLOTS scenes.
  - Forking a process that has loaded Apple's frameworks is unsafe, so
    processes are spawned. Spawning costs a few seconds of imports. Warm
    spare processes absorb that: each imports while others work, then
    waits for its job.

A job is a picklable module-level function and its argument. Results come
back through a pipe. A job that stops reporting progress for `stall_s` is
killed and run again in a new process. Jobs are deterministic in their
arguments, so a rerun returns the same result.

Also here:
  - lazy_bank: a scenario bank that unpickles only the scenarios a process
    uses, instead of all 20,000 (about 1.8 s per process saved).
  - frozen_scenarios: validation and check scenarios solved once and cached
    on disk. Replaying them gives the same trial as sampling afresh (checked
    field by field), without the IK solves (about 1.2 s per trial saved).
"""

import hashlib
import multiprocessing as mp
import os
import pickle
import sys
import time
import traceback
from collections.abc import Sequence
from multiprocessing.connection import wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache"

# Leaked scenes alive at once, over all processes, that ran without the
# driver deadlock (see above; E).
SCENE_BUDGET = 160
# Rendering processes alive at once on this machine, over all runs: a job
# takes one of these slots (a lock file, freed when its process exits), so
# runs started side by side share the budget. 8 was the fastest worker
# count (E: 8 beat 4 and 10).
RENDER_SLOTS = 8
SLOTS = Path.home() / ".cache" / "dap_render_slots"


# -- the process pool ----------------------------------------------------------

def _child(conn, beat, preload):
    """A worker process: import, report ready, run one job, send its result."""
    for name in preload:
        __import__(name)
    conn.send("ready")
    msg = conn.recv()
    if msg is None:  # not needed after all
        return
    fn, arg = msg
    try:
        _take_slot(beat)
        result = ("ok", fn(arg, beat))
    except BaseException:  # noqa: BLE001  (reported to the parent, which raises)
        result = ("error", traceback.format_exc())
    conn.send(result)
    conn.close()


def _take_slot(beat):
    """Hold one of the machine's RENDER_SLOTS until this process exits."""
    import fcntl

    SLOTS.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(RENDER_SLOTS):
            f = open(SLOTS / f"slot{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            _child.slot = f  # kept open: the lock lives as long as the process
            return
        beat.value = time.time()  # waiting, not stalled
        time.sleep(0.2)


class _Proc:
    def __init__(self, ctx, preload):
        self.conn, child_conn = ctx.Pipe()
        self.beat = ctx.Value("d", time.time(), lock=False)
        self.proc = ctx.Process(target=_child, args=(child_conn, self.beat, preload), daemon=True)
        self.proc.start()
        child_conn.close()
        self.ready, self.job = False, None

    def kill(self):
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join()
        self.conn.close()


def run_jobs(fn, args, workers, preload=(), spares=4, stall_s=300.0, retries=2, follow=None):
    """Run `fn(arg, beat)` for every arg, each in a fresh spawned process, at
    most `workers` at once. `beat` is a shared float the job should set to
    time.time() now and then (dap.e2e_student does, every episode). A job
    whose beat is older than `stall_s` is killed and rerun, up to `retries`
    times. `follow(i, result)` may return a further arg, which is run next
    (it gets the next index). Yields (index, result) as jobs finish."""
    ctx = mp.get_context("spawn")
    args = list(args)
    todo = list(range(len(args)))[::-1]  # stack: pop() gives job order
    tries = {}
    procs = []
    try:
        while todo or any(p.job is not None for p in procs):
            busy = sum(p.job is not None for p in procs)
            idle = [p for p in procs if p.job is None]
            # Keep `spares` processes importing or ready beyond the busy ones.
            while len(idle) < min(spares + workers - busy, len(todo) + spares):
                p = _Proc(ctx, preload)
                procs.append(p)
                idle.append(p)
            for p in idle:
                if todo and p.ready and busy < workers:
                    i = todo.pop()
                    p.job = i
                    p.beat.value = time.time()
                    p.conn.send((fn, args[i]))
                    busy += 1
            ready = wait([p.conn for p in procs] + [p.proc.sentinel for p in procs], timeout=5.0)
            for p in list(procs):
                if p.conn in ready:
                    try:
                        msg = p.conn.recv()
                    except EOFError:
                        msg = ("error", "worker process exited without a result")
                    if msg == "ready":
                        p.ready = True
                        continue
                    status, value = msg
                    i, p.job = p.job, None
                    procs.remove(p)
                    p.kill()
                    if status != "ok":
                        raise RuntimeError(f"job {i} failed:\n{value}")
                    nxt = follow(i, value) if follow else None
                    if nxt is not None:
                        args.append(nxt)
                        todo.append(len(args) - 1)
                    yield i, value
                elif p.proc.sentinel in ready and not p.conn.poll():
                    procs.remove(p)
                    p.kill()
                    if p.job is not None:
                        raise RuntimeError(f"job {p.job}: worker died (exit {p.proc.exitcode})")
            now = time.time()
            for p in list(procs):
                if p.job is not None and now - p.beat.value > stall_s:
                    i = p.job
                    procs.remove(p)
                    p.kill()
                    tries[i] = tries.get(i, 0) + 1
                    if tries[i] > retries:
                        raise RuntimeError(f"job {i} stalled {tries[i]} times")
                    print(f"run_jobs: job {i} made no progress for {stall_s:.0f}s; "
                          f"rerunning it (attempt {tries[i] + 1})", file=sys.stderr, flush=True)
                    todo.append(i)
    finally:
        for p in procs:
            if p.ready and p.job is None:
                try:
                    p.conn.send(None)
                except (BrokenPipeError, OSError):
                    pass
            p.kill()


def run_ordered(fn, args, workers, **kw):
    """run_jobs, results in argument order."""
    out = [None] * len(args)
    for i, r in run_jobs(fn, args, workers, **kw):
        out[i] = r
    return out


def scenes_per_job(scenes_per_task=1):
    """Tasks one process may run within the scene budget (whatever the
    number of workers: at most RENDER_SLOTS processes render at once)."""
    return max(1, SCENE_BUDGET // (RENDER_SLOTS * scenes_per_task))


# -- a bank that unpickles only what it uses -------------------------------------

def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class _LazySpecs(Sequence):
    def __init__(self, blobs):
        self.blobs = blobs

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        return pickle.loads(self.blobs[i])


def lazy_bank_path(bank_path):
    """The per-scenario copy of a bank (made once, keyed by the bank's hash)."""
    bank_path = Path(bank_path)
    out = CACHE / f"{bank_path.stem}.{_sha256(bank_path)[:16]}.lazy.pkl"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(bank_path, "rb") as f:
            bank = pickle.load(f)
        bank["specs"] = [pickle.dumps(s, protocol=pickle.HIGHEST_PROTOCOL) for s in bank["specs"]]
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(bank, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(out)
    return out


def lazy_bank(lazy_path):
    """A dap.bank.ScenarioBank whose specs are unpickled on access."""
    from dap.bank import ScenarioBank

    with open(lazy_path, "rb") as f:
        bank = pickle.load(f)
    bank["specs"] = _LazySpecs(bank["specs"])
    return ScenarioBank(bank)  # checks the version and preset as usual


# -- frozen validation scenarios -----------------------------------------------------

# Sources that decide what a scenario seed produces. A change to any of them
# makes the cache stale (a new key, so it is rebuilt).
# (The dap modules that importing dap.scenario, dap.bank and
# dap.eval_scenarios loads, and the models; plus the Drake version.)
_SCENARIO_SOURCES = ("dap/scenario.py", "dap/partner.py", "dap/feasibility.py", "dap/ik.py",
                     "dap/scene.py", "dap/bank.py", "dap/experiment.py", "dap/scoring.py",
                     "dap/eval_scenarios.py", "models/dap_hand.sdf", "models/package.xml")


def _freeze_one(job, beat=None):
    """Solve one scenario seed (as a trial would) and return its spec."""
    preset, split, seed = job
    from dap.bank import scenario_spec
    from dap.experiment import SPLITS
    from dap.scenario import SCENARIO_PRESETS, ScenarioError, sample_scenario

    try:
        return scenario_spec(sample_scenario(SPLITS[split](seed)["scenario"],
                                             SCENARIO_PRESETS[preset]))
    except ScenarioError:
        return None


def _freeze_many(jobs, beat):
    out = []
    for j in jobs:
        out.append(_freeze_one(j))
        beat.value = time.time()
    return out


def frozen_scenarios(preset, split, seeds, workers=8):
    """{seed: dap.eval_scenarios.FrozenScenario} for `seeds`, solved once and
    cached under results/cache/ (keyed by the scenario code's hash)."""
    from dap.eval_scenarios import FrozenScenario

    import importlib.metadata

    h = hashlib.sha256(importlib.metadata.version("drake").encode())
    for f in _SCENARIO_SOURCES:
        h.update(f.encode() + b"\0" + (ROOT / f).read_bytes())
    path = CACHE / f"scenarios_{preset}_{split}_{h.hexdigest()[:16]}.pkl"
    specs = {}
    if path.exists():
        with open(path, "rb") as f:
            specs = pickle.load(f)
    missing = [s for s in seeds if s not in specs]
    if missing:
        chunks = [[(preset, split, s) for s in missing[i::workers * 4]] for i in range(workers * 4)]
        chunks = [c for c in chunks if c]
        for c, res in zip(chunks, run_ordered(_freeze_many, chunks, workers)):
            for (_, _, s), spec in zip(c, res):
                specs[s] = spec
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(specs, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
    return {s: FrozenScenario(preset, split, s, "", specs[s]) for s in seeds}
