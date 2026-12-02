# Brief: continuing the end-to-end depth student

> **Status (2026-12-01):** historical. The user chose a combined run
> (`dagger_c1`) instead of the E1–E4 sequence below. That run, the
> ablation chain and the one-look evaluation on seeds 2000–2399 are
> complete. See `docs/depth_students.md`, and section 7i of
> `docs/e2e_student_design.md`.

You are picking up the end-to-end (e2e) depth student in
`/Users/wenfe1/Programs/dap-project` (branch `e2e-next-steps`, which
includes the faster pipeline from branch `speedup`). `AGENTS.md` loads
automatically: follow it.

The user is strict about correctness, honest reporting and exact
citations, and prefers short, plain explanations. Written 2026-11-30,
updated 2026-12-01 for the faster pipeline.

## The task in one paragraph

Our iiwa must meet a moving partner's palm, palm to palm:
- normals opposite and fingers opposite, within 15°;
- seen only through a head-mounted depth camera;
- scored only from the simulator's ground truth.

There are two depth students, both distilled by DAgger from a privileged
teacher:
- **The published student (Oliver):** `dap/student.py` and
  `dap/student_spatial.py`. It estimates the partner palm's state and runs
  a frozen copy of the teacher. It has already been evaluated once on
  evaluation seeds 1000–1171.
- **Ours, this brief's subject:** `dap/e2e_student.py`. It maps depth
  frames and arm state straight to joint velocities.

Ours scored 37% on validation seeds 100–299. Its failures are mostly
imprecise finger roll at contact (15–45°), plus approaches that never make
a clean contact. Section 7 of the design doc proposes four experiments to
improve it. **None is approved yet.**

## Read first, in this order

1. **`docs/e2e_student_design.md`.** Sections 1–4 (design), 5b–5e (runs and
   check), **5f (failure breakdown)** and **7 (the proposal)**. Work from
   section 7.
2. **`docs/phase2_agent_brief.md`, "Rules that are not negotiable" and
   "Practicalities".** These still apply in full.
3. **`docs/perception_results/training/student/README.md`.** How the
   published student was built, and why its spatial version beat its
   whole-image version.
4. **Code:**
   - `dap/e2e_student.py`: networks, collection, the capped dataset, `fit`;
   - `dap/e2e_runner.py`: worker processes, render slots, the lazy bank
     and the frozen validation scenarios;
   - `scripts/train_e2e_student.py`: the DAgger loop and command-line
     options;
   - `scripts/check_e2e_student.py`: the check on seeds 100–299;
   - `tests/test_e2e_student.py`.

## Where things are

**Baseline to beat: `dagger_a1` round 15.**
- Checkpoint: `results/student/dagger_a1/ckpt_round15.pt`.
- Config: `config.json` beside it.
- Per-round stats: `rounds.jsonl`.
- Log: `results/student/dagger_a1.log`.

**Its check on seeds 100–299:**
`results/student_check/dagger_a1_ckpt_round15/`, with `trials.jsonl`,
`summary.csv` and `paired.csv`.
- It contains four planners: `student`, `teacher`, `servo_gt_cam` and
  `servo_depth`.
- Those rows are deterministic per seed, so a new student can be paired
  against them.

**Figure and its script:** `results/figures/hand_and_finger_failures.png`
and `results/figures/hand_figure.py`. The script uses training scenarios
only.

**The teacher and the bank:**
- teacher: `results/teacher/dagger_15/ckpt_dagger13`;
- bank: `banks/train_nominal_20000.pkl` (sha256 starts 62136bc9).

`results/` and `banks/` are gitignored, so they exist only on this
machine.

## What to do

1. **Ask the user** the four questions in design doc section 7d. In
   particular, ask for approval of the runs and their order before
   starting any of them.
2. **E1 needs no code.** When it is approved, run:

   ```bash
   .venv/bin/python scripts/train_e2e_student.py --name dagger_e1 --aux-weight 1.0 --shift 0 0 > results/student/dagger_e1.log 2>&1
   ```

   - Run it in the background. `dagger_a1` took 2.5 h on the old code; on
     the faster pipeline a full run should take about 1.7 h (projected
     from its parts, not yet timed end to end).
   - Every other default already matches `dagger_a1`. Confirm by diffing
     the new `config.json` against `dagger_a1`'s.
   - The selected round is the best on seeds 0–99 by success, then mean
     loss. Read it from `val_success` and `val_loss` in `rounds.jsonl`.
   - Then check it on seeds 100–299, which asks for approval as a run:

     ```bash
     .venv/bin/python scripts/check_e2e_student.py results/student/dagger_e1/ckpt_roundK.pt
     ```

     The first check computes and caches the three baseline planners'
     rows (about 3.3 min in all). Later checks reuse them and take about
     1 min.

   - Pair it against a1's `student` rows on the same seeds: exact McNemar
     on success, paired bootstrap on loss. Use `dap.stats`, in a scratch
     script.
   - Also report the section 5f breakdown for the new run.
3. **E2a, E2b and E3 need code.** Before writing any of it, propose the
   exact design to the user: layers, sizes, and each new parameter with a
   **V**/**E**/**Ours** label. Where the code goes:
   - **E2a, E2b:** new classes beside `StudentNet` in `dap/e2e_student.py`,
     registered in `NETS` and selected with `--arch`. Keep the existing
     classes and their checkpoints loadable.
   - **E3:**
     - a pose head that reads only the image features plus arm state
       masked on 35% of samples;
     - world-frame partner targets taken from
       `info["privileged"][..., 31:43]` (layout in `dap/envs/dap_env.py`);
     - behind a new option, so `--aux-weight` keeps its current meaning.
   - **E4:** mixed drivers for round 0, in `collect` / `_episode` in
     `dap/e2e_student.py`.
     - The noise is added to the *executed* action only; the stored label
       stays the teacher's clean action.
     - Do not touch the env.
   - **Tests:** add tests for each in `tests/test_e2e_student.py` (shapes,
     masking rate, that labels stay clean under noise). Run `make test` in
     the background; all 154 tests passed at commit b94fe57.
4. **Record results as new subsections of design doc section 7**: what was
   run, the seed split behind every number, and what it means. Never
   present a check as a result.

## Constraints specific to this work

- **Do not modify the published study's hashed files.** Its manifests
  record SHA-256 hashes of these, and they currently match:
  - `CORE_FILES` in `scripts/run_perception_study.py`, which includes
    `dap/experiment.py`, `dap/policy_eval.py`, `dap/envs/dap_env.py`,
    `dap/scoring.py`, `dap/camera.py` and `models/dap_hand.sdf`;
  - `dap/student.py`, `dap/student_spatial.py` and `dap/teacher.py`,
    recorded in `docs/perception_results/nominal/config.json` and
    `wide/config.json`.

  All matched on 2026-11-30. Import from these files; don't edit them.
  New configs belong in your own scripts. That is why
  `scripts/check_e2e_student.py` defines its own `ExperimentConfig`.
- **Seeds:**
  - Training uses the bank.
  - Choosing a round uses validation seeds 0–99.
  - The check uses validation seeds 100–299.
  - **Never run this student on evaluation seeds (1000 and up) without the
    user's explicit go-ahead.** Each method gets that run once.
- **Do not change the scenario sampler.** Question 3 of section 7d (a
  conventional meeting roll) would be a new scenario *mode*. Build it only
  if the user approves it.
- **Citations.** Section 7's references were checked on 2026-11-30, and
  the list says which were read in the text and which only at abstract
  level. Cite nothing new from memory.

## Practicalities

- **Python:** `.venv/bin/python`. Training uses the `mps` device by
  default.
- **Speed and reproducibility** (design doc, "A faster pipeline, the same
  results", in section 3):
  - Collection, validation and the check give the same results as the old
    code. Training differs only by float rounding: channels-last is the
    default, and `--no-channels-last` gives the old maths exactly.
  - Network weights start from torch's unseeded global RNG
    (`new_student`), so two runs with the same arguments still differ.
    Treat run-to-run variation as real noise when comparing a new run
    with `dagger_a1`.
  - Keep the palm label on (the default) when the hidden/visible splits
    in `rounds.jsonl` matter. `--no-palm-label` makes collection 15–25%
    faster but turns those splits into nan.
  - Keep `--workers` at its default of 8; results do not depend on it.
- **Rendering is limited machine-wide.** Each scene leaks GPU resources
  until its process exits, and too many alive at once hang the GPU
  driver. Workers started through `dap/e2e_runner.py` therefore share 8
  render slots (lock files in `~/.cache/dap_render_slots`). Two training
  runs can safely run side by side, though only about 1.14× faster in
  total than one after the other. Rendering scripts that do not use
  `dap/e2e_runner.py` (e.g. the published study's) do not take slots:
  don't run them alongside these.
- **Dataset size:** `dagger_a1` reached 9.1 GB at 124k steps. Keep the cap
  at 150k unless memory allows more.
- **Tail logs rather than polling;** the runs print one line per round.
- **Scratch analysis** belongs in your scratchpad, not the repo.
- **Git:** commit or push only when the user asks. "Merge into main"
  means commit, merge and push `main` without asking at each step.
  Commit messages end with the attribution line your environment
  specifies.
- **Open item for the user:** Oliver's README tells readers to clone
  branch `finish/dap-study`. The work is on `main`. Not ours to change
  without asking.
