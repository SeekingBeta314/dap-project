# End-to-end DAgger student (Phase 2, item 7): design and results

Status: approved and built 2026-11-23 (`dap/e2e_student.py`,
`scripts/train_e2e_student.py`, `tests/test_e2e_student.py`); three runs
made and the selected round checked on validation seeds 100–299 (sections
5b–5e). Its failures are broken down in section 5f. Section 7 proposes the
next runs (2026-11-30). The user chose one combined run instead
(2026-12-01, sections 7e–7g); its selected round scored 72% on seeds
100–299 against 37% for `dagger_a1` and 67% for the published student on
the same seeds (section 7h). First probes of which changes mattered are in
section 7i. Section 7i also holds the final comparison: five end-to-end
configurations and the published student, each evaluated once on fresh
evaluation seeds 2000–2399 (2026-12-01). The summary for both students is
`docs/depth_students.md`. Labels as in `docs/setup.md`:
- **V:** verified in the paper or code.
- **E:** measured here.
- **Ours:** our choice.

Measurements marked **E** use training-bank scenarios only. Citations marked
**V** were checked against the arXiv text or the authors' code on 2026-11-23.

**Relation to the published student.** This is a second, independent depth
student, built in parallel with the one in `dap/student.py`
([training](perception_results/training/student/README.md),
[held-out results](perception_results/README.md)). They differ in method:
- **This student** maps depth frames and proprioception straight to the
  seven joint velocities, by DAgger toward our own frozen teacher
  (`results/teacher/dagger_15/ckpt_dagger13`, not the published
  `models/policies/teacher`). An auxiliary pose loss was tried (5d).
- **The published student** estimates the partner palm's delayed pose and
  velocity from depth, then feeds the estimate through a frozen copy of the
  published teacher's actor. Its selected version locates the palm with an
  image heatmap and calibrated camera projection.

Their seeds do not overlap. This student was chosen on validation seeds
0–99 and checked on 100–299. The published one was chosen on 300–363,
confirmed on 400–463, and evaluated once on evaluation seeds 1000–1171. No
number here is comparable to those evaluation results, and this student
has not been run on evaluation seeds.

**Update (2026-12-01).** With the user's go-ahead, five end-to-end
configurations and the published student were each evaluated once, on
fresh evaluation seeds 2000–2399. The plan was written down beforehand,
and every method ran on the same frozen scenarios (section 7i). A summary
of both methods, the ablation chain and every table, with the same
statistics for all six, is in `docs/depth_students.md`.

## 0. What the design has to respect

- **The student sees only `pixels`:** `proprio` (31) and `depth` (3, 120,
  212), the last three delivered head-camera frames.
  - Frames are float metres, with D435-style noise, one frame of latency,
    and 0 meaning no return.
  - Privileged data is for labels and diagnostics only.
- **`servo_depth` sees the same frames** (`SERVO_DEPTH_CAMERA` =
  `HeadCameraConfig().scaled(0.25)`, 212×120). H1 compares a learned and a
  classical controller on the same frames. A student at another resolution
  would weaken that comparison, so 212×120 is fixed unless the student fails
  at it (section 5).
- **Seeds:**
  - Training uses the bank (`banks/train_nominal_20000.pkl`).
  - Every choice is made on validation seeds 0–99.
  - A check against the baselines uses validation seeds 100–299.
  - Evaluation seeds are not touched (item 9).
- **The teacher is frozen:** `results/teacher/dagger_15/ckpt_dagger13`.
  - On validation seeds 100–299 it scores 93.0% [88.6, 95.8], against
    `servo_gt_cam`'s 83.5% (`docs/teacher_design.md` section 2b).
  - It acts on `info["privileged"]`, which is latency-matched: the partner
    state at the capture time of the student's newest frame. So the
    remaining imitation gap is what the student cannot recover from its
    frames:
    - the partner's pose from about 60 px of noisy depth;
    - its velocity from three frames spanning 67 ms;
    - anything hidden behind our own forearm near contact.

## 1. Algorithm: DAgger with an aggregated, capped dataset

The algorithm that trained the teacher, on pixels:

1. **Round 0, BC warm start.** The teacher drives the pixel env on bank
   scenarios; every step is stored with its label.
   - Learning by Cheating first trains offline on the teacher's
     trajectories, then runs DAgger. It reports that DAgger alone reaches the
     same accuracy and the offline stage only speeds training up (Chen et
     al. 2019, §2–3, **V**).
2. **Rounds 1…R.** The student drives, deterministically. The frozen
   teacher labels every visited state from `info["privileged"]`. The steps
   join the dataset, and the student is refitted on the whole dataset,
   continuing from its weights.
   - With the teacher, this loop went from 37/100 to 93–97/100 on
     validation in 11–15 rounds (`docs/teacher_design.md` 2b, **E**).
   - The student drives from round 1 on, with no β-mixing, as in that run.
     Learning by Cheating and Robot Parkour instead let the teacher drive
     some episodes, decaying over rounds (both in their code, **V**). That
     is the fallback if early rounds collapse.
3. **Loss:** MSE between the student's action and the teacher's
   (deterministic, clipped to [−1, 1]).

**Dataset size is the binding constraint.**
- Each policy step brings about 1.5 new frames: the camera runs at 30 Hz
  and the policy at 20 Hz. A new frame arrived on every step measured
  (**E**).
- Storing each episode's frames once, as float16 (≈2 mm resolution at
  2 m), costs about 76 kB per step.
- The teacher's DAgger used 645k steps. At 76 kB per step that would be
  49 GB, more than this machine's 36 GB of RAM.
- **Proposal:** aggregate up to a cap of 150k steps (≈11 GB). Past the cap,
  drop the oldest student round and keep round 0 (Ours).
- **Precedents, in code** (**V**):
  - Robot Parkour keeps the newest 2,000 trajectories on disk
    (`keep_latest_n_trajs`).
  - Learning by Cheating caps its buffer at 200k samples and evicts the
    lowest-loss ones (`buffer_limit`).
  - Agarwal et al. 2022, RMA and Extreme Parkour train on the current
    rollout only, with no dataset (paper, Algorithm 1, and code).

**Labels from the MLP teacher, not the servo expert.** The teacher is
item 6's frozen deliverable, labels a batch in one call, and matches the
expert within noise (2 vs 4 discordant seeds, McNemar p = 0.69, **E**).
Labelling with `ServoExpert` directly is possible, and is the fallback if
the teacher's slightly looser contacts (+0.75° rotation error) show up in
the student.

## 2. Network

- **Input:**
  - `depth / z_far`. Zeros (no return) stay 0, so a CNN can tell holes from
    near surfaces.
  - `proprio`, normalized by its mean and std on round-0 data, frozen
    afterwards so labels from every round are normalized alike (as for the
    teacher).
- **Default:** a frame-stack CNN with no memory.
  - Convs 3→32 (5×5, stride 2), 32→64, 64→64, 64→64 (3×3, stride 2), ReLU,
    flattened.
  - Concatenated with the proprio, then an MLP 256-256 to 7 tanh outputs.
  - About 2.0M parameters (**E**).
  - Inference takes 1.5 ms on one CPU thread (**E**), so the rollout
    workers can run it.
- **Memory is the first fallback, and likely needed.** Every depth student
  we checked has a GRU:
  - Agarwal et al. 2022: ConvNet + GRU, one depth frame per step.
  - Robot Parkour: CNN → GRU (256) → MLP. Its version without a GRU fails
    at climbing and leaping (Table 2).
  - Extreme Parkour: ConvNet + GRU (512) (all **V**).
  - Our own forearm occludes the partner palm near contact
    (`docs/setup.md` section 6). Measured in 20 teacher-driven training
    episodes (506 steps, **E**), the occlusion is partial, not total: the
    palm covers 12–81 px of the newest frame (median 45, 10th percentile
    18) and never drops to 0. The case for memory is therefore weaker than
    the proposal assumed; it rests on the palm's velocity and on partial
    views, and the error-by-phase diagnostic decides it.
  - **Why the stack goes first:** a feedforward student keeps aggregation
    and minibatching simple. A recurrent one needs stored sequences and
    truncated BPTT (Agarwal et al. backpropagate through 24-step
    rollouts, **V**). If the stack fails mainly on occluded frames
    (section 4), the GRU is the next run.
- **Copying the previous action:** `proprio` contains `prev_action` and
  `qdot` (= previous action × v_max).
  - Wen et al. 2020 show offline cloning from observation histories learns
    to copy the expert's previous action, and that DAgger does markedly
    better (§6.3, Table 2, **V**). This is related to Codevilla et al.
    2019's inertia problem (§3.2, **V**).
  - Our teacher's DAgger with the same inputs reached the expert (**E**),
    so we keep them, and watch for students that stop short.

## 3. Training details (all Ours unless marked)

| Item | Value | Note |
|---|---|---|
| Round 0 | 30k teacher-driven steps (about 1,250 episodes) | |
| Rounds | 30k student-driven steps each, up to 15 rounds | the teacher needed 11 to converge |
| Refit | 5 epochs over the dataset per round, batch 256, Adam lr 3e-4, on MPS | a training step takes 102 ms on MPS vs 1.3 s on CPU (**E**) |
| Augmentation | random shift of up to ±6 px vertically and ±10 px horizontally (the DrQ-v2 fraction at our size), the same shift across the stack, replicated borders | DrQ-v2 pads 4 px at 84×84 with replicated borders (§3.1, **V**); its code only takes square images (**V**), so ours is a small rewrite |
| Depth noise | the env's D435 `med` model, as in every trial | Robot Parkour adds noise and artifacts in simulation (§3.3, **V**) |
| Selection | each round scored on validation seeds 0–99 by `run_policy_trial`; pick by success, then mean loss | as for the teacher |
| Check | the selected student, `servo_depth`, `servo_gt_cam` and the teacher on validation seeds 100–299, paired (like `scripts/check_teacher.py`) | labelled as a check, not H1 |

**Throughput** (**E**, M3 Pro):
- The pixel env takes 8.6 ms per step and 128 ms per reset: 72 steps/s on
  one process with teacher-driven episodes of about 24 steps.
- **It does not scale with processes.** Total throughput was 133, 252, 118,
  141 and 170 steps/s at 2, 4, 5, 6 and 8 workers, even with one thread per
  process.
  - Drake renders through VTK, which uses the GPU on macOS. GPU contention
    between processes is the likely cause, but it is unverified.
  - The plumbing check (below) measured about 150 steps/s with 4
    workers, label rendering and student or teacher inference included.

**Plumbing check** (`results/student/plumbing`, **E**): round 0 on 2k
teacher-driven steps, then 2 student rounds of 2k steps, 8 validation
seeds. Every part ran: collection with labels, the dataset (72 kB per
step), refits on MPS, checkpoints, validation and the paired count against
the teacher. The numbers are not a result (2 epochs on 2k steps).
- Collection: 145–158 steps/s in total.
- Refit: about 0.14 s per batch of 256 on MPS, data gathering included.

**A renderer leak, and the fix** (**E**, 2026-11-23). The first full run
hung with every worker blocked in the GPU driver (`IOGPUGLDrawableCreate`,
inside Drake's VTK render).
- Every pixel-env reset builds a new scene with its own VTK renderer, and
  the old ones are not freed: about 36 MB per reset, 10 MB after
  `gc.collect()`. The privileged env, with no camera, leaks under 1 MB.
- With several processes alive at once, rendering blocked for good after
  about 400–600 outstanding scenes in total. One process alone ran 300. A
  cross-process lock around `reset()` did not help.
- A process's leak is freed when it exits. Collection therefore runs in
  short-lived jobs (`dap.e2e_student.collect`: at most 800 steps or 40
  episodes per process, `gc.collect()` after every reset). Eight
  generations of 4 × 40 resets ran clean, and a 640-episode round 0
  (`results/student/plumbing2`) did too.
- Spawning a process per job costs throughput: about 120 steps/s instead
  of 150.

**Budget from those measurements:**

| Part | Time |
|---|---|
| Round 0 | 30k steps: 4 min to collect, 20 epochs in about 6 min |
| Collection | 30k steps, about 4.2 min per round |
| Refit | 5 epochs: about 3 min at 60k steps, 7 min at the 150k cap |
| Validation | 100 pixel trials, about 1 min |
| **15 rounds** | **about 3.1 h** |

For scale, Agarwal et al. used 6M student samples, about 6 h (Appendix C,
**V**). Ours would be 480k steps. Our episodes are short
and the teacher converged on 645k, so it may be enough. It is checked
round by round.

**A faster pipeline, the same results** (**E**, 2026-11-30, M3 Pro;
`dap/e2e_runner.py`, `tests/test_e2e_speed.py`). Nothing a run computes
changed; only how the work is scheduled.
- **The leak, pinned down.** The hang depends on leaked scenes alive at
  once over all processes: 8 processes × 20 scenes ran, 8 × 40 hung. Each
  rendering process now holds one of 8 machine-wide slots (lock files
  under `~/.cache/dap_render_slots`, freed when it exits) and builds at
  most 160 / 8 = 20 scenes. Runs started side by side share the slots, so
  two runs can no longer hang the driver together (only processes started
  through `dap.e2e_runner` take slots).
- **Collection** keeps the same jobs (800 steps or 40 episodes, seeded
  `seed * 1000 + i`) but runs each in parts of at most 20 episodes, each
  in a fresh process. The env's RNG is drawn only at reset, so a part
  resumes the job exactly by restoring the RNG state from before the next
  reset. Old and new collection gave the same 254 episodes, every field
  bit-identical, on 8k student-driven steps. Episodes now come back in job
  order, the same for any number of workers. The old code returned them in
  completion order, so a run could not be repeated exactly.
- Spare processes do their imports while others work, and a bank copy
  pickled per scenario loads only the scenarios used. 8 workers was the
  fastest setting (225 steps/s, against 202 at 10). A job that stops
  reporting progress for 5 min is killed and rerun.
- `--no-palm-label` skips the palm label render, which is diagnostic only
  and costs as much as the depth render (about a quarter of a worker's
  time). The hidden/visible splits are then nan. It is off by default.
- **Validation and the check** replay frozen scenarios
  (`dap.e2e_runner.frozen_scenarios`, cached under `results/cache/` and
  keyed by the scenario code's hash). A trial takes 0.5 s instead of 2 s.
  The rows matched `dagger_a1`'s stored round-15 validation (100 rows) and
  its stored check (800 rows) in every field but wall-clock timings. The
  check reuses the teacher, `servo_depth` and `servo_gt_cam` rows while
  nothing they depend on has changed (`--fresh-baselines` reruns them).
  Its bootstrap intervals now come from rows in a fixed order; before,
  they depended on completion order.
- **The refit** gathers batches in a background thread (the same batches
  in the same order; weights bit-identical to before, on CPU and MPS).
  By default it also trains channels-last (`--no-channels-last` turns this
  off): the outputs are the same and gradients differ by 1.5e-8 relative
  (summation order), and it is 1.19× faster in `fit`. The refit is
  GPU-bound at about 2.5k samples/s, so it gains least.

| Part | Before | Now |
|---|---|---|
| Collection | 91–120 steps/s (4 workers) | 156–191 steps/s; 191–225 without the palm label |
| Refit (`fit`, MPS) | 2135 samples/s | 2530 samples/s |
| Validation, 100 trials | about 50 s | 18 s (plus 34 s once, to freeze the seeds) |
| Check, 800 trials | 328 s | 197 s the first time; 44 s while the baselines are cached |
| Short run, end to end (2 rounds of 15k steps, 4 + 2 epochs, aux loss) | 509 s | 280 s; 247 s without the palm label |

Round 0 of the short runs collected the same data (639 episodes, 15,456
steps, the same rollout success). The refits then differ, because the old
code fed episodes in completion order. Also, the network's initial weights
come from torch's unseeded global RNG (`new_student`), so no two runs of
either version match exactly.

**What did not help** (**E**, same day). The refit is bound by MPS's
convolution kernels: forward plus backward is about 90 ms per batch of
256 on the GPU, against about 10 ms of dispatch overhead.
- `torch.compile`: 2,786 samples/s, against 2,878 eager.
- Gradients by unfold and matmul instead of the native backward: slower on
  3 of the 4 conv layers.
- Splitting each batch with the CPU: the CPU trains at 395 samples/s, so
  at most about 10% more.
- Mixed precision: 1.2× faster, but it changes gradients by 1.5–4%, so it
  is not used.
- Apple's MLX (0.32.5): 2,251 samples/s for the same training step, 2,430
  with `mx.compile`, against 2,880 for PyTorch on MPS. Its conv gradients
  were as accurate as PyTorch's (both 1.5e-4 from a float64 reference).
  That float32 error also puts channels-last's 1.5e-8 difference far below
  float32's own.
- Two short runs side by side: 493 s, against 560 s one after the other
  (1.14×). Both spent most of their time collecting, which shares the 8
  render slots.

Anything several times faster has to change what is computed: fewer or
cheaper renders, smaller images, fewer epochs, or another training
backend. Those are experiment choices, not speedups.

## 4. Diagnostics, recorded every round

- **Gap:** the student's MSE to the teacher on its own new states, before
  refitting. As for the teacher's DAgger, it should fall round by round.
- **Fit:** the MSE on the whole dataset after refitting. If it rises, the
  inputs cannot predict the labels: missing information, not too little
  data.
- **Error by phase:** label MSE on frames where the partner palm is hidden
  from the head camera vs visible.
  - Visibility comes from the renderer's label image, ground truth used only
    for this diagnostic and never as an input. `VisibilityEnv` renders it at
    every capture, which costs about 14% of collection throughput (58 vs 50
    steps/s on one process, **E**).
  - "Hidden" means fewer than 20 palm pixels in the newest frame, about a
    third of an unoccluded palm (`--hidden-px`, Ours), or no frame yet.
    About 7–15% of steps fall below it (plumbing check, **E**).
  - This tells a missing-memory failure (error concentrated on hidden
    frames) from a perception failure (error everywhere).
- **Validation:**
  - per round: success, collision, timeout, mean loss and mean ‖Δa‖;
  - for timeouts: closest distance.
- **Teacher − student, paired, on the same validation seeds.** This is Q2's
  quantity, checked here before the evaluation measures it.

## 5. Fallbacks, in order

1. **A GRU** if errors concentrate on hidden frames (section 2).
2. **Teacher-driven episodes mixed into early rounds** if round 1 collapses
   (β decaying, as in Learning by Cheating and Robot Parkour, **V**).
3. **An auxiliary loss** predicting the partner palm's pose and velocity
   from `info["privileged"]`. The labels are free. The plan's fallback
   follows GenH2R (Wang et al. 2024).
4. **A lower resolution** (`camera_scale=0.125`, 106×60).
   - Locomotion students use 58×87 or 48×64 (Agarwal et al.; Robot Parkour,
     **V**), but they read terrain, not a palm's orientation from about
     15 px.
   - It would also break the same-frames comparison with `servo_depth`, so
     the report would have to say so.

A negative result, with the teacher − student gap and its breakdown by
phase measured, is still a result (`docs/phase2_plan.md` section 7).

## 5b. First run: `dagger_s1` (validation seeds 0–99, **E**)

`results/student/dagger_s1`, the defaults above: round 0 with 31k
teacher-driven steps, then 15 student rounds of about 31k steps each, on a
dataset capped at 150k steps (round 0 plus the three newest student rounds,
about 125k steps and 9 GB once full). 2.4 h in all.

| Round | Val. success | Mean loss | Collision | Timeout | Gap (hidden / visible) | Fit (hidden / visible) |
|---|---|---|---|---|---|---|
| 0 (cloning) | 0 | 17.2 | 68% | 22% | – | 0.031 (0.081 / 0.022) |
| 1 | 2 | 16.5 | 66% | 22% | 0.353 (0.267 / 0.361) | 0.090 |
| 2 | 7 | 14.6 | 52% | 21% | 0.290 | 0.096 |
| 4 | 10 | 11.8 | 25% | 52% | 0.203 | 0.094 |
| 5 | 23 | 12.6 | 44% | 14% | 0.193 | 0.090 |
| 8 | 27 | 10.4 | 27% | 19% | 0.173 | 0.085 |
| **11 (selected)** | **28** | 10.8 | 31% | 19% | 0.171 (0.194 / 0.165) | 0.078 (0.111 / 0.070) |
| 15 | 23 | 10.5 | 24% | 33% | 0.160 (0.191 / 0.153) | 0.073 (0.107 / 0.065) |

- **Selected:** round 11 (`ckpt_round11.pt`), 28/100 [Wilson 95%: 20.1,
  37.5]. From round 5 on, every round lies within 23–28, well inside that
  interval: a plateau, not a trend. On the same seeds the teacher (round
  13 of its DAgger) solved 70 seeds the student missed; the student solved
  1 the teacher missed.
- **The failures are near misses.** In round 4, timeouts came to a median
  6.1 cm from the partner palm, already aligned (11° rotation error), and
  contacts failed mostly on alignment (median 19° against the 15°
  tolerance).
- **Not mainly occlusion.** On its own states the student's error is only
  about 1.2× higher when the palm is hidden than when it is visible (0.191
  vs 0.153 in round 15), and only about 10% of steps count as hidden. By
  section 4's test this is a perception failure (error everywhere), not a
  missing-memory one.
- **It generalizes worse than it fits.**
  - The error on new states (gap 0.16) is about 2.2× the training error
    (fit 0.073). For the teacher's DAgger it was 1.2× (0.014 vs 0.012).
  - Driving deterministically, the student succeeded in 40% of its
    round-15 training rollouts on bank scenarios but 23–25% on
    validation. The teacher scores alike on both (94% on the bank, 97% on
    validation), so the bank and the validation seeds are not themselves
    different.
  - With 16 rounds of about 1,200 draws from a 20k-scenario bank, many
    training scenarios recur, so part of this may be memorized scenarios.
    That is not tested.
- **The fit was still falling** (0.096 → 0.073 over rounds 2–15), so the
  network was not at its capacity limit.

## 5c. Second run: the GRU student (`dagger_g1`)

Chosen by the team on 2026-11-23 after `dagger_s1`. One change, so the two
runs compare on paired validation seeds: `--arch gru`, everything else as in
`dagger_s1`.
- **Network** (`RecurrentStudentNet`, 2.40M parameters, **E**): the same
  encoder (CNN on the 3-frame stack plus normalized proprio), a linear
  layer to 256 (ReLU), a GRU (256), then an MLP 256 to 7 tanh outputs. The
  GRU's size follows Robot Parkour's CNN → GRU (256) → MLP student
  (**V**); the rest is Ours. The frame stack stays, so the only change is
  the memory.
- **Training on whole episodes** from a zero state, exactly as the student
  runs. Episodes are short (validation median 31 steps, at most 118,
  **E**), so no truncated BPTT is needed; Agarwal et al. backpropagate
  through 24-step rollouts (**V**). A batch is whole episodes adding up to
  at least 256 steps.
- **Random shift:** one offset per episode, the same for all its steps
  (Ours). A shift that jumped between steps would look like motion to the
  GRU.
- **Plumbing check** (`results/student/plumbing_gru`, **E**): every part
  ran. Refits take about 0.15 s per batch, as for the stack, so the run
  should take about 2.5 h.

**Result** (validation seeds 0–99, **E**; stopped by the team after round
11, the rest of the setup as `dagger_s1`):

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GRU success (of 100) | 0 | 0 | 2 | 1 | 4 | 16 | 8 | 2 | 5 | 8 | 16 | 9 |
| Stack success (`dagger_s1`) | 0 | 2 | 7 | 8 | 10 | 23 | 25 | 24 | 27 | 27 | 24 | 28 |
| GRU gap (hidden / visible) | – | 0.38 | 0.39 | 0.23 | 0.24 | 0.21 | 0.21 | 0.21 | 0.20 (0.23 / 0.19) | 0.21 | 0.21 | 0.20 (0.23 / 0.19) |
| GRU fit | 0.025 | 0.110 | 0.120 | 0.122 | 0.114 | 0.115 | 0.110 | 0.112 | 0.110 | 0.105 | 0.097 | 0.094 |

- The GRU trailed the stack in every round from 1 on, on success, gap
  and fit, and swung between collisions and timeouts from round to round
  (collision 63% in rounds 5 and 10, timeouts 37–46% in between).
- Memory did not close the hidden-frame gap: the GRU's error on hidden
  frames stayed about 0.23 against 0.19 visible, as for the stack.
- So on this task and budget, memory is not what the student lacks. One
  caveat: the GRU trains on about 9 whole episodes per batch, so its
  batches are less varied than the stack's 256 independent steps, which
  may have slowed it.
- **A memory problem on MPS:** from round 10 the machine swapped (8.8 GB
  of swap) and one refit slowed from about 5 to more than 15 minutes. The
  process held 17 GB, 4.2 GB of it GPU memory. The likely cause is MPS
  caching a block for every batch shape, since whole-episode batches vary
  in size. `fit` now empties the MPS cache after every refit.

## 5d. Third run: the auxiliary pose loss (`dagger_a1`)

Chosen by the team on 2026-11-24 after the GRU. One change from
`dagger_s1`: `--aux-weight 1`.
- **Why:** the stack student's errors are spread over every phase and it
  generalizes worse than it fits (section 5b), the signature of weak
  perception. A pose loss gives the encoder direct, dense supervision for
  what the teacher needs from the frames. The plan's fallback list
  (`docs/phase2_plan.md` section 7) cites GenH2R, which adds a forecasting
  loss to its point-cloud student (Wang et al. 2024; not checked here).
- **Targets** (`dap.e2e_student.pose_targets`, 15 values): the partner quantities
  the teacher acts on (`dap.teacher.teacher_features`):
  - the partner palm's position relative to ours (3);
  - its velocity (3);
  - the rotation from our palm to the antiparallel target, R_err (9).

  They come from `info["privileged"]`, latency-matched like the labels,
  and are normalized by their round-0 mean and std.
- **Head:** an MLP 256 on the same encoder features as the action MLP,
  used in training only. The trained network has 3.85M parameters; the
  deployed policy still uses only the 2.01M of the stack.
- **Loss:** action MSE + 1.0 × the pose head's mean normalized MSE (Ours).
- **New diagnostic:** `gap_pose_mse`, the pose head's error on each round's
  new states before refitting. This is the generalization of the
  perception itself; 1.0 means no better than predicting the mean.
- **Plumbing check** (`results/student/plumbing_aux`, **E**): every part
  ran. The pose head added nothing measurable to the refit time.

**Result** (validation seeds 0–99, **E**; all 15 rounds, 2.5 h):

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pose loss success (of 100) | 0 | 1 | 5 | 19 | 15 | 16 | 20 | 16 | 19 | 21 | 25 | 26 | 20 | 23 | 29 | **33** |
| Stack success (`dagger_s1`) | 0 | 2 | 7 | 8 | 10 | 23 | 25 | 24 | 27 | 27 | 24 | **28** | 24 | 23 | 25 | 23 |
| Pose loss gap | – | 0.338 | 0.289 | 0.215 | 0.204 | 0.195 | 0.189 | 0.189 | 0.186 | 0.180 | 0.182 | 0.178 | 0.169 | 0.184 | 0.185 | 0.165 |
| Stack gap | – | 0.353 | 0.290 | 0.221 | 0.203 | 0.193 | 0.189 | 0.179 | 0.173 | 0.174 | 0.172 | 0.171 | 0.166 | 0.165 | 0.174 | 0.160 |
| Pose gap (`gap_pose_mse`) | – | 2.34 | 1.72 | 0.88 | 0.67 | 0.63 | 0.65 | 0.62 | 0.68 | 0.56 | 0.64 | 0.51 | 0.55 | 0.64 | 0.54 | 0.48 |
| Pose fit (`fit_pose_mse`) | 0.26 | 0.71 | 0.79 | 0.70 | 0.58 | 0.48 | 0.43 | 0.41 | 0.41 | 0.39 | 0.38 | 0.35 | 0.35 | 0.34 | 0.34 | 0.32 |

- **No detectable effect on success.**
  - Averaged over rounds 8–15, the two runs succeed equally: 24.5% with
    the pose loss and 25.1% without. Per seed, the difference is −0.6
    points (bootstrap 95%: −5.1, +4.0).
  - The best rounds also do not differ. Round 15 here (33) against round
    11 of `dagger_s1` (28): on the same seeds, 19 are solved only by the
    pose-loss student and 14 only by the stack, exact sign test p = 0.49.
  - Both best numbers are the maximum of 16 noisy rounds scored on the same
    100 seeds, so both are optimistic. Only the check on seeds 100–299 gives
    an unbiased estimate.
- **The action error is slightly worse, not better.**
  - On the student's own states the gap is higher than `dagger_s1`'s in
    most rounds from 7 on, by about 0.01 (0.165 against 0.160 in round 15).
    The training error is also slightly higher (0.077 against 0.073).
  - The hidden-frame split is unchanged (0.195 hidden, 0.157 visible in
    round 15).
- **The perception did learn the pose, and still generalizes worse than it
  fits.** The pose head's error on new states fell from 2.3 to 0.48, while
  its training error was 0.32: about 1.5× apart, against 2.2× for the
  actions.
- **So better pose estimates did not buy better actions.** Most of the
  remaining action error lies between the estimate and the action, or in
  what the 15 targets leave out, not in seeing the partner. One candidate
  this does not test is the teacher's sensitivity: if a small pose error
  moves its action a lot, a student with this pose error cannot match it.
- **Outcomes in round 15:** 53% contact (33% successful), 29% collision,
  18% timeout. On the same seeds the teacher solved 65 seeds this student
  missed; the student solved 1 the teacher missed.
- **Selection:** by the rule set before the runs (success, then mean loss,
  on seeds 0–99), the best student over all three runs is this run's round
  15 (`ckpt_round15.pt`), 33/100 [Wilson 95%: 24.6, 42.7]. It is the last
  round, so a longer run might have gone higher; `dagger_s1` levelled off
  from round 5.

## 5e. Check on validation seeds 100–299 (`dagger_a1` round 15)

`scripts/check_e2e_student.py`, config `student_check` (defined in the
script, so `dap/experiment.py` keeps the source hash the published study
records): validation seeds
100–299, paired, disjoint from the 0–99 the round was chosen on;
`results/student_check/dagger_a1_ckpt_round15/`, **E**. A check, not H1:
the evaluation seeds are untouched.

| | Success [Wilson 95%] | Contact | Collision | Timeout | Mean loss [95%] | Median rot err at contact |
|---|---|---|---|---|---|---|
| Student (`dagger_a1` round 15) | 37.0% [30.6, 43.9] | 64.0% | 23.5% | 12.5% | 9.27 [8.34, 10.22] | 12.2° |
| `servo_depth` (same frames) | 14.0% [9.9, 19.5] | 18.5% | 73.0% | 8.5% | 16.36 [15.48, 17.22] | 12.3° |
| `servo_gt_cam` (perfect perception) | 83.5% [77.7, 88.0] | 84.0% | 16.0% | 0 | 4.86 [3.96, 5.83] | 0.6° |
| Teacher (`ckpt_dagger13`) | 93.0% [88.6, 95.8] | 93.5% | 5.0% | 1.5% | 2.11 [1.55, 2.74] | 1.6° |

- **The student beats `servo_depth` on the same frames.** It succeeds
  where `servo_depth` fails on 64 seeds, and the reverse on 18: exact
  McNemar p < 0.0001. Its loss is 7.09 lower [5.80, 8.41] (paired
  bootstrap). The difference is mostly collisions: 23.5% against 73%.
- **It is far below the teacher and `servo_gt_cam`.** The teacher succeeds
  where it fails on 113 seeds (the reverse: 1); `servo_gt_cam` on 101 (the
  reverse: 8). Both p < 0.0001.
- **The check did not shrink the selection score.** 37% on these seeds
  against 33% on the selection seeds, well inside each other's intervals.
- **Rotation is the limit.** Its contacts land as close as `servo_gt_cam`'s
  (median position error 2.6 cm), but its median rotation error at contact
  is 12.2°, the same as `servo_depth`'s, against the 15° tolerance. 54 of
  its 128 contacts (27% of trials) failed on rotation alone, at a median
  24°. The teacher's is 1.6°. This agrees with section 5d: the remaining
  error is in the palm's orientation, which about 15 px of noisy depth
  barely resolves.
- **Faster partners hurt it, as they hurt everything:** 47% success below a
  peak speed of 0.3 m/s, 24% above 0.75 m/s.
- **Reproducible:** the teacher's and `servo_gt_cam`'s rows match the
  teacher's bar check on the same seeds exactly (section 2b of
  `docs/teacher_design.md`), so the trials are deterministic per seed.

## 5f. Where the check's failures are (same trials, **E**)

From `results/student_check/dagger_a1_ckpt_round15/trials.jsonl`, using
the ground-truth fields of `dap/scoring.py`. Validation seeds 100–299.

**Palm position is mostly fine.**
- The palms touch in 128 of 200 trials (teacher 187).
- At contact, the median in-plane offset is 2.6 cm. That matches
  `servo_gt_cam` (2.6 cm) but is twice the teacher's (1.2 cm).

**Most rotation failures are finger roll.** 54 contacts failed on rotation
(`rot_err` > 15°). Split into the two parts of the rotation:

| Part over 15° | Contacts |
|---|---|
| `finger_err` only | 38 |
| `angle_err` (palm normal) only | 2 |
| both | 7 |
| neither alone (combined over 15°) | 7 |

The teacher has one such contact (finger only).

**The roll errors are imprecise, not flipped.**
- On those 54 contacts, `finger_err` has quartiles of 16.4°, 21.7° and
  44.6°, and a 90th percentile of 66.8°.
- Only 3 exceed 90°.
- So the student is not confusing the finger direction's sign; it reads
  the roll too coarsely.

**72 trials never make a valid contact:** 47 collisions and 25 timeouts.
- **Collisions:**
  - In 24, a non-palm pair penetrates (`min_arm_dist` < 0: our arm or
    hand against the partner's, palm pair excluded).
  - In the other 23, the palm boxes overlap without a valid contact:
    edge-on, from the side or from behind.
  - At closest approach the collisions are a median 35.3° off in rotation.
- **Timeouts:** they hover a median 3.9 cm from the partner palm, at 16.2°.

**Ceiling.** Fixing roll on the contacts alone would lift success to at
most 64%. The other 36 points are approach failures, and rotation probably
contributes to those too.

**Figure:** `results/figures/hand_and_finger_failures.png`, made by
`results/figures/hand_figure.py`. Both are gitignored, and the script uses
training scenarios only. Panels:
- the hand rendered in Drake, the required meeting, and the roll error;
- the student's view of the partner hand;
- the MSE averaging failure mode;
- this breakdown.

## 6. Decisions for the team

1. **Approve the design:** the capped aggregated DAgger, the frame-stack
   CNN first, MSE to the frozen teacher, and 212×120. *Approved and built
   2026-11-23.*
2. **Approve the run:** the plumbing check passed; up to 15 rounds take
   about 3.1 h. *Approved 2026-11-23.*
3. **Memory:** start with the stack (proposed), or with the GRU given the
   precedents? The stack is cheaper to build. The GRU is likely needed for
   occlusion.
4. **The next runs (section 7):** proposed 2026-11-30, not yet approved.

## 7. Proposal: the next runs (2026-11-30, not approved)

### 7a. What the published student and section 5f suggest

**The published student's development runs.** All on validation seeds,
from `docs/perception_results/training/student/selection.json`:
- **A pose bottleneck alone does not help.** The whole-image pose student
  (CNN → 12 partner values → frozen teacher) scored 22/64 on seeds 300–363
  and 24/64 on 400–463, about the same as this student's 37%. The seeds
  and teachers differ, so this is not a paired comparison.
- **Structured perception does help.** A heatmap, a calibrated camera ray,
  a crop around the palm and a finger-sign classifier scored 39/64, then
  47/64 after one DAgger round.
- **Its first failure was finger flips.** Its first whole-image model
  scored 2/64. On its training rollouts the median finger error was 54.5°
  and the 80th percentile 127.3° (`initial_diagnostic.json`).
- **Ours is different.** Our roll errors are mostly 15–45° (5f), so a sign
  classifier is not our fix.

**Facts that bear on roll:**
- **The hand.**
  - It is welded to `iiwa_link_7` by a translation only (`dap/scene.py`),
    so the palm normal is link 7's axis and the fingers lie along its x
    axis.
  - Joint A7 rolls the fingers about the normal: ±175°, up to 180°/s
    (`docs/setup.md` section 2, **V**).
- **The meeting roll is not sampled.** It falls out of a 14-joint IK
  started from random joint configurations (`dap/feasibility.py`). Finger
  directions differ by up to 179° between scenarios (`docs/setup.md`,
  **E**).
- **The partner hand is small in the image.**
  - At 1.5 m the palm plus finger plate (18×12 cm) spans about 13×9 px at
    212×120 (fx = 108.2 px). This is a geometric estimate. The palm alone
    is about 60 px, consistent with `docs/setup.md`'s 950 px at 848×480.
  - A 15° roll moves the finger end about 1.7 px.
  - `servo_depth`'s plate fit flips the finger sign on 15% of its fixes
    (`docs/setup.md`).

**Our own choices that may work against us:**
- **The random shift** (6, 10) px is ±3.2° × ±5.3°, about ±9 cm sideways
  at 1 m. The camera is fixed relative to our base, so absolute image
  position encodes where the partner is, and the shift blurs it. This
  should cost position more than roll.
- **Flatten plus dense layer.**
  - The palm falls in one or two cells of the final 8×14 map.
  - After flattening, no weights are shared between image locations, so
    roll has to be learned separately at each place.
- **The pose loss targets** (relative position and `R_err`) are taken
  relative to our own palm. Predicting them needs arm state, which lets
  the pose head lean on it.
- **The inputs include our palm pose, `t` and `prev_action`.** These are
  the inputs through which a network can copy the expert's correlations
  instead of reading the image (de Haan et al. 2019; Wen et al. 2020).
- **Round 0 is the teacher alone**, which succeeds 93% of the time, so the
  first data cover a narrow set of states. The published student's first
  data also include 768 rollouts of a weaker IK-goal depth policy.

**What the literature supports.** Checked against the papers' text on
2026-11-30 unless marked (references below):
- **No plain ViT from scratch.** Diffusion Policy's Table 5: ViT-B/16 from
  scratch 22%, ResNet-18 from scratch 94% (**V**). The ViT paper finds ViTs
  "a few percentage points below ResNets" on ImageNet without strong
  regularization, and hybrids "slightly outperform ViT at small
  computational budgets" (**V**).
- **CNN plus attention over its feature map has strong precedents:**
  - DETR's learned object queries (**V**);
  - CLIP's attention pooling (**V**);
  - ACT's ResNet-18 feature tokens with a 2-D sinusoidal position
    embedding (**V**; its decoder queries are fixed, not learned);
  - LocoTransformer on depth plus proprioception (**V**).

  **But no paper here isolates a gain in in-distribution precision.**
  - ACT never ablates its image encoder.
  - RT-1 has no ablation without TokenLearner and credits it only with a
    2.4× speedup.
  - LocoTransformer's gains are in generalization. On its training
    environment, plain concatenation "performs as well" (**V**).
- **Spatial softmax is the established default.** It is a per-channel
  soft-argmax (Levine et al. 2016), used in robomimic and Diffusion Policy
  (**V** for Diffusion Policy; the others checked at abstract level). One
  pooling comparison found it best on average among standard choices
  ("The Temporal Trap"; abstract level, numbers not checked).

### 7b. Protocol for every run (Ours)

- **Everything as in `dagger_a1` except the change under test:**
  - bank `banks/train_nominal_20000.pkl` (sha256 62136bc9…);
  - teacher `results/teacher/dagger_15/ckpt_dagger13`;
  - round 0: 30k steps, 20 epochs;
  - 15 rounds of 30k steps, 5 epochs each;
  - dataset cap 150k steps;
  - Adam 3e-4, batch 256, pose-loss weight 1.0.
- **Selection:** the rule set before the earlier runs (success, then mean
  loss) on validation seeds 0–99.
- **Check:** the selected round on 100–299 with
  `scripts/check_e2e_student.py`. Compare it with `dagger_a1` round 15 on
  the same seeds: exact McNemar on success, paired bootstrap on loss.
- **What 200 seeds can show:** differences below roughly 10 points are
  unlikely to be resolved. This is a rough estimate, not a power
  calculation.
- **Sequential adoption:** a change that wins on seeds 0–99 is kept for the
  next run.
- **Cost:** about 2.5 h per run on the Mac (`dagger_a1` ran 03:40–06:10,
  **E**).
- **Evaluation seeds stay untouched.**

### 7c. Runs, in order

| # | Change | What it targets | Prediction |
|---|---|---|---|
| E1 | No random shift (`--shift 0 0`, no code change). Try ±1 px (about 0.5°) only if E1 overfits. | absolute image location | fewer collisions and timeouts; little change in roll |
| E2a | Spatial softmax on the last conv layer instead of flatten plus dense: 2 coordinates per channel (64 channels, Ours) | location; roll from keypoints at the finger and wrist ends | cheap, established default |
| E2b | Keep conv 1–2 (stride 4: a 30×53×64 grid), add a 2-D sinusoidal position encoding, then 4–8 learned queries (Ours) cross-attend over the grid; the pooled vectors plus arm state feed the action MLP | a learned crop, and one roll reader shared across the image | precedents support robustness more than precision |
| E3 | The pose head reads image features plus arm state, zeroed after normalization on 35% of samples (the published student's rate; Ours). Targets become the 12 world-frame partner values (position, velocity, normal, finger axis). The action head is unchanged. | stop "the partner is wherever my hand is heading" | the image features must carry the partner pose |
| E4 | Round 0 mixes three kinds of driver: the teacher; the teacher with noise on its executed actions while its clean actions are stored as labels (DART, Laskey et al. 2017; noise scale Ours); and early checkpoints of `dagger_s1`/`dagger_a1`. The 30k budget stays the same. | states off the teacher's path | earlier recovery |

**Order:**
1. E1.
2. E2a, then E2b.
3. E3 and E4 together, since both target states the student has never
   seen. A full factorial costs too much at 2.5 h per run.

**Watch overfitting** in E1 and E2. In round 15, `dagger_a1`'s action
error on its training data was 0.077, against 0.165 on its own new states
(section 5d).

**Possible later options:**
- drop `prev_action` and `t` from the student's input (Wen et al. 2020);
- store frames with the published student's 2×2 nearest-return pooling if
  memory binds (`dagger_a1` reached 9.1 GB at 124k steps).

### 7d. Questions for the team

1. **Approve the runs and their order** (7c).
2. **What is this student for?** Is it a comparison method next to the
   published student, or a contender? That decides whether it ever gets
   its one run on evaluation seeds.
3. **Should the meeting roll be conventional?** A scenario mode with a
   narrow roll band would be a new option; the presets stay unchanged.
   Human daps settle the roll by convention.
4. **Should we model camera calibration error?** It needs a sourced
   magnitude first. Today the camera is placed exactly, and both students
   rely on that exact view.

### 7e. E2a as built: spatial-softmax keypoints, no shift (`dagger_e2a`)

Chosen by the user on 2026-12-01 as the first change, with the random
shift set to the published student's. It changed two things at once
against `dagger_a1`: the encoder and the shift. **The user stopped this
run on purpose after round 2** (2026-12-01, about 02:25) and replaced the
plan of separate runs with one combined run (section 7g). It was not a
crash. Its partial rounds are below. An agent misread the stop as a crash
and relaunched it; the relaunch was stopped on the user's instruction
before finishing round 0 (`results/student/dagger_e2a_relaunch`, a
`config.json` only).

**Network** (`SpatialSoftmaxNet`, `--arch spatial`):
- The stack's four convs and ReLUs, with conv 3 and 4 at stride 1 instead
  of 2 (Ours). The maps stay at a quarter of the image, 30×53 at 212×120:
  the grid of the published student's heatmap (`dap/student_spatial.py`,
  **V** in code). No pooling, since "locational information is important
  for control" (Levine et al. 2016, section 5.1, **V**).
- Each of the 64 channels is a keypoint (Ours; Levine et al. use 32 maps
  and robomimic's default is 32, **V**):
  - a softmax over the channel's map, with no temperature, as in Levine et
    al. section 5.1 (**V**). robomimic's default temperature is a fixed
    1.0, the same thing (**V**, `SpatialSoftmax` in
    `robomimic/models/base_nets.py`);
  - the expected image position, x and y on robomimic's grid from −1 to 1
    (**V**, same code);
  - the expected depth / z_far in each of the 3 frames, read from that
    frame pooled to the same grid by its nearest return per 4×4 block,
    0 where the block has no return (Ours). Keypoint positions alone carry
    no distance; the nearest-return pooling follows the published
    student's 2×2 `pack_depth` (**V** in code).
- 64 × (2 + 3) = 320 image features, then the normalized proprio and the
  stack's MLP 256-256 to 7 tanh outputs, and the same pose head (MLP 256 to
  the 15 targets, training only, weight 1.0).
- **Size and speed** (**E**, M3 Pro): 252k deployed parameters (the stack:
  2.01M), 346k with the pose head. One action takes 1.8 ms on one CPU
  thread (the stack: 1.4 ms). A training step on MPS runs at 1,860
  samples/s against the stack's 2,910 (synthetic batches of 256,
  channels-last), so a run should take about 35 min longer.
- **Checks** (`tests/test_e2e_student.py`): shapes, keypoints within
  [−1, 1], expected depths within the frame's range, a keypoint that lands
  on the spot its channel responds to, the fit, and save/load. The stack
  and GRU checkpoints act bit-identically after the encoder was split
  into `_make_cnn` and `image_features` (checked on `dagger_a1` round 15
  and `dagger_g1` round 5).

**Shift:** none (`--shift 0 0`). The published spatial student "retains
the image coordinates by dispensing with random shifts" and was fitted with
`--shift 0` (its training README, **V**). A shift would also move every
keypoint by up to ±10 px, the absolute location this encoder is meant to
keep.

**An earlier, unrecorded E1 attempt.** `results/student/dagger_a1_noshift`
(started 2026-11-30 19:07, the `dagger_a1` setup with `--shift 0 0`) died
in round 4 when `scripts/train_student.py` disappeared from the working
tree, apparently during a branch switch. Its first rounds (validation
seeds 0–99, **E**):

| Round | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| No shift: success / gap / fit | 0 / – / 0.028 | 2 / 0.389 / 0.058 | 4 / 0.325 / 0.055 | 5 / 0.272 / 0.050 |
| `dagger_a1`: success / gap / fit | 0 / – / 0.033 | 1 / 0.338 / 0.093 | 5 / 0.289 / 0.104 | 19 / 0.215 / 0.102 |

Without the shift the fit error halved but the error on the student's own
new states rose: early signs of overfitting, from one seed of three rounds.
Watch the gap-to-fit ratio in the combined run (7g).

**Rounds before the stop** (`results/student/dagger_e2a`, validation seeds
0–99, **E**; everything else as 7b). Two rounds are too few to compare with
anything; the numbers are recorded, not interpreted.

| Round | 0 | 1 | 2 |
|---|---|---|---|
| Success (of 100) | 0 | 0 | 7 |
| `dagger_a1` success | 0 | 1 | 5 |
| Gap (`dagger_a1`) | – | 0.329 (0.338) | 0.273 (0.289) |
| Fit (`dagger_a1`) | 0.030 (0.033) | 0.081 (0.093) | 0.090 (0.104) |
| Pose gap (`dagger_a1`) | – | 2.92 (2.34) | 1.33 (1.72) |

Round 0 collected the same 1,271 teacher-driven episodes as `dagger_a1`
(same seeds). Its checkpoint, `ckpt_round0.pt`, sets the DART noise of the
combined run (7g).

### 7f. E3 and E4 as built (2026-12-01)

Asked for by the user on 2026-12-01 ("matching our data setups to be more
robust"). They run together with E2a and the shift change in one run
(7g).

**E3: a pose head that must read the image** (`--aux-targets world
--aux-mask 0.35`; `--aux-weight` keeps its meaning):
- **Targets:** the 12 world-frame partner values `info["privileged"][...,
  31:43]` (position, velocity, normal, finger direction;
  `PARTNER_TRUTH_LAYOUT` in `dap/envs/dap_env.py`), latency-matched like
  the labels and normalized by their round-0 statistics
  (`dap.e2e_student.world_targets`). These are what the published student
  estimates (`dap/student.py`, **V** in code). Unlike the 15 relative
  targets, they do not depend on our arm.
- **Input:** the same image features and normalized proprio as the action
  head, but the proprio is zeroed (after normalization) on 35% of training
  samples, drawn per sample. 35% is the published student's rate
  (`dap/student.py` and `dap/student_spatial.py`, **V** in code; its README
  calls it a project design choice). The action head always gets the
  proprio, as the published student's frozen actor does. No masking at
  inference or in the `gap_pose_mse` diagnostic.

**E4: round 0 from three kinds of driver** (Ours: the same 30k-step
budget, in thirds):
- 10k steps teacher-driven (the first jobs of `dagger_a1`'s round 0, same
  seeds).
- 10k steps teacher-driven with DART noise (`--warm-noise-steps`). DART
  injects Gaussian noise "into the supervisor's policy while demonstrating"
  and trains on the supervisor's own controls at the visited states (Laskey
  et al. 2017, abstract, section 4 and Eq. 2, **V**). Here:
  - the noise is added to the executed action only, then clipped to
    [−1, 1] as the env does; the stored label stays the teacher's clean
    action;
  - it is drawn independently per step, from one stream per episode of a
    job, so collection stays the same for any number of workers;
  - its covariance is DART's estimate for squared loss: the second moment of
    the current policy's action errors on held-out supervisor
    demonstrations, not rescaled (α = T·tr(Σ̂), as in their MuJoCo runs;
    section 4.1 and appendix, **V**). Our stand-in for "the current
    policy" is `dagger_e2a`'s round-0 checkpoint (the same spatial encoder,
    trained on 30k clean teacher steps; the user's choice), scored on 3k
    held-out teacher-driven steps (seed 89; Ours). One noise update, as in
    their robot experiment (K = 2, **V**).
- 10k steps driven by early students, labelled by the teacher
  (`--warm-drivers`): `dagger_a1` rounds 1 and 3, 5k steps each (Ours;
  1% and 19% on validation seeds 0–99). The published student's first data
  likewise include 768 episodes of a weaker depth policy (its training
  README, **V**).
- Round 0 is never dropped from the capped dataset, so these states stay
  in training throughout.

**Checks** (`tests/test_e2e_student.py`, **E**): the world targets are the
partner truth; the pose head's proprio is zeroed on 35% ± 3% of 4,000
training samples and on none at inference, and the action head's never;
under noise the executed actions differ from the labels while the labels
stay the teacher's, and the same stream gives the same noise; the
covariance is the errors' second moment.

### 7g. The combined run (`dagger_c1`)

Chosen by the user on 2026-12-01 in place of separate runs: every change
below at once, everything else as 7b (bank, teacher, 15 rounds of 30k steps,
5 epochs, cap 150k, Adam 3e-4, batch 256, pose-loss weight 1.0, selection
on validation seeds 0–99, check on 100–299). Started 2026-12-01 02:48.

**A win cannot be credited to any single change.** Against `dagger_a1`
this run tests the whole package. A difference may come from any of the
changes, and one may hide another's effect. Section 7c's per-change
predictions are not tested.

**Every change from `dagger_a1`** (`--arch spatial_pub`,
`PublishedStyleSpatialNet`; labels as at the top of this document):

| # | Change | Label |
|---|---|---|
| 1 | Spatial-softmax keypoints instead of flatten plus dense: conv 3–4 at stride 1, 64 keypoints on the 30×53 grid, softmax without temperature, x, y on a −1…1 grid, and per keypoint the expected depth in each of the 3 frames (7e) | Levine et al. 2016 §5.1 and robomimic's code (**V**) for the softmax and grid; the published student's 30×53 heatmap grid (**V**, code); stride, 64 keypoints and the depth readout **Ours** |
| 2 | No random shift (`--shift 0 0`) | the published spatial student's `--shift 0` (**V**, its README) |
| 3 | Depth input: no return (0) set to the 3 m far plane, then (depth − 1.5) / 0.75, at full 212×120 resolution (no 2×2 pooling). Replaces depth / z_far with holes at 0 | `pack_depth` and `(depth - 1500) / 750` in `dap/student.py` and `dap/student_spatial.py` (**V**, code); full resolution **Ours** (the user's choice) |
| 4 | The keypoints' expected depths read from that normalized input, the minimum per 4×4 block, so a hole reads as the far plane | **Ours**, consistent with 3 |
| 5 | Conv → GroupNorm(4, channels) → SiLU after every conv, with our kernels, strides and channels; SiLU in the action and pose heads; tanh output kept | `conv()` in `dap/student_spatial.py` (**V**, code); SiLU in the heads as in its `head` (**V**) |
| 6 | Zero action until the first frame has arrived (newest frame all zeros), in validation, the check and student-driven collection | `forward` in `dap/student.py` (**V**, code) |
| 7 | Steps without a frame left out of the action loss (the pose loss keeps them) | **Ours**: the policy never acts on them |
| 8 | E3: pose head on the 12 world-frame partner values, its proprio zeroed on 35% of training samples (7f) | targets and rate as the published student (**V**, code) |
| 9 | E4: round 0 = 10k clean teacher + 10k teacher with DART noise + 5k steps each driven by `dagger_a1` rounds 1 and 3 (7f) | DART's noise form and covariance (Laskey et al. 2017, **V**); the split and drivers **Ours** |
| 10 | Noise covariance from `dagger_e2a/ckpt_round0.pt` on 3k held-out teacher steps | the user's choice; held-out size **Ours** |
| 11 | Trained in the default memory layout (`--no-channels-last`) | for speed (below; **E**); it also gives the exact maths |

Not changed: the frame-stack (3 frames), 212×120, no memory, the teacher's
labels and MSE action loss, the dataset cap, and every seed split. No
heatmap and no crop. The "gap" diagnostic still includes the steps without
a frame, where this student outputs zero; `dagger_a1`'s included its own
actions there.

**Measured before the run** (**E**, M3 Pro):
- 253k deployed parameters, 346k with the pose head; 2.4 ms per action on
  one CPU thread.
- GroupNorm halves training speed on MPS: 1,009 samples/s channels-last
  and 1,261 in the default layout, against 1,909 for `spatial` without
  it. The run should take about 3.5–4 h.
- Existing checkpoints act bit-identically to the committed code
  (`dagger_a1` round 15 and `dagger_g1` round 5, including a step before
  the first frame), and `dagger_e2a`'s load as before.
- `make test`: 166 passed. New tests: holes go to the far plane, including
  in the keypoint depths; the GroupNorm/SiLU layout; a zero action before
  the first frame in `Student` and in collection; that labels on no-frame
  steps change nothing in training.
- **Plumbing run** (`results/student/plumbing_c1`, the same options at a
  tiny scale; not a result): every part ran. The DART noise's per-joint
  standard deviation came out at 0.11–0.25 (in action units, of ±1). The
  noisy teacher still succeeded in 31 of 32 episodes, the `dagger_a1`
  round-1 and round-3 drivers in 0 of 35 and 2 of 25.

**Provenance.** The code was uncommitted when the run started (provenance
`f187893-dirty`). A copy and the diff from `f187893` are in
`results/student/dagger_c1/code/`.

```bash
.venv/bin/python scripts/train_e2e_student.py --name dagger_c1 --arch spatial_pub --shift 0 0 \
    --no-channels-last --aux-weight 1 --aux-targets world --aux-mask 0.35 \
    --warm-steps 10000 --warm-noise-steps 10000 \
    --noise-from results/student/dagger_e2a/ckpt_round0.pt \
    --warm-drivers results/student/dagger_a1/ckpt_round1.pt results/student/dagger_a1/ckpt_round3.pt \
    --warm-driver-steps 5000 > results/student/dagger_c1.log 2>&1
```

### 7h. Result of the combined run (`dagger_c1`)

**Training and selection** (validation seeds 0–99, **E**; 15 rounds,
02:48–05:50, 3.0 h):

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dagger_c1` success (of 100) | 9 | 35 | 27 | 37 | 44 | 54 | 58 | 56 | 65 | 59 | 65 | 66 | 71 | **71** | 70 | 70 |
| `dagger_a1` success | 0 | 1 | 5 | 19 | 15 | 16 | 20 | 16 | 19 | 21 | 25 | 26 | 20 | 23 | 29 | 33 |
| `dagger_c1` mean loss | 12.1 | 10.3 | 9.4 | 8.8 | 8.8 | 7.0 | 7.1 | 7.2 | 6.2 | 7.0 | 6.4 | 5.7 | 5.0 | **4.8** | 5.5 | 5.0 |
| `dagger_c1` gap | – | 0.246 | 0.180 | 0.173 | 0.150 | 0.139 | 0.139 | 0.132 | 0.126 | 0.111 | 0.114 | 0.112 | 0.111 | 0.102 | 0.106 | 0.102 |
| `dagger_a1` gap | – | 0.338 | 0.289 | 0.215 | 0.204 | 0.195 | 0.189 | 0.189 | 0.186 | 0.180 | 0.182 | 0.178 | 0.169 | 0.184 | 0.185 | 0.165 |
| `dagger_c1` fit | 0.054 | 0.072 | 0.069 | 0.062 | 0.057 | 0.053 | 0.050 | 0.048 | 0.046 | 0.044 | 0.041 | 0.040 | 0.039 | 0.038 | 0.036 | 0.035 |

- **Selected:** round 13 (`ckpt_round13.pt`), 71/100 [Wilson 95%: 61.5,
  79.0], by the rule set before the runs (success, then mean loss: round
  12 also scored 71, at loss 4.97 against 4.82).
- Round 0 already scored 9 (`dagger_a1`: 0) and round 1 35, above
  `dagger_a1`'s best round. Success levelled off at 65–71 from round 8.
- The gap fell below `dagger_a1`'s in every round (0.102 against 0.165 in
  round 15). The fit fell further, so the gap is about 2.9× the fit,
  against 2.1× for `dagger_a1`: it fits its training data relatively more
  closely, yet generalizes better in absolute terms.
- Round 0 (**E**): 1,276 episodes. Rollout success 94% for the clean
  teacher (441 episodes), 91% with DART noise (403; per-joint noise std
  0.10–0.24), 2% and 14% for `dagger_a1` rounds 1 and 3 (240 and 192).

**Check on validation seeds 100–299** (`scripts/check_e2e_student.py`,
`results/student_check/dagger_c1_ckpt_round13/`, **E**; a check, not a
result: the evaluation seeds are untouched). The three baselines were
rerun and matched `dagger_a1`'s check row for row (600 rows, every field
but timings). The published student (`models/policies/student.pt`) was also
run on the same seeds, with the same config, frozen scenarios and
`run_policy_trial` (`results/student_check/published_student/`, a scratch
script; seeds 100–299 were used in selecting neither student). It acts
through its own teacher, not ours.

| | Success [Wilson 95%] | Contact | Collision | Timeout | Mean loss | Median rot err at contact |
|---|---|---|---|---|---|---|
| **`dagger_c1` round 13** | **72.0% [65.4, 77.8]** | 77.0% | 10.0% | 13.0% | 4.86 | 4.0° |
| `dagger_a1` round 15 | 37.0% [30.6, 43.9] | 64.0% | 23.5% | 12.5% | 9.27 | 12.2° |
| Published student | 67.0% [60.2, 73.1] | 81.5% | 15.5% | 3.0% | 6.00 | 7.3° |
| `servo_depth` | 14.0% [9.9, 19.5] | 18.5% | 73.0% | 8.5% | 16.36 | 12.3° |
| `servo_gt_cam` | 83.5% [77.7, 88.0] | 84.0% | 16.0% | 0 | 4.86 | 0.6° |
| Teacher | 93.0% [88.6, 95.8] | 93.5% | 5.0% | 1.5% | 2.11 | 1.6° |

Paired on the same 200 seeds (exact McNemar on success; paired bootstrap
on loss, `dagger_c1` minus the other):

| Against | Only `dagger_c1` succeeds | Only the other | p | Loss difference [95%] |
|---|---|---|---|---|
| `dagger_a1` round 15 | 79 | 9 | < 0.0001 | −4.40 [−5.42, −3.43] |
| Published student | 27 | 17 | 0.17 | −1.14 [−1.96, −0.32] (p = 0.008) |
| `servo_gt_cam` | 20 | 43 | 0.005 | −0.00 [−1.13, 1.18] |
| Teacher | 2 | 44 | < 0.0001 | +2.76 [1.91, 3.62] |

- **The package roughly doubles success over `dagger_a1`** (37% → 72%).
  Which of the 11 changes did it cannot be told from this run (7g).
- **Against the published student it is level on success and better on
  loss.** 72% against 67% is not a resolved difference (p = 0.17; 7b
  expected about 10 points to be needed). The loss is lower by 1.1, and
  the median rotation error at contact is 4.0° against 7.3°. Both
  students were checked on seeds neither was chosen on, but with
  different teachers.
- **Palm-to-palm contact without collision** (outcome "contact"): 77.0%,
  against 64.0% for `dagger_a1` (46 vs 20 discordant seeds, p = 0.002)
  and 81.5% for the published student (14 vs 23, p = 0.19). Contacts
  with the palm normals within 15° (`palm_ok`): 153, against 119 and 156.
- **The roll problem of 5f is mostly gone.** 10 contacts failed on
  rotation (`dagger_a1`: 54; published: 29): 7 on finger roll only, 1 on
  both parts, 2 on neither alone; none flipped by more than 90°. The
  median rotation error at contact fell from 12.2° to 4.0°, and the
  median position error from 2.6 to 1.6 cm.
- **What is left is the approach.** 46 trials never make a valid contact:
  - 20 collisions: 10 with a non-palm pair penetrating, 10 with the palm
    boxes overlapping without a valid contact (`dagger_a1`: 24 and 23);
  - 26 timeouts, hovering a median 3.6 cm from the partner palm at 10.6°
    (`dagger_a1`: 25, at 3.9 cm). The published student times out 6
    times. Timeouts are now the largest failure.
- **By peak partner speed** (below 0.3, 0.3–0.75, above 0.75 m/s; 38, 124
  and 38 seeds): 66%, 79% and 55% (published: 63%, 77% and 39%;
  `dagger_a1`: 47% below 0.3 and 24% above 0.75, section 5e).
- **No shrinkage on the check:** 72% here against 71% on the selection
  seeds.

### 7i. Which changes mattered: first probes (2026-12-01, **E**)

The user asked which of the combined run's changes did the work. These are
probes on validation seeds 0–99 only (no check, no evaluation seeds).

**Earlier partial runs, rounds 0–3** (success on seeds 0–99): `dagger_a1`
0, 1, 5, 19; `dagger_a1_noshift` (no shift only) 0, 2, 4, 5; `dagger_e2a`
(spatial softmax + no shift) 0, 0, 7; `dagger_c1` 9, 35, 27, 37. Spatial
softmax and no shift did not give the fast start, alone or together. These
runs stopped early, so this says nothing about later rounds.

**Hold still at test time only** (`dagger_a1` round 15, outputting zero
until its first frame; the plain replay matched its stored rows on all 100
seeds): 30/100 against 33/100 (4 vs 7 discordant seeds, p = 0.55; loss
+0.41 [−0.12, +1.00]). Acting before the first frame was not what held
`dagger_a1` back. Leaving those steps out of training (change 7) was not
tested.

**Leave out E4** (`dagger_c1_noE4`): `dagger_c1`'s exact config, but round
0 is 30k clean teacher steps (no DART noise, no student drivers), 10
rounds, `--no-palm-label` (diagnostic only), code `58bd4a5`. 12:26–14:19.
Paired with `dagger_c1` on the same seeds (exact McNemar; paired bootstrap
on loss, without E4 minus with):

| Round | `dagger_c1` | Without E4 | Only c1 / only without | p | Loss difference [95%] |
|---|---|---|---|---|---|
| 0 | 9 | 0 | 9 / 0 | 0.004 | +4.74 [+3.48, +6.00] |
| 1 | 35 | 26 | 22 / 13 | 0.18 | +2.27 [+0.72, +3.82] |
| 2 | 27 | 29 | 15 / 17 | 0.86 | +1.49 [+0.11, +2.90] |
| 3 | 37 | 30 | 14 / 7 | 0.19 | +1.12 [−0.13, +2.30] |
| 4 | 44 | 44 | 15 / 15 | 1.00 | +0.25 [−1.18, +1.67] |
| 5 | 54 | 57 | 7 / 10 | 0.63 | +0.25 [−0.72, +1.30] |
| 6 | 58 | 65 | 6 / 13 | 0.17 | −0.73 [−1.76, +0.25] |
| 7 | 56 | 63 | 6 / 13 | 0.17 | −1.14 [−2.37, +0.03] |
| 8 | 65 | 67 | 10 / 12 | 0.83 | −0.11 [−1.44, +1.16] |
| 9 | 59 | 70 | 5 / 16 | 0.027 | −1.51 [−2.62, −0.48] |
| 10 | 65 | 70 | 10 / 15 | 0.42 | −0.62 [−2.05, +0.73] |

- **E4 only speeds up the first rounds.** It is clearly ahead in rounds
  0–2 (loss), level by round 4, and not ahead from round 5 on.
- **It is not a winner for the final student.** Without it, rounds 6–10
  average 67% against 61%. That is not a resolved difference: 11 rounds
  were tested uncorrected (round 9's p = 0.027 would not survive Holm),
  rounds of one run are not independent, and the spread between two runs
  with the same config is unknown (network initialisation is unseeded).
- **The fast start does not need E4 either.** Without it, round 1 is at
  26% and round 2 at 29%, against 0 and 7 for `dagger_e2a`. That leaves
  Oliver's depth input with GroupNorm + SiLU (changes 3–5), leaving
  no-frame steps out of training (7) and E3 (8) as the candidates.

**Leave out E3 too** (`dagger_c1_noE4_noE3`): `dagger_c1_noE4` with the
pose head back on the 15 relative targets and no proprio masking
(`--aux-targets relative --aux-mask 0`, `aux-weight` still 1), code
`58bd4a5`, 14:50–16:46. Paired with `dagger_c1_noE4` (without E3 minus
with):

| Round | Without E4 | Without E4 and E3 | Only with E3 / only without | p | Loss difference [95%] |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 / 0 | 1 | −1.01 [−2.07, +0.04] |
| 1 | 26 | 6 | 22 / 2 | < 0.001 | +2.99 [+1.47, +4.48] |
| 2 | 29 | 35 | 7 / 13 | 0.26 | −0.16 [−1.49, +1.18] |
| 3 | 30 | 29 | 18 / 17 | 1.00 | +0.60 [−0.81, +2.00] |
| 4 | 44 | 46 | 12 / 14 | 0.85 | −0.29 [−1.51, +0.94] |
| 5 | 57 | 35 | 26 / 4 | < 0.001 | +1.58 [+0.37, +2.78] |
| 6 | 65 | 43 | 26 / 4 | < 0.001 | +2.07 [+0.90, +3.22] |
| 7 | 63 | 53 | 16 / 6 | 0.052 | +1.54 [+0.36, +2.71] |
| 8 | 67 | 65 | 12 / 10 | 0.83 | +0.83 [−0.44, +2.13] |
| 9 | 70 | 66 | 11 / 7 | 0.48 | +0.43 [−0.49, +1.37] |
| 10 | 70 | 64 | 13 / 7 | 0.26 | +0.38 [−0.77, +1.54] |

- **E3 speeds up learning.** Without it the student is far behind at
  round 1 and in rounds 5–6 (p < 0.001 each, which survives Holm over
  the 11 rounds). Most of the extra failures in rounds 5–7 are timeouts
  (38, 30, 20 against 16, 8, 8).
- **It may not change where the student ends up.** By rounds 8–10 the
  gap is 2–6 points and not resolved. Rounds 6–10 average 58% against
  67%. Median rotation error at contact over rounds 6–10: 5.9° against
  5.4°.
- **Neither E3 nor E4 explains the jump from `dagger_a1`.** With both
  removed the student reaches 64–66% in rounds 8–10, against 19–25% for
  `dagger_a1` in the same rounds. That gain lies in spatial softmax, no
  shift, Oliver's depth input with GroupNorm + SiLU, and leaving no-frame
  steps out of training (changes 1–7). `dagger_e2a` (spatial softmax and
  no shift) was at 7% in round 2 against 35% here, which points to
  changes 3–7 for the early climb; it stopped too early to say anything
  about later rounds.

**Leave out spatial softmax too** (`dagger_c1_noE4_noE3_stack`):
`dagger_c1_noE4_noE3` with `--arch stack_pub` (`PublishedStyleStackNet`:
the stack's flatten CNN, all four convs at stride 2, with changes 3–7:
Oliver's depth input, GroupNorm + SiLU, SiLU heads, hold until the first
frame). Code `58bd4a5` plus that arch (patch and files in the run's
`code/`), 17:11–18:41. Paired with `dagger_c1_noE4_noE3` (stack minus
spatial):

| Round | `dagger_a1` | Spatial (no E3/E4) | Stack (no E3/E4) | Only spatial / only stack | p | Loss difference [95%] |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 / 0 | 1 | +1.83 [+0.73, +2.90] |
| 1 | 1 | 6 | 0 | 6 / 0 | 0.031 | +0.82 [−0.56, +2.27] |
| 2 | 5 | 35 | 2 | 33 / 0 | < 0.001 | +5.44 [+3.83, +6.97] |
| 3 | 19 | 29 | 6 | 25 / 2 | < 0.001 | +4.81 [+3.29, +6.35] |
| 4 | 15 | 46 | 9 | 38 / 1 | < 0.001 | +6.29 [+4.80, +7.78] |
| 5 | 16 | 35 | 12 | 26 / 3 | < 0.001 | +4.96 [+3.30, +6.65] |
| 6 | 20 | 43 | 15 | 34 / 6 | < 0.001 | +4.65 [+3.12, +6.17] |
| 7 | 16 | 53 | 14 | 43 / 4 | < 0.001 | +5.44 [+3.79, +7.09] |
| 8 | 19 | 65 | 21 | 46 / 2 | < 0.001 | +5.81 [+4.28, +7.32] |
| 9 | 21 | 66 | 20 | 48 / 2 | < 0.001 | +6.69 [+5.11, +8.23] |
| 10 | 25 | 64 | 23 | 44 / 3 | < 0.001 | +6.19 [+4.54, +7.81] |

- **Spatial softmax is the main winner.** Without it the student stays at
  `dagger_a1`'s level: rounds 6–10 average 19% (`dagger_a1` 20%,
  spatial 58%), and every round from 2 on is resolved (p < 0.001, which
  survives Holm). These gaps are far larger than any plausible spread
  between runs with the same config.
- **It is also what fixed rotation.** Median rotation error at contact
  over rounds 6–10: 15.4° for the stack, 14.5° for `dagger_a1`, 5.9° for
  spatial. Without spatial softmax, 18–22 contacts per round fail on
  rotation, against 7–10.
- **Changes 3–7 do nothing on their own** (stack with them ≈ `dagger_a1`),
  **but they help spatial softmax.** `dagger_e2a` is the spatial run
  without changes 3–7 (otherwise the same config; it also trained
  channels-last, which changes only rounding). Paired with the spatial
  run: rounds 0–2 at 0, 0, 7 against 0, 6, 35 (round 2: 31 vs 3
  discordant seeds, p < 0.001; loss +3.89 [+2.32, +5.48]). It stopped at
  round 2, so whether they also raise the final level is not known.
- **Not tested:** the shift with spatial softmax (`dagger_a1_noshift`,
  without spatial softmax, showed nothing by round 3), and which of
  changes 3–7 helps spatial softmax.

#### Final comparison: plan, fixed before any evaluation seed was touched (2026-12-01)

The user gave the go-ahead for one look per method at evaluation seeds,
after every method is fixed. Everything below was written before the
evaluation ran.

**Configurations.** The changes are lettered as in the user's plan:
(a) spatial softmax, (b) no shift, (c) Oliver's depth input,
(d) GroupNorm + SiLU, (e) hold until the first frame with no-frame steps
out of the loss, (f) E3, (g) E4. Each step of the chain drops changes
from the one above it:

| # | Method | Changes kept | Rounds | Selected | Val 0–99 | SHA-256 (first 16) |
|---|---|---|---|---|---|---|
| 1 | `dagger_c1` | (a)–(g) | 15 | `results/student/dagger_c1/ckpt_round13.pt` | 71 | `37df3c03e48de876` |
| 2 | `dagger_c1_noE4` | (a)–(f) | 15 | `results/student/dagger_c1_noE4/ckpt_round15.pt` | 75 | `ba441ba717627075` |
| 3 | `dagger_c1_noE4_noE3` | (a)–(e) | 15 | `results/student/dagger_c1_noE4_noE3/ckpt_round15.pt` | 70 | `115f3195e476cfbe` |
| 4 | `dagger_c1_noE4_noE3_stack` | (b)–(e) | 15 | `results/student/dagger_c1_noE4_noE3_stack/ckpt_round13.pt` | 25 | `abe161aa15340504` |
| 5 | `dagger_a1` | none | 15 | `results/student/dagger_a1/ckpt_round15.pt` | 33 | `fd4fea97453f6577` |
| 6 | Oliver's published student | own method | n/a | `models/policies/student.pt` | n/a | `acc1952951026802` |

- **Round selection.** Each run's round is the one with the highest
  success on validation seeds 0–99, with ties broken by the lower mean
  loss. This is the rule used for `dagger_c1`; it reproduces the earlier
  picks of `dagger_c1` round 13 and `dagger_a1` round 15.
- **Resumed runs.** Runs 2–4 stopped at round 10 and were resumed to
  round 15 with `--resume-from 10`. The resume loads `ckpt_round10.pt`
  and rebuilds the capped dataset by re-collecting the rounds the cap kept
  (0, 8, 9, 10), with the same seeds and driver checkpoints. Every
  re-collected round matched its recorded episode count and
  `rollout_success` exactly. Fit already starts a fresh Adam each round,
  so the resume differs from an uninterrupted run only in the unseeded
  aux-mask draws.
- **Full SHA-256 values** are written to the evaluation's `config.json`
  when it starts.

**Seeds.** Evaluation split, seeds 2000–2399 (400 seeds), from
`trial_rngs`.
- **Untouched before this run.** No row in `results/` (62 jsonl files,
  169,116 rows, plus the CSV and JSON files) has an evaluation seed in
  that range.
- **Earlier uses of the evaluation split.** On every branch, the only
  code that used it is the perception study, on seeds 1000–1171. That
  includes Oliver's published student's first evaluation.
- **Other 2000–2399 numbers.** The seeds 2000–2399 that appear elsewhere
  belong to Oliver's training datasets and teacher bank. Those use the
  training split (`train_rngs`), a different stream.
- **Second look for Oliver's student.** This is its second evaluation,
  on fresh seeds, with its method unchanged.

**Run.** Every method runs once on the same frozen scenarios. The script
refuses to write into an existing output folder. The command:

```
.venv/bin/python scripts/final_eval_e2e.py \
  --method dagger_c1=results/student/dagger_c1/ckpt_round13.pt \
  --method dagger_c1_noE4=results/student/dagger_c1_noE4/ckpt_round15.pt \
  --method dagger_c1_noE4_noE3=results/student/dagger_c1_noE4_noE3/ckpt_round15.pt \
  --method dagger_c1_noE4_noE3_stack=results/student/dagger_c1_noE4_noE3_stack/ckpt_round13.pt \
  --method dagger_a1=results/student/dagger_a1/ckpt_round15.pt \
  --published published_student=models/policies/student.pt
```

A dry run of this script on validation seeds 100–102 reproduced the
stored check rows of `dagger_c1` and the published student exactly. The
result will not be used to change any method.

**Metrics.** These come from the simulator's ground truth, per method,
on both validation seeds 100–299 (the checks) and evaluation seeds
2000–2399:
- success, contact without collision, collision and timeout, each with a
  Wilson 95% interval;
- mean loss (`dap.scoring.dap_loss`) with a 95% percentile-bootstrap
  interval (10,000 resamples);
- median rotation error at contact.

**Tests.** There are five pre-specified paired comparisons: the chain
steps 1→2, 2→3, 3→4 and 4→5, and `dagger_c1` against Oliver's student.
Each gets two tests:
- an exact McNemar test on success;
- a two-sided paired bootstrap on loss (10,000 resamples over seeds).

Each family of five p-values is Holm-corrected, at α = 0.05.
`scripts/compare_final_e2e.py val|eval` prints all of these.

**Caveats, to restate with the results.**
- The chain is cumulative, not leave-one-out.
- Step 4→5 bundles (b), (c), (d) and (e), so it cannot tell them apart.
- There is one run per configuration, and weight initialisation is
  unseeded. The spread between two runs with the same configuration is
  unknown.
- The round was chosen on seeds 0–99. Seeds 100–299 are a check, not an
  evaluation.
- Oliver's student has its own teacher and training data, so comparing
  it with `dagger_c1` compares whole methods, not single changes.

#### Final comparison: the checks on validation seeds 100–299

This table was recorded before the evaluation ran. The rows for runs 2–4
are new checks, from `results/student_check/<run>_ckpt_round<k>`; the
other three reuse the existing checks.
- **Success, contact, collision, timeout:** percentages with Wilson 95%
  intervals.
- **Contact:** contact without collision, whether or not it succeeded.
- **Loss:** mean with a 95% bootstrap interval.
- **Rotation error:** median at contact.

| Method | Success | Contact | Collision | Timeout | Loss | Rot err |
|---|---|---|---|---|---|---|
| 1 `dagger_c1` | 72.0 [65.4, 77.8] | 77.0 [70.7, 82.3] | 10.0 [6.6, 14.9] | 13.0 [9.0, 18.4] | 4.86 [4.06, 5.71] | 4.0° |
| 2 `dagger_c1_noE4` | 71.5 [64.9, 77.3] | 79.0 [72.8, 84.1] | 9.0 [5.8, 13.8] | 12.0 [8.2, 17.2] | 4.66 [3.87, 5.51] | 4.6° |
| 3 `dagger_c1_noE4_noE3` | 74.0 [67.5, 79.6] | 81.5 [75.5, 86.3] | 14.0 [9.9, 19.5] | 4.5 [2.4, 8.3] | 5.14 [4.26, 6.07] | 4.8° |
| 4 `dagger_c1_noE4_noE3_stack` | 25.0 [19.5, 31.4] | 51.0 [44.1, 57.8] | 34.5 [28.3, 41.3] | 14.5 [10.3, 20.0] | 11.41 [10.47, 12.35] | 15.4° |
| 5 `dagger_a1` | 37.0 [30.6, 43.9] | 64.0 [57.1, 70.3] | 23.5 [18.2, 29.8] | 12.5 [8.6, 17.8] | 9.27 [8.35, 10.22] | 12.2° |
| 6 Oliver's student | 67.0 [60.2, 73.1] | 81.5 [75.5, 86.3] | 15.5 [11.1, 21.2] | 3.0 [1.4, 6.4] | 6.00 [5.14, 6.95] | 7.3° |

The paired comparisons below are first minus second. Holm correction is
across the five comparisons, separately for success and for loss.

| Comparison | Only first / only second | Success diff | McNemar p (Holm) | Loss diff [95%] | Bootstrap p (Holm) |
|---|---|---|---|---|---|
| 1 vs 2 (E4) | 19 / 18 | +0.5 pts | 1 (1) | +0.20 [−0.48, +0.87] | 0.56 (0.56) |
| 2 vs 3 (E3) | 13 / 18 | −2.5 pts | 0.47 (0.95) | −0.48 [−1.18, +0.22] | 0.18 (0.36) |
| 3 vs 4 (spatial softmax) | 99 / 1 | +49.0 pts | 1.6e-28 (8e-28) | −6.27 [−7.27, −5.27] | 0.0002 (0.001) |
| 4 vs 5 ((b)–(e) bundled) | 16 / 40 | −12.0 pts | 0.0018 (0.0074) | +2.15 [+1.08, +3.19] | 0.0002 (0.001) |
| 1 vs 6 (Oliver's) | 27 / 17 | +5.0 pts | 0.17 (0.52) | −1.14 [−1.96, −0.32] | 0.0078 (0.023) |

- **Spatial softmax is the one resolved gain in the chain.** It is worth
  49 points on this check, with 99 seeds won against 1 lost.
- **E3 and E4 do not show at the final round.** Both differences are
  within 3 points and unresolved.
- **Step 4 → 5 goes the other way.** With (b)–(e) and without spatial
  softmax, success is 12 points below `dagger_a1`'s, after Holm
  correction. On the stack, (b)–(e) together hurt on this check, or
  `dagger_a1`'s round 15 is a lucky pick. With one run per configuration,
  these cannot be told apart.
- **`dagger_c1` against Oliver's student:** the success difference is
  not resolved. The lower loss is, after Holm (p = 0.023).

#### Final comparison: evaluation seeds 2000–2399 (one look, 2026-12-01)

The run followed the plan above exactly.
- **Run:** `results/final_eval/e2e_2000_2399/`, started 22:29:33.
- **Trials:** 2,400 (400 seeds × 6 methods), with no error outcomes.
- **Checkpoints:** the SHA-256 values in `config.json` are the ones fixed
  above.
- **Oliver's student:** this is its second evaluation, on fresh seeds,
  with its method unchanged.
- **No changes from this result:** no method was changed because of it,
  and none will be.

The table uses the same columns as the 100–299 table.

| Method | Success | Contact | Collision | Timeout | Loss | Rot err |
|---|---|---|---|---|---|---|
| 1 `dagger_c1` | 70.5 [65.9, 74.8] | 76.8 [72.4, 80.6] | 9.5 [7.0, 12.8] | 13.8 [10.7, 17.5] | 4.90 [4.33, 5.50] | 4.3° |
| 2 `dagger_c1_noE4` | 71.2 [66.6, 75.5] | 76.0 [71.6, 79.9] | 10.0 [7.4, 13.3] | 14.0 [10.9, 17.7] | 4.90 [4.31, 5.51] | 4.8° |
| 3 `dagger_c1_noE4_noE3` | 72.5 [67.9, 76.6] | 81.2 [77.1, 84.8] | 9.2 [6.8, 12.5] | 9.5 [7.0, 12.8] | 4.76 [4.21, 5.33] | 5.6° |
| 4 `dagger_c1_noE4_noE3_stack` | 28.0 [23.8, 32.6] | 50.5 [45.6, 55.4] | 30.5 [26.2, 35.2] | 19.0 [15.5, 23.1] | 10.74 [10.07, 11.42] | 13.6° |
| 5 `dagger_a1` | 33.0 [28.6, 37.8] | 50.5 [45.6, 55.4] | 28.2 [24.1, 32.9] | 21.2 [17.5, 25.5] | 10.13 [9.44, 10.82] | 11.9° |
| 6 Oliver's student | 70.8 [66.1, 75.0] | 81.2 [77.1, 84.8] | 13.5 [10.5, 17.2] | 5.2 [3.5, 7.9] | 5.55 [4.94, 6.19] | 6.9° |

| Comparison | Only first / only second | Success diff | McNemar p (Holm) | Loss diff [95%] | Bootstrap p (Holm) |
|---|---|---|---|---|---|
| 1 vs 2 (E4) | 44 / 47 | −0.8 pts | 0.83 (1) | −0.00 [−0.55, +0.53] | 1 (1) |
| 2 vs 3 (E3) | 36 / 41 | −1.2 pts | 0.65 (1) | +0.14 [−0.39, +0.66] | 0.61 (1) |
| 3 vs 4 (spatial softmax) | 183 / 5 | +44.5 pts | 9.7e-48 (4.9e-47) | −5.98 [−6.67, −5.28] | 0.0002 (0.001) |
| 4 vs 5 ((b)–(e) bundled) | 47 / 67 | −5.0 pts | 0.075 (0.30) | +0.61 [−0.10, +1.33] | 0.099 (0.30) |
| 1 vs 6 (Oliver's) | 42 / 43 | −0.2 pts | 1 (1) | −0.65 [−1.27, −0.03] | 0.039 (0.16) |

**What the evaluation shows.**
- **Spatial softmax is the change that matters.** It is worth 44.5
  points, with 183 seeds won against 5 lost, and it cuts the loss by
  6.0. This replicates the check.
- **E3 and E4 add nothing measurable to the final student.** Both
  differences are within 1.2 points, and the intervals on loss sit
  around zero. Their effect seen earlier was on how fast training
  climbs (rounds 1–6), not on where it ends.
- **The check's step 4 → 5 result did not replicate.** On the check,
  the stack with (b)–(e) was 12 points below `dagger_a1`, resolved. Here
  it is 5 points below and unresolved (Holm p = 0.30). The check's gap
  was partly noise or round-selection luck. Without spatial softmax,
  (b)–(e) are indistinguishable from the original stack.
- **`dagger_c1` and Oliver's student tie on success:** 70.5% against
  70.8%, with 42 seeds won and 43 lost. `dagger_c1`'s loss is 0.65
  lower (uncorrected p = 0.039), but that does not survive Holm
  (p = 0.16). The check's resolved loss advantage did not replicate at
  the corrected level.
- **The two fail differently.** This is descriptive and was not
  pre-specified, so it is not a test. `dagger_c1` times out more (13.8%
  against 5.2%) and collides less (9.5% against 13.5%). Its median
  rotation error at contact is lower (4.3° against 6.9°).
- **The check held up.** Each method's evaluation success is within 4
  points of its 100–299 check.
- **Oliver's student across its runs** (all on the nominal preset):

  | Run | Seeds | n | Success |
  |---|---|---|---|
  | This check | validation 100–299 | 200 | 67.0% |
  | This evaluation | evaluation 2000–2399 | 400 | 70.8% |
  | First evaluation | evaluation 1000–1171 | 172 | 66.3% (114/172) |

  The first evaluation's figure is from
  `docs/perception_results/rates.csv`.

**Caveats.**
- The chain is cumulative, not leave-one-out. Each step measures a
  change given the changes still in place. Spatial softmax's 44.5 points
  are measured with (b)–(e) present, and E3's and E4's null results are
  measured with spatial softmax present.
- Step 4 → 5 bundles (b), (c), (d) and (e), so it cannot tell them
  apart. Section 7i's earlier `dagger_e2a` probe suggests they speed up
  spatial softmax's early rounds. That was never tested at the final
  round.
- There is one run per configuration, and weight initialisation is
  unseeded. A null result between two configurations does not rule out a
  difference smaller than the spread between seeds of the same
  configuration, which is unknown.
- Rounds were chosen on seeds 0–99. The checks on 100–299 are not
  evaluations. This table is the only evaluation of runs 1–5, and the
  second of Oliver's student.
- Oliver's student has its own teacher and training data, so 1 vs 6
  compares whole methods.

#### After the evaluation: sample efficiency (2026-12-01, validation seeds only)

The user asked for sample efficiency to be compared. For runs 1–3, the
rounds that first reach the published student's training budgets were
fixed from `rounds.jsonl` before anything was run:
- round 3 for its 118,878 labelled steps;
- round 6 for its 4.07M samples seen;
- round 10 for its 25,426 gradient steps.

Those nine checkpoints were checked on validation seeds 100–299 and
paired with its check rows there. No evaluation seed was touched, and no
method was changed.
- **At its data budget** every run is far behind: 32.5–45.5% against
  67%, all resolved after Holm across the nine.
- **At its samples seen** runs 1 and 2 are level with it.
- **At its gradient steps** all three runs are level with it.

Tables and caveats are in `docs/depth_students.md` section 6a.

## References (new here; others in `docs/phase2_plan.md` and `docs/teacher_design.md`)

- Chen, Zhou, Koltun, Krähenbühl. Learning by cheating. CoRL 2019, arXiv:1912.12294; code dotchen/LearningByCheating, release-0.9.6.
- Agarwal, Kumar, Malik, Pathak. Legged locomotion in challenging terrains using egocentric vision. CoRL 2022, arXiv:2211.07638.
- Kumar, Fu, Pathak, Malik. RMA: Rapid motor adaptation for legged robots. RSS 2021, arXiv:2107.04034.
- Zhuang et al. Robot parkour learning. CoRL 2023, arXiv:2309.05665; code ZiwenZhuang/parkour.
- Cheng, Shi, Agarwal, Pathak. Extreme parkour with legged robots. arXiv:2309.14341; code chengxuxin/extreme-parkour.
- Codevilla, Santana, López, Gaidon. Exploring the limitations of behavior cloning for autonomous driving. ICCV 2019, arXiv:1904.08980.
- Wen, Lin, Darrell, Jayaraman, Gao. Fighting copycat agents in behavioral cloning from observation histories. NeurIPS 2020, arXiv:2010.14876.
- Yarats, Fergus, Lazaric, Pinto. Mastering visual continuous control: improved data-augmented reinforcement learning (DrQ-v2). arXiv:2107.09645.

Added for section 7 on 2026-11-30.
- **Read in the paper's text:** Dosovitskiy et al.; Chi et al.; Carion et
  al.; Radford et al.; Jaegle et al.; Jaderberg et al. (partly from a
  summary of the text); Zhao et al.; Yang et al.; Brohan et al.
- **Checked at abstract level only:** the rest.

- Dosovitskiy et al. An image is worth 16x16 words: transformers for image recognition at scale. ICLR 2021, arXiv:2010.11929.
- Chi et al. Diffusion policy: visuomotor policy learning via action diffusion. RSS 2023 / IJRR, arXiv:2303.04137 (section 5.4, Table 5 of the IJRR version).
- Carion et al. End-to-end object detection with transformers (DETR). arXiv:2005.12872.
- Radford et al. Learning transferable visual models from natural language supervision (CLIP). arXiv:2103.00020 (section 2.4).
- Jaegle et al. Perceiver: general perception with iterative attention. arXiv:2103.03206.
- Jaderberg, Simonyan, Zisserman, Kavukcuoglu. Spatial transformer networks. NeurIPS 2015, arXiv:1506.02025.
- Zhao, Kumar, Levine, Finn. Learning fine-grained bimanual manipulation with low-cost hardware (ACT). arXiv:2304.13705.
- Yang, Zhang, Hansen, Xu, Wang. Learning vision-guided quadrupedal locomotion end-to-end with cross-modal transformers. ICLR 2022, arXiv:2107.03996.
- Brohan et al. RT-1: robotics transformer for real-world control at scale. arXiv:2212.06817 (Table 13, section 5.1).
- Ryoo, Piergiovanni, Arnab, Dehghani, Angelova. TokenLearner: what can 8 learned tokens do for images and videos? NeurIPS 2021, arXiv:2106.11297.
- Levine, Finn, Darrell, Abbeel. End-to-end training of deep visuomotor policies. JMLR 17(39), 2016, arXiv:1504.00702.
- Mandlekar et al. What matters in learning from offline human demonstrations for robot manipulation (robomimic). CoRL 2021, arXiv:2108.03298.
- Laskey, Lee, Fox, Dragan, Goldberg. DART: noise injection for robust imitation learning. CoRL 2017, arXiv:1703.09327.
- de Haan, Jayaraman, Levine. Causal confusion in imitation learning. NeurIPS 2019, arXiv:1905.11979.
- Tsagkas, Sochopoulos, Danier, Vijayakumar, Kouris, Mac Aodha, Lu. Attentive feature aggregation or: how policies learn to stop worrying about robustness and attend to task-relevant visual cues. arXiv:2511.10762.
- Tsagkas, Sochopoulos, Danier, Lu, Mac Aodha. The temporal trap: entanglement in pre-trained visual representations for visuomotor policy learning. arXiv:2502.03270.
