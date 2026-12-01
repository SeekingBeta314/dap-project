# End-to-end DAgger student (Phase 2, item 7): design and results

Status: approved and built 2026-11-23 (`dap/e2e_student.py`,
`scripts/train_e2e_student.py`, `tests/test_e2e_student.py`); three runs
made and the selected round checked on validation seeds 100–299 (sections
5b–5e). Labels as in `docs/setup.md`:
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

## 6. Decisions for the team

1. **Approve the design:** the capped aggregated DAgger, the frame-stack
   CNN first, MSE to the frozen teacher, and 212×120. *Approved and built
   2026-11-23.*
2. **Approve the run:** the plumbing check passed; up to 15 rounds take
   about 3.1 h. *Approved 2026-11-23.*
3. **Memory:** start with the stack (proposed), or with the GRU given the
   precedents? The stack is cheaper to build. The GRU is likely needed for
   occlusion.

## References (new here; others in `docs/phase2_plan.md` and `docs/teacher_design.md`)

- Chen, Zhou, Koltun, Krähenbühl. Learning by cheating. CoRL 2019, arXiv:1912.12294; code dotchen/LearningByCheating, release-0.9.6.
- Agarwal, Kumar, Malik, Pathak. Legged locomotion in challenging terrains using egocentric vision. CoRL 2022, arXiv:2211.07638.
- Kumar, Fu, Pathak, Malik. RMA: Rapid motor adaptation for legged robots. RSS 2021, arXiv:2107.04034.
- Zhuang et al. Robot parkour learning. CoRL 2023, arXiv:2309.05665; code ZiwenZhuang/parkour.
- Cheng, Shi, Agarwal, Pathak. Extreme parkour with legged robots. arXiv:2309.14341; code chengxuxin/extreme-parkour.
- Codevilla, Santana, López, Gaidon. Exploring the limitations of behavior cloning for autonomous driving. ICCV 2019, arXiv:1904.08980.
- Wen, Lin, Darrell, Jayaraman. Fighting copycat agents in behavioral cloning from observation histories. NeurIPS 2020, arXiv:2010.14876.
- Yarats, Fergus, Lazaric, Pinto. Mastering visual continuous control: improved data-augmented reinforcement learning (DrQ-v2). arXiv:2107.09645.
