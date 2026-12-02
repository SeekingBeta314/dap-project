# Two depth students: methods, ablations and a paired comparison

This document describes the two learned depth controllers in this
repository and compares them on the same seeds with the same statistics.
- **Oliver's published student** (`dap/student.py`,
  `models/policies/student.pt`) estimates the partner palm's pose from
  depth. A frozen teacher actor turns that estimate into an action.
- **Samuel's end-to-end student** (`dap/e2e_student.py`) maps depth
  straight to joint velocities. It is trained by DAgger, and its
  ablation chain is below.

Section 7i of `docs/e2e_student_design.md` is the day-by-day record. The
published student's own record is
`docs/perception_results/training/student/README.md`. This document
collects both and adds nothing that is not in those records or in the
trial files named here.

Labels, as in `docs/setup.md`:
- **E:** measured here.
- **Ours:** a design choice.

Every number below comes from the simulator's ground-truth log (`dap/scoring.py`).

## 1. Summary

All six methods were evaluated once, on the same 400 fresh evaluation
seeds (2000–2399) and the same frozen scenarios. The plan was written
down before the run (section 7 below).
- **Spatial softmax is the change that matters** in the end-to-end
  student. Removing it costs 44.5 points of success: 183 seeds won
  against 5 lost, Holm p < 0.001.
- **The other changes do not measurably raise the final student.** E3
  and E4 make no measurable difference at the final round. Changes
  (b)–(e) cannot be told apart from the original stack once spatial
  softmax is gone.
- **The best end-to-end students and the published student tie on
  success.** `dagger_c1` reached 70.5% and Oliver's student 70.8%, with
  42 seeds won against 43 lost.
- **The end-to-end students have a somewhat lower loss** (0.65–0.78
  lower). This is not resolved in the pre-specified comparison
  (`dagger_c1`, Holm p = 0.16). It is resolved for one run
  (`dagger_c1_noE4_noE3`) in the exploratory all-pairs table.
- **The two methods fail differently.** The end-to-end students time out
  more. The published student collides more, and its median rotation
  error at contact is larger.

## 2. What both students share

- **Task and scoring** (`docs/setup.md` sections 1a–1b):
  - A trial ends at the first front-side palm contact, or at the first
    collision.
  - Success is a contact with rotation error ≤ 15°.
  - Loss is `dap.scoring.dap_loss`. It is tiered by outcome, so any
    contact beats any timeout, and any timeout beats any collision.
- **Inputs:** the robot's 31 proprioceptive values and the last three
  delivered head-camera depth frames.
  - Frames are 212 × 120 with D435-style noise and one frame of latency.
  - The camera runs at 30 fps and the policy at 20 Hz.
  - Neither student sees privileged state at test time.
- **Output:** seven bounded joint velocities at 20 Hz.
- **Supervision:** a frozen privileged teacher, labelled with the
  partner state at the capture time of the newest frame.
- **Seeds:** three disjoint splits (`docs/setup.md` section 9).
  - Training uses tagged training streams or banks.
  - Every choice made by looking at results uses validation seeds.
  - Reported results use evaluation seeds, from 1000 up.
  - The splits are separate RNG streams, so the same number in two
    splits names different scenarios.

## 3. Oliver's method: the published pose-bottleneck student

This summarizes `docs/perception_results/training/student/README.md`
and `docs/perception_pipeline.md`.

**Pipeline.**
- **Input:**
  - Each 2 × 2 image block is reduced to its nearest valid depth.
  - Holes (no return) are set to the 3 m far plane.
  - Depth is normalized as (d − 1.5) / 0.75.
  - Proprioception is normalized.
- **Pose estimate:** the network estimates the partner palm's position,
  velocity, normal and finger axis at the newest frame's capture time.
  The two axes are orthogonalized.
- **Action:** a frozen copy of the published teacher's actor
  (`models/policies/teacher`) turns the estimate and the robot's own
  state into the action.
- **Hold:** the student outputs zero until the first frame arrives.

**Released architecture** (the "spatial" one):
- An image heatmap locates the palm, and camera calibration converts the
  image location and depth into a world position.
- The head reads a 20 × 20 pooled-pixel patch centred on the palm, plus
  full-image context.
- The finger axis and its sign are learned separately, with a binary loss
  on the sign.
- Every convolution is followed by GroupNorm and SiLU.
- No random shift; the proprioception input to the pose head is hidden on
  35% of fitting samples.
- 184,988 trainable parameters, plus the 81,927-parameter frozen actor.

**Loss.**
- An action term: the frozen actor runs on the estimated partner state
  and on the true one, and the loss is the mean squared difference
  between the two actions.
- A pose term: a smooth L1 error on the standardized partner state.
- A Gaussian heatmap loss and the finger-sign loss.

**Training data:** five corpora, all from nominal training seeds. The
final spatial fit used corpora 1–3 and 5, 118,878 labelled steps.

| Rollout policy | Episodes | Labelled steps |
|---|---:|---:|
| 1. Privileged servo expert | 2,304 | 49,537 |
| 2. Earlier IK-goal depth policy | 768 | 15,565 |
| 3. Provisional depth student | 1,536 | 36,418 |
| 4. Global student after its first round | 1,152 | 23,747 |
| 5. First spatial student (its own on-policy round) | 768 | 17,358 |

- **Rounds:** the released model is the spatial student after one
  on-policy round of its own. The corpora of the earlier students
  (3 and 4) gave it more off-expert states.
- **Fits:** 26 epochs at batch 160, lr 6.5e-4. Then, after its own round,
  12 epochs at lr 2.5e-4.

**Selection.**
- Five candidates were scored on nominal validation seeds 300–363 (64
  seeds): three of the "global" architecture and two spatial. The best of
  each architecture was picked.
- The two winners were compared on fresh validation seeds 400–463. The
  spatial model won with 47/64 aligned contacts, against 24/64.

**Earlier evaluation.** The perception study ran evaluation seeds
1000–1171, n = 172 per preset (`docs/perception_results/rates.csv`):
- nominal: 114/172 = 66.3% [58.9, 72.9];
- wide: 93/172 = 54.1%.

The evaluation in section 7 is its second, on fresh seeds, with the
model unchanged.

## 4. Samuel's method: the end-to-end DAgger student

This summarizes `docs/e2e_student_design.md` sections 0–3, 5d and 7e–7g.

**Algorithm:** DAgger with an aggregated, capped dataset (Ours).
- **Round 0:** the teacher drives about 30k steps on training-bank
  scenarios (`banks/train_nominal_20000.pkl`). Every step is stored with
  the teacher's action as its label.
- **Rounds 1–15:** the student drives deterministically for 30k steps
  per round, with no β-mixing. The frozen teacher labels every visited
  state.
- **Refit:** after each round the student is refitted on the whole
  dataset, continuing from its weights: 5 epochs, batch 256, Adam with
  lr 3e-4, a fresh optimizer each round, on MPS.
- **Cap:** the dataset holds at most 150k steps. Past the cap, the
  oldest student round is dropped and round 0 is kept.
- **Total:** about 480k steps collected over the run.

**Loss:**
- an action term: MSE to the teacher's clipped action;
- an auxiliary pose head with weight 1.

**Teacher:** our own, `results/teacher/dagger_15/ckpt_dagger13`, not the
published teacher. Paired on validation seeds 1000–1399 (n = 400,
`results/student_compare`, **E**), the two teachers are
indistinguishable:

| Teacher | Success |
|---|---|
| Ours | 93.5% |
| Published | 94.0% |

Discordant seeds were 13 against 15 (McNemar p = 0.85). The loss
difference was −0.02 [−0.34, +0.29].

**Selection rule:** each round is scored on validation seeds 0–99. The
run's checkpoint is the round with the highest success, with ties broken
by the lower mean loss.

**The base configuration (`dagger_a1`):**
- a frame-stack CNN: 3→32 (5×5), 32→64, 64→64, 64→64 (3×3), all at
  stride 2, with ReLU, flattened;
- then the 31 proprioceptive values and an MLP 256-256 to 7 tanh outputs;
- the auxiliary head predicts the 15 partner values relative to our palm;
- input depth is divided by z_far, with holes left at 0;
- training images get a random shift of up to (6, 10) px;
- the student acts on blank frames;
- 3.85M parameters.

**The seven changes** of the combined run `dagger_c1`, lettered as in
the ablation:

| | Change | From |
|---|---|---|
| (a) | Spatial-softmax keypoints instead of flatten. The last two convs run at stride 1, and each of the 64 channels gives its expected (x, y) and its expected depth in each of the 3 frames. | Levine et al. 2016 (via `docs/e2e_student_design.md` 7e) |
| (b) | No random shift (`--shift 0 0`) | the published student |
| (c) | Oliver's depth input: holes set to 3 m, (d − 1.5)/0.75, at full resolution (not his 2 × 2 pooling); keypoint depths read from it | the published student |
| (d) | GroupNorm(4) + SiLU after every conv, and SiLU in the heads | the published student |
| (e) | Hold still until the first frame, and leave the no-frame steps out of the action loss | the published student |
| (f) | E3: the pose head predicts 12 world-frame partner values, with its proprioception input masked on 35% of samples | the published student |
| (g) | E4: a mixed round 0 of 10k clean teacher steps, 10k DART-noised teacher steps, and 5k steps each driven by `dagger_a1` rounds 1 and 3 | Ours |

With all seven changes the network has 346k parameters.

## 5. How the two methods differ, and what that means for fairness

| | Published student | End-to-end students |
|---|---|---|
| What the network outputs | partner pose; a frozen actor gives the action | the action itself |
| Teacher | published teacher (94.0% on val 1000–1399) | ours (93.5% on the same seeds; tied) |
| On-policy rounds of its own | 1 | 15 |
| Labelled steps collected | about 143k over five corpora (118,878 in the final fit) | about 480k (at most 150k kept) |
| Distinct labelled steps in the final fit | 118,878 | 123,975–125,959 (runs 1–3) |
| Gradient steps, all fits up to the released checkpoint (**E**) | 25,426 | 32,810–37,075 (runs 1–3) |
| Samples seen (epochs × dataset size) | 4.07M | 8.39–9.48M (runs 1–3) |
| Candidates compared at selection | 5 checkpoints, on 64 + 64 seeds | 16 rounds per run, on 100 seeds |
| Selection seeds (validation) | 300–363, then 400–463 | 0–99 |
| Evaluations before this one | one (1000–1171) | none |

What this means for the comparison:
- **Compute favours the end-to-end students.** Their final training sets
  are about the same size, but the end-to-end students collected about
  3–3.4 times as many labelled steps over 13–15 on-policy rounds, against
  one. They also took about 1.3–1.5 times as many gradient steps, which
  with their larger batches (256 against 160) is about 2.1–2.3 times as
  many samples seen. A tie on success is therefore not evidence that the
  end-to-end approach is more data-efficient.

**How the compute rows were counted.** Every fit that leads to the
released checkpoint is counted, with ceil(n / batch) gradient steps per
epoch.
- **Published student:** its `spatial` fit, from scratch (26 epochs on
  101,520 steps, batch 160, 16,510 gradient steps). Then `spatial2`
  (12 epochs on 118,878 steps, 8,916 gradient steps). Source:
  `docs/perception_results/training/student/fits.json.gz`.
- **End-to-end runs:** every round up to the selected one. Round 0 has
  20 epochs and later rounds 5, at batch 256, on each round's dataset
  size. Source: each run's `rounds.jsonl`.
- **Not counted:**
  - teacher training, for both methods;
  - the published pipeline's fits of its other ("global") architecture,
    which lost selection (`pose`, `warm`, `finalwarm`, `round1`,
    `round2`). None of their weights are in the released model. The
    runner-up is archived as `runner_up.pt`;
  - the work in the earlier students whose visits make up its datasets 3
    and 4. The released model never trained on dataset 4 (23,747 steps).
- **Collected steps for the end-to-end runs** are approximate: about 30k
  in round 0 plus 30k per round, about 420k up to `dagger_c1`'s round 13
  and 480k up to round 15.
- **Selection.** Picking the best of 16 rounds on 100 seeds flatters the
  e2e runs' scores on seeds 0–99. It does not affect seeds 100–299 or
  2000–2399, which no choice looked at.
- **Teachers** are tied within noise on paired validation seeds, so they
  are an unlikely explanation for any gap.
- **The comparison is between whole methods.** It shows which pipeline
  does better as built, not which single design choice is responsible.

## 6. The ablation chain

Each configuration drops changes from the one above it. The chain is
cumulative, not leave-one-out.

| # | Run | Changes kept | Selected round | Code |
|---|---|---|---|---|
| 1 | `dagger_c1` | (a)–(g) | 13 | `f187893` + working tree (snapshot in the run's `code/`) |
| 2 | `dagger_c1_noE4` | (a)–(f) | 15 | `58bd4a5`, resumed from round 10 at `4934f50` + resume patch |
| 3 | `dagger_c1_noE4_noE3` | (a)–(e) | 15 | as 2 |
| 4 | `dagger_c1_noE4_noE3_stack` | (b)–(e) | 13 | as 2, plus the `stack_pub` arch |
| 5 | `dagger_a1` | none | 15 | `d3f3914` + working tree |
| 6 | Oliver's published student | own method | n/a | `models/policies/student.pt` |

**The resumes.** Runs 2–4 stopped at round 10 and were resumed to round
15 (`--resume-from 10`). The resume rebuilt the capped dataset by
re-collecting the rounds the cap kept (0, 8, 9 and 10), with the same
seeds and driver checkpoints. Every re-collected round matched its
recorded episode count and rollout success exactly.

**Learning curves.** The table below is success out of 100 on validation
seeds 0–99, by round. These are the seeds the round was chosen on, so the
selected round's number is optimistic. Each run's `val.jsonl` also
records the per-round loss.

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 `dagger_c1` | 9 | 35 | 27 | 37 | 44 | 54 | 58 | 56 | 65 | 59 | 65 | 66 | 71 | **71** | 70 | 70 |
| 2 `dagger_c1_noE4` | 0 | 26 | 29 | 30 | 44 | 57 | 65 | 63 | 67 | 70 | 70 | 73 | 72 | 68 | 66 | **75** |
| 3 `dagger_c1_noE4_noE3` | 0 | 6 | 35 | 29 | 46 | 35 | 43 | 53 | 65 | 66 | 64 | 63 | 67 | 60 | 66 | **70** |
| 4 `dagger_c1_noE4_noE3_stack` | 0 | 0 | 2 | 6 | 9 | 12 | 15 | 14 | 21 | 20 | 23 | 22 | 24 | **25** | 24 | 23 |
| 5 `dagger_a1` | 0 | 1 | 5 | 19 | 15 | 16 | 20 | 16 | 19 | 21 | 25 | 26 | 20 | 23 | 29 | **33** |

Section 7i of `docs/e2e_student_design.md` has the per-round paired
tests of runs 1 vs 2, 2 vs 3 and 3 vs 4.
- **E4 and E3 speed up training.** E4 is clearly ahead in rounds 0–2,
  and E3 in rounds 1, 5 and 6.
- **Neither changes the final level.** Both differences at the final
  round are small and unresolved (section 7).

## 7. Results: the same statistics for every method

**Protocol** (fixed before the evaluation; `docs/e2e_student_design.md`
7i).
- **Same seeds, same scenarios.** Every method ran on the same seeds and
  frozen scenarios. On both seed sets, every method's layout, partner
  speed and meeting time match seed by seed (0 mismatches, **E**).
- **Metrics:** for each method,
  - success, contact without collision, collision and timeout, with
    Wilson 95% intervals;
  - mean loss with a 95% percentile-bootstrap interval (10,000
    resamples);
  - median rotation error at contact.
- **Pre-specified tests:** five paired comparisons, the chain steps
  1→2, 2→3, 3→4 and 4→5, and 1 vs 6.
  - success: exact McNemar;
  - loss: two-sided paired bootstrap over seeds, 10,000 resamples. Its
    p floors at about 0.0002.
  - Each family of five is Holm-corrected.
- **The exploratory table** applies the same tests to all 15 pairs,
  Holm-corrected across the 15.
- **Code:** `scripts/compare_final_e2e.py val|eval` prints every table
  below.

### 7a. Check: validation seeds 100–299 (n = 200 per method)

A check, not an evaluation. Contact means contact without collision,
with or without success; contact, collision and timeout sum to 100%.

| Method | Success | Contact | Collision | Timeout | Loss | Rot err |
|---|---|---|---|---|---|---|
| 1 `dagger_c1` | 72.0 [65.4, 77.8] | 77.0 [70.7, 82.3] | 10.0 [6.6, 14.9] | 13.0 [9.0, 18.4] | 4.86 [4.06, 5.71] | 4.0° |
| 2 `dagger_c1_noE4` | 71.5 [64.9, 77.3] | 79.0 [72.8, 84.1] | 9.0 [5.8, 13.8] | 12.0 [8.2, 17.2] | 4.66 [3.87, 5.51] | 4.6° |
| 3 `dagger_c1_noE4_noE3` | 74.0 [67.5, 79.6] | 81.5 [75.5, 86.3] | 14.0 [9.9, 19.5] | 4.5 [2.4, 8.3] | 5.14 [4.26, 6.07] | 4.8° |
| 4 `dagger_c1_noE4_noE3_stack` | 25.0 [19.5, 31.4] | 51.0 [44.1, 57.8] | 34.5 [28.3, 41.3] | 14.5 [10.3, 20.0] | 11.41 [10.47, 12.35] | 15.4° |
| 5 `dagger_a1` | 37.0 [30.6, 43.9] | 64.0 [57.1, 70.3] | 23.5 [18.2, 29.8] | 12.5 [8.6, 17.8] | 9.27 [8.35, 10.22] | 12.2° |
| 6 Oliver's student | 67.0 [60.2, 73.1] | 81.5 [75.5, 86.3] | 15.5 [11.1, 21.2] | 3.0 [1.4, 6.4] | 6.00 [5.14, 6.95] | 7.3° |
| *our teacher (privileged)* | 93.0 [88.6, 95.8] | 93.5 [89.2, 96.2] | 5.0 [2.7, 9.0] | 1.5 [0.5, 4.3] | 2.11 [1.55, 2.75] | 1.6° |
| *`servo_gt_cam` (true palm, camera timing)* | 83.5 [77.7, 88.0] | 84.0 [78.3, 88.4] | 16.0 [11.6, 21.7] | 0.0 [0.0, 1.9] | 4.86 [3.96, 5.82] | 0.6° |
| *`servo_depth` (classical tracker)* | 14.0 [9.9, 19.5] | 18.5 [13.7, 24.5] | 73.0 [66.5, 78.7] | 8.5 [5.4, 13.2] | 16.36 [15.44, 17.20] | 12.3° |

**Where the rows come from.**
- **Reference rows** (italic): the shared baseline rows of the
  `results/student_check` folders, for context only.
- **Rows 2–4:** new checks, run with the code at `4934f50` plus the
  resume patch.
- **Row 1:** an earlier check, run after the faster pipeline was
  merged.
- **Row 5:** an earlier check, run before that merge. The faster pipeline
  later reproduced this stored check in every field but wall-clock
  timings.
- **Row 6:** run with `check_e2e_student.py`'s config and frozen
  scenarios by a one-off script, which is not in the repository. The
  committed `final_eval_e2e.py` runner reproduced its rows on seeds
  100–102 exactly.
- **Rotation error:** the median at contact. It covers a different
  number of contacts per method.

| Pre-specified comparison | Only first / only second | Success diff | McNemar p (Holm) | Loss diff [95%] | Bootstrap p (Holm) |
|---|---|---|---|---|---|
| 1 vs 2 (E4) | 19 / 18 | +0.5 pts | 1 (1) | +0.20 [−0.48, +0.87] | 0.56 (0.56) |
| 2 vs 3 (E3) | 13 / 18 | −2.5 pts | 0.47 (0.95) | −0.48 [−1.18, +0.22] | 0.18 (0.36) |
| 3 vs 4 (spatial softmax) | 99 / 1 | +49.0 pts | 1.6e-28 (8e-28) | −6.27 [−7.27, −5.27] | 0.0002 (0.001) |
| 4 vs 5 ((b)–(e) bundled) | 16 / 40 | −12.0 pts | 0.0018 (0.0074) | +2.15 [+1.08, +3.19] | 0.0002 (0.001) |
| 1 vs 6 (Oliver's) | 27 / 17 | +5.0 pts | 0.17 (0.52) | −1.14 [−1.96, −0.32] | 0.0078 (0.023) |

Differences are first minus second, and a negative loss difference
favours the first.

### 7b. Evaluation: evaluation seeds 2000–2399 (n = 400 per method, one look)

**Run.**
- Output: `results/final_eval/e2e_2000_2399/`, started 2026-12-01
  22:29:33.
- All six methods ran in one invocation with one code version, on the
  same frozen scenarios.
- 2,400 trials, with no error outcomes.
- The checkpoint SHA-256 values are in its `config.json`, and they match
  the ones fixed beforehand.

**Seeds.** No earlier run had touched seeds 2000–2399 of the evaluation
split. The search covered `results/`, the logs, the docs and every
branch. The only earlier use of the evaluation split is the perception
study's 1000–1171.

| Method | Success | Contact | Collision | Timeout | Loss | Rot err |
|---|---|---|---|---|---|---|
| 1 `dagger_c1` | 70.5 [65.9, 74.8] | 76.8 [72.4, 80.6] | 9.5 [7.0, 12.8] | 13.8 [10.7, 17.5] | 4.90 [4.33, 5.50] | 4.3° |
| 2 `dagger_c1_noE4` | 71.2 [66.6, 75.5] | 76.0 [71.6, 79.9] | 10.0 [7.4, 13.3] | 14.0 [10.9, 17.7] | 4.90 [4.31, 5.51] | 4.8° |
| 3 `dagger_c1_noE4_noE3` | 72.5 [67.9, 76.6] | 81.2 [77.1, 84.8] | 9.2 [6.8, 12.5] | 9.5 [7.0, 12.8] | 4.76 [4.21, 5.33] | 5.6° |
| 4 `dagger_c1_noE4_noE3_stack` | 28.0 [23.8, 32.6] | 50.5 [45.6, 55.4] | 30.5 [26.2, 35.2] | 19.0 [15.5, 23.1] | 10.74 [10.07, 11.42] | 13.6° |
| 5 `dagger_a1` | 33.0 [28.6, 37.8] | 50.5 [45.6, 55.4] | 28.2 [24.1, 32.9] | 21.2 [17.5, 25.5] | 10.13 [9.44, 10.82] | 11.9° |
| 6 Oliver's student | 70.8 [66.1, 75.0] | 81.2 [77.1, 84.8] | 13.5 [10.5, 17.2] | 5.2 [3.5, 7.9] | 5.55 [4.94, 6.19] | 6.9° |

| Pre-specified comparison | Only first / only second | Success diff | McNemar p (Holm) | Loss diff [95%] | Bootstrap p (Holm) |
|---|---|---|---|---|---|
| 1 vs 2 (E4) | 44 / 47 | −0.8 pts | 0.83 (1) | −0.00 [−0.55, +0.53] | 1 (1) |
| 2 vs 3 (E3) | 36 / 41 | −1.2 pts | 0.65 (1) | +0.14 [−0.39, +0.66] | 0.61 (1) |
| 3 vs 4 (spatial softmax) | 183 / 5 | +44.5 pts | 9.7e-48 (4.9e-47) | −5.98 [−6.67, −5.28] | 0.0002 (0.001) |
| 4 vs 5 ((b)–(e) bundled) | 47 / 67 | −5.0 pts | 0.075 (0.30) | +0.61 [−0.10, +1.33] | 0.099 (0.30) |
| 1 vs 6 (Oliver's) | 42 / 43 | −0.2 pts | 1 (1) | −0.65 [−1.27, −0.03] | 0.039 (0.16) |

### 7c. Exploratory: every pair, evaluation seeds 2000–2399

Not pre-specified. This table applies the same tests to every pair,
Holm-corrected across all 15, so that every method gets the same
treatment. A loss p of 0.003 after Holm is the bootstrap's floor of
0.0002 multiplied by 15.

| Comparison | Only first / only second | Success diff | McNemar p (Holm) | Loss diff [95%] | Bootstrap p (Holm) |
|---|---|---|---|---|---|
| 1 vs 2 | 44 / 47 | −0.8 pts | 0.83 (1) | −0.00 [−0.55, +0.53] | 1 (1) |
| 1 vs 3 | 28 / 36 | −2.0 pts | 0.38 (1) | +0.13 [−0.39, +0.65] | 0.62 (1) |
| 1 vs 4 | 182 / 12 | +42.5 pts | 3.6e-40 (3.9e-39) | −5.85 [−6.57, −5.11] | 0.0002 (0.003) |
| 1 vs 5 | 163 / 13 | +37.5 pts | 3.6e-34 (3.6e-33) | −5.23 [−5.97, −4.50] | 0.0002 (0.003) |
| 1 vs 6 | 42 / 43 | −0.2 pts | 1 (1) | −0.65 [−1.27, −0.03] | 0.039 (0.2) |
| 2 vs 3 | 36 / 41 | −1.2 pts | 0.65 (1) | +0.14 [−0.39, +0.66] | 0.61 (1) |
| 2 vs 4 | 184 / 11 | +43.2 pts | 1.2e-41 (1.7e-40) | −5.84 [−6.57, −5.10] | 0.0002 (0.003) |
| 2 vs 5 | 168 / 15 | +38.2 pts | 6.6e-34 (5.9e-33) | −5.23 [−5.95, −4.51] | 0.0002 (0.003) |
| 2 vs 6 | 42 / 40 | +0.5 pts | 0.91 (1) | −0.65 [−1.24, −0.07] | 0.028 (0.17) |
| 3 vs 4 | 183 / 5 | +44.5 pts | 9.7e-48 (1.5e-46) | −5.98 [−6.67, −5.28] | 0.0002 (0.003) |
| 3 vs 5 | 164 / 6 | +39.5 pts | 4.3e-41 (5.5e-40) | −5.37 [−6.04, −4.68] | 0.0002 (0.003) |
| 3 vs 6 | 39 / 32 | +1.8 pts | 0.48 (1) | −0.78 [−1.35, −0.23] | 0.0044 (0.031) |
| 4 vs 5 | 47 / 67 | −5.0 pts | 0.075 (0.52) | +0.61 [−0.10, +1.33] | 0.099 (0.4) |
| 4 vs 6 | 12 / 183 | −42.8 pts | 1.9e-40 (2.3e-39) | +5.20 [+4.46, +5.92] | 0.0002 (0.003) |
| 5 vs 6 | 19 / 170 | −37.8 pts | 1.7e-31 (1.3e-30) | +4.59 [+3.84, +5.34] | 0.0002 (0.003) |

The same table on validation seeds 100–299 is printed by
`compare_final_e2e.py val`.
- **Success:** no end-to-end spatial run (1–3) differs from Oliver's
  student after Holm.
- **Loss:** run 2's lower loss against Oliver's student is resolved after
  Holm (−1.34 [−2.13, −0.55], Holm p = 0.0036), and so is run 1's
  (Holm p = 0.039).
- **The 4 vs 5 step:** its success difference is resolved there (Holm
  p = 0.013), unlike on the evaluation seeds.

## 8. What we conclude, and what we do not

**Supported by the evaluation (pre-specified, Holm-corrected).**
- **Spatial-softmax keypoints are the change that makes the end-to-end
  student work.** With them it reaches about 70–73% success; without
  them, 28–33%.
- **E3 and E4 do not change the final student.** Both differences are
  within about 1 point of success and 0.15 of loss, with intervals
  around zero. On seeds 0–99 they speed up the early rounds (section 6),
  which is a different claim.
- **The best end-to-end student and the published student succeed
  equally often** (70.5% against 70.8%).

**Not supported.**
- **Changes (b)–(e) without spatial softmax have no resolved effect**
  on the evaluation seeds. On the check they looked harmful, by 12
  points.
- **`dagger_c1`'s lower loss against Oliver's student is not resolved
  after Holm** (p = 0.16). The exploratory table resolves run 3's lower
  loss against Oliver's student (Holm p = 0.031). That comparison was
  not pre-specified, and its success difference is not resolved.

**Descriptive only (no test was pre-specified).** The two methods fail
differently.
- **End-to-end students** (runs 1–3) time out on 9.5–14% of trials and
  collide on 9–10%. Their median rotation error at contact is 4.3–5.6°.
- **Oliver's student** times out on 5.2% and collides on 13.5%. Its
  median rotation error at contact is 6.9°.

**Caveats.**
- **The chain is cumulative, not leave-one-out.** Each step measures a
  change given the changes still in place. Spatial softmax's effect is
  measured with (b)–(e) present, and E3's and E4's with spatial softmax
  present.
- **Step 4 → 5 bundles (b), (c), (d) and (e)**, so it cannot tell them
  apart.
- **The probes are early-round only.** An early probe (`dagger_e2a`,
  spatial softmax without (c)–(e)) suggests (c)–(e) speed up spatial
  softmax's first rounds. It stopped at round 2.
- **One run per configuration, with unseeded weight initialisation.** A
  null result cannot rule out a difference smaller than the spread
  between two runs of the same configuration, which is unknown.
- **Checks are not evaluations.** Rounds were chosen on seeds 0–99, and
  the check on 100–299 informed nothing that was then changed. The
  evaluation is the only one for runs 1–5, and the second for Oliver's
  student. Each method's evaluation success is within 4 points of its
  check.
- **Oliver's student comes from a different pipeline.** It has its own
  teacher, data, compute and selection (section 5), so 1 vs 6 compares
  whole methods.
- **Only the nominal preset was evaluated.** The perception study also
  evaluated the published student on the wide preset (54.1%); the
  end-to-end students have not been run on it.

## 9. Reproduce

All commands run from the repository root with `.venv/bin/python`.

```bash
# train (one configuration; see docs/e2e_student_design.md 7g for each run's flags)
.venv/bin/python scripts/train_e2e_student.py --name dagger_c1_noE4_noE3 --arch spatial_pub \
  --shift 0 0 --no-channels-last --aux-weight 1 --aux-targets relative --aux-mask 0 \
  --warm-steps 30000 --rounds 15 --workers 8 --no-palm-label
# continue a stopped run from its last completed round
.venv/bin/python scripts/train_e2e_student.py ...same flags... --resume-from 10
# check a selected round on validation seeds 100-299
.venv/bin/python scripts/check_e2e_student.py results/student/<run>/ckpt_round<k>.pt --workers 8
# the tables above
.venv/bin/python scripts/compare_final_e2e.py val
.venv/bin/python scripts/compare_final_e2e.py eval
```

The evaluation command is in `docs/e2e_student_design.md` section 7i. It
refuses to write into an existing output folder, so it cannot be
repeated by accident.

## Records

| What | Where |
|---|---|
| Per-run config, rounds, validation rows, checkpoints | `results/student/<run>/` (gitignored) |
| Checks on 100–299 | `results/student_check/<run>_ckpt_round<k>/`, `results/student_check/published_student/` |
| Evaluation on 2000–2399 | `results/final_eval/e2e_2000_2399/` (`config.json` with SHA-256, `trials.jsonl`) |
| Teacher comparison on 1000–1399 | `results/student_compare/dagger_a1_ckpt_round15/` (`scripts/compare_students.py`) |
| Published student's training and first evaluation | `docs/perception_results/` |
