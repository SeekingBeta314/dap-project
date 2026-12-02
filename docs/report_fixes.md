# Report fixes (Overleaf draft)

Record of the edits made to the Overleaf report: 2026-11-19 (sections A
and B), 2026-11-22 (section C) and up to 2026-12-02 (sections D and E). After section C the report compiles with
no errors, undefined references or overfull boxes (only underfull lines in
the bibliography); after sections D and E it compiles with no errors or warnings. Each citation fix was checked against the primary
source (PDF text, the IEEE Xplore abstract, or Crossref metadata).

## A. Citation fixes (applied 2026-11-19)

1. **Kim et al. bib month:** "May 2014" → "Oct. 2014" (Crossref: issued
   2014-10, vol. 30, no. 5, pp. 1049–1065).
2. **"Forgiving gripper" premise removed** (abstract and intro). The cited
   catching papers say the opposite: Salehian et al. write that any small
   imprecision may let the object escape the fingers, and Kim et al. that
   the required hand orientation tremendously limits the possible catching
   configurations. The abstract and intro now say catching is usually
   scored end to end, as a completed catch.
3. **"Three steps"** is now cited to Kim alone. Salehian's abstract
   describes catching as two tasks: precise estimation of the object's
   motion and control of the robot's motion.
4. **Critique of Kim softened:** "Their headline measure is catch success,
   which combines the stages, although they also report trajectory-
   prediction error" (Kim et al. report prediction error per object, Fig. 12).
5. **Fitter & Kuchenbecker:** the unsupported claims ("the human partner
   adapts to the robot", "highlights that alignment and timing matter") are
   replaced with what the paper's abstract (IEEE Xplore) states. It recorded
   seven pairs of people clapping and found their hand motions were well
   described by sinusoids. It programmed a Baxter to clap with a human
   partner, detecting hand impacts with wrist-mounted accelerometers.
6. **Fitter bib:** added "Aug." to the date (conference 26–31 Aug. 2016).
   The venue and Drake URL were already in the draft.

## B. Text updated to the current setup (applied 2026-11-19)

The draft described the old design. These passages were rewritten to match
the code (docs/setup.md):

- **Clasp removed** (abstract, intro, contributions, System, Fig. 1 and 2
  captions, Table I, Fig. 3): rigid flat hands with fixed fingers; a trial
  ends at the first palm touch or collision; success = the palms touch
  antiparallel (orientation within 15°, marked `\todo` as a placeholder).
  "Contact and Clasp" became "Contact and Scoring": touch detected from
  ground-truth geometry, all scores computed from the logged ground truth.
- **Checkpoints removed** everywhere (abstract, contributions, hypothesis,
  System, Pipeline, Trajectory Optimization, Metrics, Table I, Fig. 1, Fig. 4).
- **Velocity matching removed** as a requirement (abstract, contribution 2,
  Pipeline figure, Trajectory Optimization). The Salehian paragraph now says
  relative palm speed at contact is reported as a score.
- **Simulation environment:** randomized layouts, start configurations and
  meeting point with an IK feasibility check; partner path and peak speed
  randomized and executed within the partner iiwa's limits; D435-style head
  camera with depth noise and latency; noisy pose measurements stand in
  until the perception pipeline exists. ("Perturbed by added noise" on the
  partner trajectory was dropped: the path is smooth, the measurements are
  noisy.)
- **Experiments:** paired seeds; partner peak speed 0.15–0.9 m/s drawn per
  scenario; three noise levels × 150 paired seeds; a separate 300-seed run
  for success vs. speed (`\todo` to confirm counts and the replanning rate).
- **Metrics:** success rate with Wilson intervals; position, orientation
  (tilt and finger rotation) and timing error at contact; arm clearance,
  failure type, relative palm speed; McNemar and paired bootstrap.

Not changed: the method's estimation and meeting-point text, the results
and discussion placeholders, the AI acknowledgment, and the undefined
`fig:meeting` / `fig:replan` references.

## C. Rewrite to the perception focus (applied 2026-11-22)

The trajectory planner is no longer the project's focus (`docs/phase2_plan.md`),
so everything after the author block except the AI acknowledgment was
rewritten to the current setup and plan. The same changes went into the
proposal doc.

- **Title:** "... with Motion Planning" → "Angle and Alignment Matching for
  Robotic Hands from Depth Images".
- **Abstract, introduction, contributions:** the arm sees the partner only
  through the head camera; perception is the bottleneck; the hypothesis is
  that a depth policy distilled from a latency-matched privileged teacher
  beats the classical depth pipeline on paired evaluation scenarios, with
  the cost of perception and out-of-distribution results (`wide`) reported
  separately. Planner hypotheses (H1, H2) removed.
- **Related work:** adds Bäuml et al. 2010, Agile Catching (Abeyruwan et al.
  2023), visual servoing (Chaumette & Hutchinson 2006, 2007; Whitney 1969;
  Nakamura & Hanafusa 1986; Wampler 1986), Christen et al. 2019 and 2023,
  GenH2R, and the teacher–student line (Chen et al. 2019; Ross et al. 2011;
  Agarwal et al. 2022; Zhuang et al. 2023; Weihs et al. 2021).
- **System and method:** the camera model; train / validation / evaluation
  seed splits; the methods ladder (new Fig. `fig:methods` placeholder); the
  classical depth baseline (`dap/perception.py`); the teacher and student
  (details left as `\todo`). Meeting-point selection and trajectory
  optimization removed, which also removes the undefined `fig:meeting` and
  `fig:replan` references.
- **Experiments:** presets, metrics, paired tests with Holm's correction,
  and a baseline-check table (Table `tab:check`) with the validation-seed
  numbers from `docs/setup.md` section 1b, labelled as a check, not a
  result. The results table and figures now compare methods instead of
  plan-once vs. replan.
- **Bibliography:** 27 entries. Bibliographic details were checked against
  Crossref (DOIs, volumes, pages, author initials) or the arXiv listings in
  `research_notes/`; Holm 1979 has no DOI and is cited as in
  `docs/setup.md`.

## D. End-to-end student, review and citations (recorded 2026-12-02)

By then the group had cut the bibliography to 11 entries. The spatial
(heatmap) student's text was kept; the end-to-end work was added beside it.
Numbers come from `docs/depth_students.md` and `docs/e2e_student_design.md`
section 7i. After these edits the report is 7 pages.

**End-to-end student added:**
- Preamble: `pgfplots` (compat 1.17).
- Abstract (two sentences), a fourth contribution, an intro sentence, a
  Related Work sentence citing Levine et al. 2016 (JMLR 17(39):1–40,
  checked on the JMLR page), and a clause in the methods overview.
- New subsection "End-to-End Depth Student" (`sec:e2e`): architecture,
  training, the second teacher, and the cumulative ablation (a)–(g); Fig.
  `fig:arch` (TikZ) contrasts the two students.
- "Second evaluation" paragraph in the experimental setup: the six methods,
  once each, on 400 fresh nominal evaluation scenarios (seeds 2000–2399),
  with pre-specified McNemar tests and Holm's correction across five.
- Figure `fig:e2e`: (a) the ablation chain's success with Wilson
  intervals; (b) success against labelled steps (sample efficiency).
- Results paragraphs (the two students tie at 70.5% vs. 70.8%; the spatial
  softmax matters most; the heatmap student needs about 1.8× less labelled
  data), a Discussion paragraph and a Limitations sentence.

**Review fixes (setup a reader needs),** each checked against
`docs/setup.md`:
1. Target orientation spelled out: palm normals antiparallel, fingers
   opposite.
2. The partner's path continues 3–10 cm past the meeting point and then
   stops (setup.md 1a).
3. The learned policies' arm-state inputs listed; none describes the
   partner.
4. Evaluation scenarios: the second evaluation uses a fresh block.
5. The heatmap student's loss now includes its heatmap and finger-sign
   terms.
6. The rotation error is defined (one rotation, covering palm tilt and
   finger direction).
7. Fig. 2 caption: the servo beside the teacher is in the third row.

**Related Work fixes,** checked in the full texts:
- Christen et al. 2023 were described as "distilled from privileged
  experts". They train by reinforcement learning, guided first by a motion
  planner using ground-truth states and then by their own frozen pretrained
  policy (Sec. 4.4). Now said so.
- Dropped the contrast that our partner, "instead", does not adapt to our
  arm. HandoverSim replays recorded DexYCB human motions, which do not
  adapt either. It is replaced by a contrast the sources support: Kim et
  al. track the object with motion capture (OptiTrack, setup.md), our arm
  only through unsegmented head-camera depth.
- "The student is never asked to imitate information it could not have
  seen" contradicted the Method section (the teacher sees without noise or
  occlusion). Now: never asked to react to motion after its newest frame.
- Checked and unchanged: Kim et al. (three-step decomposition, per-cycle
  update, catch success as the headline), Fitter & Kuchenbecker, Learning
  by Cheating (on-policy, DAgger-like supervision, Sec. 1–2), Agarwal et
  al. (RL on scandots, then DAgger to depth, Sec. 2.2), Chaumette &
  Hutchinson, Flash & Hogan, Fischler & Bolles, Drake.

**Bibliography:**
- Christen et al.: pages 9654–9664 added (Crossref).
- Seven references added where the report first defines each method:
  - RealSense D400 Series Datasheet, Doc. 337029-017, rev. 023, Mar. 2026
    (title page; the edition setup.md uses);
  - Wu & He, Group normalization, ECCV 2018, pp. 3–19 (Crossref);
  - Elfwing, Uchibe & Doya, SiLU, Neural Networks 107:3–11, 2018 (Crossref);
  - Wilson 1927 and McNemar 1947 (Crossref);
  - Efron & Tibshirani 1993 (OpenAlex; the DOI record is the 1994 reprint,
    so no DOI);
  - Holm 1979, vol. 6, pp. 65–70 (OpenAlex; no DOI, issue not confirmed, so
    omitted).
- The 18 entries are reordered by first citation, as IEEE style requires.

## E. Figure and table check (2026-12-02)

Every figure and table was checked against the repository records; the
report is still 7 pages.

**Data checked:**
- Fig. 1: held-out nominal seed 1009, where the student touches at 5.1°
  (`docs/perception_results/nominal/trials.jsonl.gz`). "0.45 s before
  contact" is not checked: the script that made `task.pdf` is not in the
  repository.
- Fig. 4: the bars match `docs/perception_results/outcomes.csv`.
- Fig. 5: the points and intervals match `by_speed.csv`.
- Fig. 6: (a) matches `scripts/compare_final_e2e.py eval`; (b) matches
  `scripts/compare_final_e2e.py budget` and `val`.
- Tables I and II match `paired.csv` and `rates.csv`.
- Figs. 2 and 3 agree with the Method section.

**Caption fixes:**
- Fig. 3 implied that only the end-to-end student is trained toward the
  teacher's actions. The heatmap student's main loss term is the same
  action match through the frozen policy. Now: both are trained toward the
  teacher's actions, and the heatmap student is also supervised on the palm.
- Fig. 4 said "a timeout of at most 5 cm is a near miss" without saying
  what is measured. Now: timeouts are split by how close the palms came
  during the trial (`min_palm_dist`, `scripts/analyze_perception.py`), and
  no trial ended in a controller error (the `crash` column is 0).

**Placement, following the IEEE template in the project**
(`conference_101719.pdf`, "Figures and Tables"):
- "Figure captions should be below the figures; table heads should appear
  above the tables." The table captions were briefly moved below the tables
  on request, then restored above them; net, no change.
- "Insert figures and tables after they are cited in the text." Fig. 6's
  source moved below the paragraph that first cites it. It still prints at
  the top of page 7.
- "Fig." is used throughout, as the template asks.

**Not changed:** the template asks for 8-point figure labels. Fig. 5's
labels print at about 4–5 pt and Fig. 4's at about 6–7 pt (matplotlib
figures 8.9 and 10.1 in wide, scaled to the column and to 0.85 of the text
width). Their labels also differ from the text's method names (e.g.
"Classical depth" for servo-depth). The team decided to keep both figures
as they are.

