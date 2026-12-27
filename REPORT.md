# Code as Policies and Dream-1 on the YAM station

## Threats to validity

Round 2 ran two conditions on the same 10 layouts of each task, T1 to T6, in Isaac Lab-Arena: CaP (the program Claude
Opus 5.5 wrote for the task, on the oracle's perception) and Dream-1. CaP solved 60 of 60 layouts and Dream-1 16 of 60.
A third condition ran later on the same layouts: CaP on the cameras (`cap_vision`), its own programs finding the objects
with SAM 3.1 in the top and wrist cameras' images. It solved 41 of 60. This section lists what limits those numbers,
grouped by the kind of validity each point threatens.

### Construct validity: what the comparison measures

- **CaP's perception is privileged in the oracle condition.** The oracle reads each object's exact position and size
  from the simulator, with no noise. Dream-1 sees only camera images at 320x176 pixels. The oracle's 60 of 60 is an
  upper bound for CaP with real perception, not an estimate of it. The vision condition measures CaP without the
  oracle (41 of 60), but its input is still richer than Dream-1's: the top camera at 1280x720 pixels, segmented whole
  and in a 4 by 4 grid of overlapping tiles, and a camera on each wrist that looks close up before a grasp.
- **CaP's skills are engineered for this scene.** A program only names objects and calls `pick`, `place` and
  `is_inside`. The grip yaw, the grip height, the squeeze, the carry over the bin's front wall and the release point
  are decided inside `cap.motion`, by inverse kinematics on exact state. Some of these were tuned on Isaac probes of
  these very parts before round 2, such as gripping at a third of the part's height and keeping the squeeze from one
  motion to the next. So 60 of 60 measures the generated program and the hand-built primitives together. Dream-1 does
  the whole task, perception and control, with one model.
- **The vision perception is engineered for this scene too.** It asks SAM for "cardboard box" when a phrase has a
  container word, and for "small object" when SAM finds nothing for a kind ("part"). It knows the table's height and
  where the arms stand, and it keeps a mask only if its box could be one of these parts: 2 to 18 cm long and at least
  8 mm tall. Before it measures, CaP folds both arms out of the top camera's view, and before a grasp it looks with a
  wrist camera. These rules were made during development, on other layouts (seed 1). They help the vision condition as
  the motion primitives help both CaP conditions.
- **An attribute reaches CaP as a name.** With the oracle, "the orange fuse" in T3 and "the part closest to the bin" in
  T4 are resolved from object names and exact positions, not seen. T3 tests whether the program picks the right name,
  not whether anything sees the colour. The orange fuse is also the largest of the four, so colour and size go
  together. With the cameras, the phrase is SAM's prompt, so the colour is seen: CaP on the cameras solved 9 of 10
  layouts of T3. In T4 it takes the part closest to the bin among the small objects SAM finds, by their measured
  positions (9 of 10).
- **The two embodiments differ in what they record, not in what they do.** CaP runs on `yam_arena_rec`, the stock
  `yam_arena` embodiment plus a record of the objects' states, which the oracle reads. Its physics, rendering, scoring
  and observations are the stock embodiment's. Dream-1 runs on the stock embodiment, as its client expects. For the
  vision condition, `yam_arena_rec` also renders the cameras at 1280x720 and publishes their frames. The record of the
  objects' states is then read only by an audit that checks each of the cameras' answers for the trial's log. Neither
  the program nor the primitives see it.
- **The vision condition's failure causes come from that audit.** It compares each answer with the exact state, and a
  failed trial is put down to perception when the latest answer about an object the program asked for was wrong. By
  it, 18 of the 19 failed layouts had such an answer. SAM gave the name to another object in all 9 of T5, where it
  swaps the fuses and the batteries and lists parts that are not there. It found nothing by the name, from above or
  close by, in 3 of T1 (the battery) and 3 of T6 (the orange fuse, put in the bin as the spark plug). A part was
  measured more than 2 cm off in 1 of T3 and 1 of T4, and a placed part moved and was not seen again in 1 of T6. The
  other failure of T6 had no wrong answer: the fingers closed on nothing three times on the orange fuse. The 2 cm
  threshold is ours, and a wrong answer shows where a trial went wrong, not that perception alone failed it.
- **The time budget shapes Dream-1's result.** Every Dream-1 failure ended at the step limit, none in a wrong final
  state. The budgets are about 120 s a part, set from Dream-1's round 1 times: 180 s for the one part of T1 to T4,
  360 s for the three of T6 and 480 s for the four of T5. Its round 2 successes took 14 to 113 s for one part (T4's
  median was 88 s). With more time Dream-1 might solve some layouts of T5 and T6, where its partial credit shows
  progress the success rate hides: at best 3 of 4 parts in their containers in T5, and 2 of 3 in T6. CaP's successes
  took 11 to 13 s in T1 to T4, 41 to 42 s in T6 and 49 to 52 s in T5. With the cameras they took longer, as the arms
  fold out of the view and look close up: about 21 s in T2 and T3, 21 to 46 s in T4, 27 to 50 s in T1, 61 to 83 s in
  T6 and 178 s for the one success in T5. Every failure of the vision condition also ended at the step limit: its
  program retried until the time ran out, or it stopped on an object SAM did not find and the robot held still.
- **Partial credit is not comparable across tasks.** In T1 to T4 a failed layout scores 0.5 only when the part is in
  the bin but still moving or still held, and 0 otherwise. In T5 and T6 it scores half the share of the parts in their
  container. The score is read at the end of the trial, so a part that was in the bin and was knocked out counts for
  nothing. With the cameras, the mean task score is 0.14 in T5 and 0.67 in T6, against 1 for the oracle.

### Internal validity: whether the setup explains the difference

- **Round 2's fixes were made after round 1, on the same seed.** The fixes came from round 1's failures on the
  evaluated seed (`--seed 0`):
  - For the scene: the bin moved within both arms' reach, rubber-like friction on every loose part, each part placed
    at its initial pose without a kick at reset, and the round fuses colliding as boxes.
  - For CaP: grips that follow the part's turn, the squeeze kept between motions, a lower grip, and the rest of the
    episode to let parts settle.
  - For Dream-1: a longer budget, and a new request every 16 rows instead of 48.

  Round 2 also turns every part, so its layouts are not round 1's, but each part's shift is the same. Before the batch,
  a pilot ran CaP on three of the evaluated layouts (e0 to e2). The generated programs (`cap_oracle.py`) were not
  touched: they are as Claude wrote them before round 1. The tuning helped both conditions, and CaP's primitives most
  directly. The CaP design kept the evaluated layouts for evaluation only, and these fixes depart from that rule.
- **The vision condition was developed on other layouts, and ran once on the evaluated ones.** Eight pilots of up to
  3 trials per task ran on development layouts (`--seed 1`), never on the evaluated seed. The fixes they led to were
  limited to our code, our measurements and runtime errors: how the arms clear the top camera's view, which masks
  count as a part, the camera frames copied on the simulator's thread, a hand left full after a place out of reach.
  SAM's naming was left as it is: a rule that corrected it was reverted before the batch. The batch ran once on the
  evaluated seed, from a fixed commit (1334d05). Its last fix, how long a close look's view stands in for the top
  camera's, came from the final pilot and ran on Isaac for the first time in the batch.
- **The vision condition differs from the oracle's in more than the perception.** With the cameras, CaP folds the arms
  out of the top camera's view before it measures, looks with a wrist camera before a grasp and into a container,
  searches the unnamed objects for a name the top camera does not find, and, when a place is out of the holding arm's
  reach, puts the part back where it was picked (the oracle's place keeps holding it, as the docstring its programs
  were generated from says). Its prompt adds a section on cameras: positions are measured, an object may be missed or
  one too many listed, and a place out of reach puts the part back. Its programs (`cap_vision.py`) were generated from
  that prompt, one per task, and reviewed and committed before the batch. So the drop from 60 to 41 measures the
  cameras together with these differences.
- **Physics fidelity is the same for every condition, and it is not the real world's.** The parts are NVIDIA SimReady
  models in PhysX. They use yam_arena's friction for graspable objects (1.2 static, 1.0 dynamic) instead of their
  files' 0.3 to 0.6. The round fuses (the orange fuse in T3, T5 and T6, the white one in T5) collide as their bounding
  boxes, because as cylinders they rocked on the bin's floor for seconds. That makes them easier to grip and to settle
  than the real parts. The finger pads are the stock embodiment's. The real gripper drives both fingers from one motor
  through a rack, but the simulated model gives each finger a position drive of its own, so a squeezed part can drift
  sideways between them, as the probe on Isaac saw.
- **Some distractors do not behave as real parts would.** The stock gripper cannot hold T3's two smallest fuses. They
  are distractors, never targets. One of them rolls about 6 mm at every reset, and another rests tilted by 34 degrees.
  Each effect is the same in every trial and for every condition.
- **4 Dream-1 trials were rerun.** Three trials of T5 (layouts 2, 4 and 6) and one of T6 (layout 8) ended on the Dream
  client's gripper range check, an error and not a result: a reply asked for a gripper value up to 0.017 past the
  client's slack of 0.05 around 0 to 1. They ran again on the same layouts with the slack at 0.1, which clips such
  values into range. The other 56 Dream-1 trials never went past 0.05, so the larger slack would not have changed
  them. A rerun is also a new draw of Dream-1's replies, not a replay. All four reruns ran out of time with no part in
  place, so they changed no success count and lowered Dream-1's mean task score (T5 from 0.16 to 0.11, T6 from 0.06 to
  0.05) against leaving the four trials out.
- **The machines differed.** CaP on the oracle ran on an NVIDIA L40, and Dream-1 and CaP on the cameras on an L40S,
  and PhysX's contacts on the GPU can differ between devices and between runs. Two or three Dream-1 runs shared one GPU
  at a time, and so did three vision runs, with the SAM 3.1 service on the same GPU. The simulation waits for each
  Dream-1 reply, and for each motion a CaP program asks for (up to 300 s), so network latency, SAM's latency and load
  change the wall time, not the simulated trial.

### External validity: how far the results carry

- **One scene.** The six tasks are variants of one bench: one bimanual YAM station, one table, the bin always at the
  same place, and parts from one asset library. Each layout shifts the loose parts by up to 3 cm and turns them. The
  results say nothing about clutter, other containers, other robots or real hardware.
- **Dream-1 sees renders.** Its inputs are Isaac Sim renders, and its training data are not known to us. The scene may
  be outside what it was trained on, and a real camera could help or hurt it.
- **Dream-1 is a beta behind an API.** The model is `dreamlabs/dream-1-beta`, its weights cannot be pinned, and a later
  version may behave differently. One client setting is ours: it plays 16 rows of each reply, not the default 48.
- **The vision results rest on one segmenter.** CaP on the cameras sees through SAM 3.1, with Meta's code and
  checkpoint pinned, prompted with the program's phrases. Most of its failures are SAM's: it names T5's fuses and
  batteries for each other, never finds T1's battery in 3 layouts, and takes T6's orange fuse for the spark plug.
  Another segmenter, a detector trained on these parts, or a real camera's images could move these numbers either way.
- **This is the cheapest form of CaP.** Each task has one program, written zero-shot before any run, with no model in
  the loop at run time and no refinement on execution traces. Systems that keep a model in the loop or refine on
  traces could do better, mostly where perception is imperfect. The vision condition shows where: its programs retry
  the same name until the time runs out, and a model that saw the trace could notice that a "battery" is a fuse.

### Conclusion validity: what the statistics support

- **10 layouts per task give wide intervals.** CaP's 10 of 10 has a 95% Wilson interval of 72% to 100%. Dream-1's
  8 of 10 in T2 has 49% to 94%. Over all 60 layouts the intervals do not overlap: CaP 94% to 100%, Dream-1 17% to 39%.
  CaP on the cameras, 41 of 60, has 56% to 79%, apart from both. Its 1 of 10 in T5 has 2% to 40%.
- **Not every task shows a significant gap.** All conditions ran the same layouts, so each task gets an exact McNemar
  test on the layouts only one condition solved. Dream-1 never solved a layout that CaP on the oracle did not.

  | Task | CaP | Dream-1 | Layouts only CaP solved | p |
  |---|---|---|---|---|
  | T1 | 10/10 | 4/10 | 6 | 0.031 |
  | T2 | 10/10 | 8/10 | 2 | 0.500 |
  | T3 | 10/10 | 1/10 | 9 | 0.004 |
  | T4 | 10/10 | 3/10 | 7 | 0.016 |
  | T5 | 10/10 | 0/10 | 10 | 0.002 |
  | T6 | 10/10 | 0/10 | 10 | 0.002 |

  T2's gap is not significant. With six tests and a Bonferroni correction (0.05 / 6, about 0.008), only T3, T5 and T6
  stay significant.
- **Per task, the cameras' cost is significant only in T5.** The same tests compare CaP on the cameras with each
  other condition. It never solved a layout that CaP on the oracle did not, and Dream-1 solved one (in T4) that it did
  not.

  | Task | CaP, cameras | Layouts only the oracle solved | p | Only the cameras / only Dream-1 | p |
  |---|---|---|---|---|---|
  | T1 | 7/10 | 3 | 0.250 | 3 / 0 | 0.250 |
  | T2 | 10/10 | 0 | 1.000 | 2 / 0 | 0.500 |
  | T3 | 9/10 | 1 | 1.000 | 8 / 0 | 0.008 |
  | T4 | 9/10 | 1 | 1.000 | 7 / 1 | 0.070 |
  | T5 | 1/10 | 9 | 0.004 | 1 / 0 | 1.000 |
  | T6 | 5/10 | 5 | 0.062 | 5 / 0 | 0.062 |

  With the Bonferroni correction, only T5 stays significant against the oracle, and only T3 against Dream-1 (0.0078,
  just under 0.0083). Over all 60 layouts both gaps are significant: 19 layouts only the oracle solved, none only the
  cameras, and 26 only the cameras against 1 only Dream-1 (p below 0.00001 for each).
- **Each layout ran once per condition.** Dream-1's replies vary from run to run, and so can PhysX on the GPU. Another
  rerun of the same layouts could flip a few trials either way. HexaShell (Gao et al. 2026) saw 15 to 19% of episodes
  flip between identical reruns. A gap of one or two layouts on a task is not a finding.
- **The layouts are not independent draws from a broad distribution.** All 10 come from one seed and one bounded
  jitter, so the intervals describe these layouts, not the space of possible benches.
