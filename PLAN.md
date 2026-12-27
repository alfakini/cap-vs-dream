# Plan

The phases of phd-cap (CaP vs Dream-1 on the YAM arms), up to the report. Phases 1 to 5 are done: the T1 task, the harness, the Dream-1 baseline on the instance, the CaP primitives and policy, code generation, and tasks T2 to T6. Their second round of runs, after the fixes of v0.7, is the one reported: CaP 60 of 60 layouts, Dream-1 16 of 60.

## CaP design

The design follows the simulated tabletop setup of Code as Policies (Liang et al. 2023, Section IV-D and Appendix K), with four additions from later papers: feedback in code, informative primitive returns, a split between development and evaluation layouts, and paired statistics.

- One program per task, generated offline by `phd-cap gen` and frozen before any batch. No LLM call at run time.
- The program runs live in the policy. Each primitive blocks until its motion ends, so loops and re-checks read fresh perception.
- The program names objects and targets. Coordinates, grasp geometry and scene constants stay out of it.
- The program checks the outcome and retries in code. A program "handles only what the code checks" (URAI, Ge et al. 2026).
- The API is frozen since phase 3. The generated programs, for the oracle and for the cameras, all use the same primitives.

### Primitives

This is the whole API a program sees, alongside `np`. A program names objects. Poses, grips and heights stay out of it.

| Primitive | Returns | What it does |
|---|---|---|
| `locate(name)` | an object with `.pos` (x, y, z in metres, world frame) and `.size` (dx, dy, dz) | Where the object is, measured fresh on every call. An unknown name raises an error, which ends the program. |
| `pick(name)` | a result with `ok` and `reason` | Grasps the object and lifts it. The arm, grip yaw, grip height and gripper width are chosen inside. |
| `place(target)` | a result with `ok` and `reason` | Carries what is held to the target and lets go. The target is an object name or an `(x, y)` position. A container takes the object inside, anything else takes it on top. It uses the arm that picked. |
| `move(name, dx, dy)` | a result with `ok` and `reason` | Shifts an object by an offset on the table ("a bit to the left"). A pick, then a place at the shifted position. |
| `is_inside(name, container)` | `bool` | The object's centre is over the container's footprint and below its top. Computed from `locate`, not from the task's scoring. |

The `reason` of `pick`: `done`, `holding` (the hand is full), `too_wide` (it does not fit between the open fingers), `unreachable` (nothing moved) and `empty_grasp` (the fingers closed on nothing, or it slipped out in the lift, read from the finger joints).

The `reason` of `place`: `done` (let go at the target, which says nothing about whether the task is done), `not_holding`, `unreachable` (the arm that picked cannot reach it, nothing moved) and `dropped` (lost on the way).

Decided inside `cap.motion`, from perception and a reach check by IK:

- the arm: the one nearest the object in y that reaches every pose of the motion
- the grip: fingers across the narrow side (or a quarter turn if that side is too wide), pad tips at half the object's height up to 2 cm
- the carry: at 12 cm above the table, the highest straight-down height the arms reach over most of the table
- the release over a container: the reachable point nearest its middle that the open fingers fit around, with the object let go just above the floor. A target is a container when it is at least twice the held object's footprint and as tall as it. The bin's middle is out of reach, so the point moves toward the robot.

Known limits, for the report: an object taller than the carry clears is not cleared, and the arm that picks is the arm that places.

Left out on purpose: `say`, a list of the scene's objects (the prompt gets none), and the paper's recursive function generation (no later system uses it, and a program may define helpers inline).

The docstrings state the world frame's directions (x forward, y left, z up), because the program needs them for spatial instructions.

### Prompt

- Hints written as imports, the primitives' docstrings, and two or three full example programs with comments. The examples use a blocks-and-bowls scene, not the tasks' scene, and show the check-and-retry pattern.
- No object list from the scene.
- Deterministic settings, one output, cached and committed.

### Development and evaluation layouts

The 10 evaluated layouts are those of `--seed 0`. The prompt and anything else that shapes a generated program are tuned only on other seeds (`--seed 1 --tag dev`) or offline. A change made after looking at the evaluated layouts would mean the comparison with Dream-1 is no longer zero-shot.

## Phase 3: CaP primitives, policy and the oracle (done)

Branch `v0.3-cap-oracle`, merged. `cap.perception`, `oracle.perception`, `harness.embodiment` (`yam_arena_rec`), `cap.primitives`, `cap.motion`, `cap.sandbox` and `cap.policy`. The API is frozen.

## Phase 4: LLM codegen and statistics on T1 (done)

Branch `v0.4-codegen`.

1. `cap.prompt`, `cap.examples/` and `cap.llm` with a cache, plus `phd-cap gen` on the Mac.
2. Sandbox checks from the paper: no imports, no names with `__`, no `exec` or `eval`. Then `exec` with the primitives and `np` as globals.
3. Offline dry run of each generated program against a mock perception with random layouts. It rejects crashes, unknown names and hardcoded coordinates.
4. Selection rule, fixed before running: one output per condition and task, and repairs only from dry-run errors. Choosing the best program after seeing batch results would bias the comparison. The paper does the same (temperature 0, one output, no LLM repair).
5. Commit the generated programs, one per perception (`tasks/<task>/cap_oracle.py`, later `cap_vision.py`), before any batch uses them, with a `cap` condition in `tasks/experiments.toml`.
6. Run the `cap` condition (exact oracle perception, labelled as such in the report, as in CaP's own simulation and OpenRUA) on T1, 10 trials each.
7. Analysis in `analysis`:
   - success as n/N with a Wilson interval, and mean `task_score` with a bootstrap interval
   - a paired test (McNemar or sign test), since conditions share the same layouts by epoch
   - time to success
   - the stage each trial reached (approach, grasp, lift, carry, place) and the failure cause (program, perception, grasp, place, timeout), from the primitives' results

With 10 trials only large gaps are significant. HexaShell (Gao et al. 2026) saw 15 to 19% of episodes flip between identical reruns. The report says so.

## Phase 5: T2 to T6 on an electronics bench (done)

T1 stays as run (battery and bin, blocks as distractors). T2 to T6 use electrical parts from NVIDIA's SimReady library on the same station table, so a task reads as a technician's job (kitting, sorting) and not as blocks.

### Parts, as screened

A part is usable when its USD has one rigid body (`SimReady` accepts one) and one horizontal side of its bounding box is at most 84 mm (`cap.motion.grip_yaw`: 94 mm open gap minus a 10 mm margin). Sizes in mm, from the vendored USD.

| Part (package) | Size | Use |
|---|---|---|
| 9 V battery (`power_battery_9v_a01`) | 17.5 x 27 x 53 | as in T1 |
| midi white fuse (`consumable_fuse_midi_white_a01`) | 29 x 67 x 29 | yes |
| mini yellow fuse (`consumable_fuse_mini_yellow_a01`) | 13 x 75 x 14 | yes, thin |
| micro green fuse (`consumable_fuse_micro_green_a01`) | 13 x 53 x 13 | yes, thin |
| mega orange fuse (`consumable_fuse_mega_orange_a01`) | 39 x 103 x 39 | yes |
| fuse relay (`consumable_fuse_relay_a01`) | 55 x 81 x 30 | yes |
| spark plug (`engineComponent_spark_plug_b01`) | 79 x 14 x 16 | yes |
| multimeter (`testingTool_multimeter_c01`) | 177 x 85 x 43 | yes, at scale 0.6 (106 x 51 x 26, a pocket model). At 0.9 the bin is not a container for it: `is_container` needs the bin at least twice the held footprint |
| second box (`box_cardboard_open_a03`) | 621 x 505 x 302, scale 0.45 | second container |

Left out, and why: the light bulbs (H1, H7, H11, C5W, W5W, P21W, PY21W) and the yellow midi fuse have two rigid bodies joined by a fixed joint, so the task loader rejects them. Supporting them means changing `harness.simready` and testing on the instance. The mouse, the barcode scanners, the OBD-II scanners, the code readers, the battery analyzers and the other multimeters have 2 to 17 bodies or are over 100 mm on both sides. The smoke and thermal detectors have one body but are 112 to 122 mm wide (they would need scale 0.65 to 0.7).

### Tasks

| Task | Axis | Instruction | Parts on the table |
|---|---|---|---|
| T2 | Unseen object | "Put the multimeter in the cardboard picking bin." | multimeter, 9 V battery, midi white fuse, spark plug |
| T3 | Unseen attribute | "Put the orange fuse in the cardboard picking bin." | the four fuses: mega orange, micro green, mini yellow, midi white |
| T4 | Spatial | "Put the part closest to the bin in the bin." | spark plug, relay, battery, multimeter, laid out so one is always at least 7 cm nearer |
| T5 | Category | "Put the fuses in the bin and the batteries in the box." | two fuses, two 9 V batteries (the same asset twice), the bin and the second box |
| T6 | Long-horizon | "Put the multimeter, the spark plug and the orange fuse in the bin." | those three, plus the relay and a battery as distractors |

- Scoring as in T1: 1.0 for the right parts in their container and still, 0.5 partial, 0 for a wrong part in a container or anything off the table.
- With the oracle, an attribute such as "orange" reaches the program through the part's name. T3 tests whether the program picks the right name, not whether anything sees the colour. Only the vision condition would test that. The report says so.
- The mega fuse is also the largest, so in T3 colour and size go together.
- T5 needs a layout where the bin and the box are both reachable (check with `cap.motion.reaches`, offline).
- T5 and T6 get `max_steps` 3600 (one pick and place takes about 10 s of simulated time).
- Cut order if behind: T6, then T5.
- T3 (done offline): the mega orange fuse is 103 mm long, too long for the open fingers along y, so it is gripped across x (yaw 90 degrees). With the primitives' own poses the right arm reaches that grip for y up to about +0.14 and the left arm from about +0.22, so the orange fuse at (0.13, -0.16) is reachable wherever the 3 cm jitter shifts it (a test checks the nine corners). The other three fuses are placed so no two can touch under the 3 cm jitter and the open fingers stay clear. The oracle's `objects("fuse")` gives all four, and `objects("orange")` gives the orange one, because any alias word matches.

### Steps

1. Done: vendor and screen the parts (above).
2. Code, offline (done so far: `objects(kind)`, prompt v2, T1 regenerated, T2 files, T3 files): `objects(kind)` primitive (needed by T4, T5 and T6, since the program may not be given a list of the scene's objects), prompt v2 (examples that use none of these parts, plus an f-string line in `RULES`), `task.py`, `demo.py`, tests, `NAMES` and `experiments.toml` entries for T2 to T6.
3. `phd-cap gen` for T2 to T6, and T1 again under prompt v2 if that is chosen. Review each program by hand and commit it before a batch.
4. Instance probe, with approval: the scripted demo on each task and a few hand-style picks per part. This is the first physics check of the grasps.
5. Batches, with approval each: Dream-1 on T2 to T6 (50 trials, about 3,000 requests), then `cap` on T2 to T6.

Time: at 6 minutes a trial the T2 to T6 batches take about 10 hours, plus 2 for a T1 rerun under prompt v2. The physics fallback fix would cut that to about 4.

## Phase 6: CaP with vision (stretch)

The `cap_vision` condition: CaP with a perception that sees only camera images, at 1280x720 where Dream-1 gets 320x176, on T1 to T6. It answers how much of CaP's 60 of 60 comes from the oracle. It is a condition of its own: CaP then sees sharper images than Dream-1, so it is no longer compared with Dream-1 on equal images, and the report says so.

### Decisions

1. Resolution: 1280x720 from the start, for the top camera and both wrist cameras.
2. Images: RGB only. RGB-D is a later variant to try (see the end of this phase).
3. Detector: SAM 3.1 (`facebook/sam3.1`) as a local service on the instance. Its Hugging Face weights are gated, and the user has access.
4. Program: a separate `cap_vision.py` per task, generated by `phd-cap gen --perception vision`.
5. Scope: T1 to T6, 10 trials each.
6. The wrist cameras from the start: a look before each grasp and into a container.

### What exists

- The cameras render at 640x360 (`yam_arena.constants.CAM_RENDER_*`), and every condition's observation is that render resized to 320x176.
- The top camera is a calibrated D435 (`yam_arena.station.top_camera()`, its pose and intrinsics), and each wrist carries a D405 (`wrist_camera(side)`, in the gripper link). Both models give 1280x720 colour.
- `cap.perception` says what a perception answers: `locate(name)` (position and world-aligned size), `objects(kind)` (names `locate` accepts), and, optionally, `footprint(name)` (the part's yaw and outline, so `pick` grips across its narrow side) and `start_trial`.
- The `vision` package is empty, with its import contract in place: `cap.perception` and `yam_arena`'s constants and station only, never the simulator, the oracle or `harness`.
- The CaP policy waits for its program, so perception time is wall time, not simulated time. A look with a wrist camera is a motion, so it does cost simulated time.
- The prompt does not depend on the perception today: the same request would give the same program, so a separate `cap_vision.py` needs a prompt of its own (step 6).

### Design

- Rendering: `yam_arena_rec` renders the top and wrist cameras at 1280x720. Every observation stays 320x176, and Dream-1, on the stock embodiment, is unchanged. The intrinsics follow the render size (the calibration is at 640x480, cropped to 640x360, so 1280x720 doubles them). Three cameras at 1280x720 on every step may slow the runs: step 1 measures it, and if it does, the cameras render only when perception asks.
- Frames reach vision the way states reach the oracle. `yam_arena_rec` already publishes the objects' states after every step (`harness.embodiment.live_states`). It also publishes each camera's latest frame with the camera's world pose and intrinsics at that moment (`live_frames`). `plugins.py` hands that to `VisionPerception` as a function, so `vision` never imports `harness`, and the wrist cameras' poses come with their frames, so `vision` needs no kinematics.
- Detector: SAM 3.1 (Meta, `facebook/sam3.1`), which returns masks for a phrase ("orange fuse"). Its checkpoint (`sam3.1_multiplex.pt`, 3.5 GB) has no Transformers integration: it loads through Meta's `sam3` code (github.com/facebookresearch/sam3, Python 3.12 or newer, PyTorch 2.7 or newer), whose image path is `build_sam3_image_model()` and `Sam3Processor` with `set_text_prompt`. SAM 3.1's gains are in tracking many objects through a video, and its image path is SAM 3's: step 4 checks that the image builder takes the 3.1 checkpoint. It runs on the instance's GPU in an environment of its own, as a local service, so Arena's venv and Isaac Sim's PyTorch stay as they are. Its weights are downloaded once when the service is set up, with the user's Hugging Face key (`HUGGINGFACE_API_KEY` in the Mac's `.env`, copied to the instance's `~/.env` and given to the download as `HF_TOKEN`, never committed), so no run downloads anything. `vision.segment` holds a thin client and a fake backend for the tests.
- Position and size from RGB only: a mask's pixels are projected onto the table plane. Seen from the top camera's 45 degree pitch, a part's top lands about its height away from where it stands (2.6 cm for the multimeter), so the top camera alone gives a first estimate. The look with a wrist camera from about 25 cm above, nearly straight down, gives the footprint and yaw, and the part's top is triangulated between the two views, which gives its height. HexaShell reports 1 to 3 cm error from far views and 1 to 2 mm from about 25 cm.
- `footprint(name)`: the oriented rectangle of the part's outline seen from above (from the wrist look, PCA of the mask), so grips follow the part's turn as with the oracle.
- Names: vision knows no task file. `locate("orange fuse")` asks the detector for that phrase. `objects("fuse")` asks for "fuse" and names the instances "fuse 1", "fuse 2" in a fixed order (by y). It keeps each instance's last position for the trial and finds it again as the nearest detection of its kind. SAM 3 ignores spatial qualifiers such as "left" (ASPIRE, Lu et al. 2026), so those stay in the program's code. Containers are found the same way, the larger box as the bin when a phrase fits both.
- The looks, in `cap` (`cap.motion` and `cap.primitives`): a perception that can look (a new optional protocol in `cap.perception`, like `Oriented`) gets a look before each grasp, with the arm that will pick, and `is_inside` on a container looks into it with the nearer free arm. The oracle has no such method, so its path, and the round 2 results it gave, stay as they are. The primitives' docstrings, which feed the prompt, are unchanged.
- The program: `phd-cap gen <task> --perception vision`. Its prompt is the oracle's plus a paragraph on what changes with cameras: positions can be off by a few centimetres, `objects(kind)` can miss a part or see one twice, and `locate` raises when nothing is seen. The oracle's prompt stays as it is, so its programs and their request hashes stay valid. The dry run uses a mock perception with noise and misses. One output per task, repairs only from dry-run errors, reviewed and committed before any batch.

### Steps

1. Look first (free, regular instance). A capture script resets each task on development seeds (`--seed 1`, never 0) and saves the top and wrist frames at 1280x720 and the oracle's states. It answers how many pixels each part covers, what the top camera sees inside the bin and the small box (the bin's front wall may hide much of its floor), what the arms hide at the ready pose, and what 1280x720 costs in run time.
2. Rendering and the frame path in `harness`: the cameras at 1280x720 in `yam_arena_rec`, and `live_frames` with each camera's frame, world pose and intrinsics. Tested on the MuJoCo twin and with a fake environment.
3. The `vision` package, offline on the Mac:
   - `vision.camera`: intrinsics at any resolution, pixel to ray, ray to table plane, and a point triangulated from two views.
   - `vision.segment`: the detector protocol (masks for a phrase, with scores), the SAM 3.1 client and a fake.
   - `vision.perception`: `VisionPerception` with `locate`, `objects`, `footprint`, the look and `start_trial`, raising `UnknownObject` when nothing is found.
   - Tests on synthetic scenes: boxes drawn through the camera models come back within a few millimetres.
4. The SAM 3.1 service on the instance (its own environment, weights cached), then a benchmark on the captured development frames: detection rate and position, size and yaw error per part against the oracle, from the top camera alone and with the wrist look, at 1280x720 and downscaled to 640x360 and 320x176. It shows how much resolution and the wrist look matter, a result for the report even if no batch follows.
5. The looks in `cap`: the optional perception protocol, a look pose in `cap.motion` (the gripper about 25 cm above the part, the camera pointing down, within reach), the look in `pick` before the grasp and in `is_inside` for a container. Tests on the kinematic stand-in, and a test that the oracle's motions are unchanged.
6. The vision prompt and `phd-cap gen T1` to `T6 --perception vision` (about 6 Claude requests, more if a dry run asks for repairs): `gen.PERCEPTIONS` gains `vision`, the prompt its paragraph, the dry run its noisy mock. Review the six programs, commit them, and keep the diff from each `cap_oracle.py` for the report.
7. Wiring: `plugins.py` builds the vision perception for `-P perception=vision`, `tasks/experiments.toml` gets a `cap_vision` condition (program `cap_vision.py`, the cameras at 1280x720), the report names it ("CaP, vision at 1280x720"), and AGENTS.md lists it.
8. Pilot on development layouts: `scripts/run.sh T1 cap_vision --seed 1 --tag dev --epochs 3`, then T3 (colour), T4 ("part") and T5 (two of a kind, two containers). Fixes are made only on development layouts.
9. Batches on the evaluated layouts, free on the regular instance: T1 to T6, 10 trials each, pulled, cleaned up and analysed as for `cap`.

### Step 1: what the captures showed

Captured with `scripts/capture.sh` (seed 1, five layouts a task, every part probed in every container), checked with `scripts/overlay.py`.

- The camera model is right: each object's exact box, projected through the pose and intrinsics `yam_arena_rec` publishes, sits on the object.
- The top camera is about 0.85 to 1.05 m from the parts, so a pixel covers 1.1 to 1.3 mm at 1280x720. The narrowest parts are T6's spark plug (12 pixels across at 1280x720, 3 at Dream-1's 320x176), the batteries and the two thin fuses (15 to 18 pixels, 4 at 320x176).
- The bin's walls hide nothing: in every task, a part put at its front, middle or back is as visible as anywhere.
- T5's small box is half hidden at the ready pose: the right arm hangs over its back, and a battery there is mostly out of sight. The look into a container (or the arm moved clear) is needed there.
- At the ready pose the wrist cameras look across the table, not at the parts: the look needs its own pose.
- 1280x720 costs about 15% more time a step than 640x360 (0.127 s against 0.110 s on the regular instance).

### Step 4 so far: SAM 3.1 on the cloud instance and on the Mac

- Where: the cloud instance (L40S) has its own environment (`~/sam3-venv`, Python 3.12, PyTorch 2.14 with CUDA 12.6, since its driver stops at 12.7), Meta's `sam3` code (`~/sam3`) and the checkpoint (`~/sam3.1/`). The Mac has the same in `~/.local/share/phd-cap/` (PyTorch 2.15 on MPS). Both download the checkpoint with `HUGGINGFACE_API_KEY` from `.env` (copied to the instance's `~/.env`) as `HF_TOKEN`.
- What it took: `setuptools<81` (sam3 imports `pkg_resources`), and `einops`, `pycocotools` and `psutil`, which its package does not declare. Inference runs under bfloat16 autocast, as Meta's code expects. On the Mac, two more things: sam3's video tracker imports Triton, which macOS lacks, so its one Triton module (`sam3.model.edt`) is replaced by a stand-in before the import (the image path never calls it), and two caches built with tensors on "cuda" are pointed at MPS while the model builds.
- The SAM 3.1 checkpoint loads into the image model. Four weights are missing (`backbone.vision_backbone.convs.3`), from the neck's lowest-resolution level, which the image model drops (`scalp=1`), so they are never used.
- Speed: on the L40S an image encodes in 0.01 to 0.14 s and a phrase takes 0.03 to 0.07 s. On the Mac (MPS) an image takes about 14 s and a phrase 0.2 s: fine for development, not for runs.
- What it sees (captures of development seed 1, threshold 0.4): the bin ("cardboard box", 0.93), a block ("red block", 0.92), the four fuses of T3 ("fuse", 0.54 to 0.84, tight masks), and the right one for "orange fuse" (0.58) and "green fuse" (0.90). Both boxes of T5 answer "small box" (0.89 and 0.91), so the smaller box must be chosen by size. "bin" finds nothing.
- The 9-volt battery is missed on the whole frame, whatever the phrase, even at threshold 0.05: SAM resizes every image to 1008 pixels on its long side, and the battery is about 28 x 40 pixels at 1280x720. On a quarter of the frame "battery" finds it at 0.33 with the right box (and a block at 0.14), and on the table's centre at 0.27. So detection works on tiles or zoomed crops of the frame, with each phrase's best match rather than a fixed threshold, and the wrist camera's close look matters most for the smallest parts.
- The vision runs use the cloud instance: the perception calls a local SAM 3.1 service, so CaP with vision runs where the service runs.

### Steps 3 to 7: built

- The service (`scripts/sam3.sh`, `vision.sam3_service`, `vision.segment`) segments each frame whole and as a 4x4 grid of tiles, which SAM enlarges about 2.6 times: the battery went from no detection to 0.68.
- `scripts/vision_benchmark.py` scores SAM on the captures against the parts' true boxes. Top camera: the bin, the multimeter, the orange, green and yellow fuses nearly always, the battery mostly, the relay, the white fuse and the spark plug seldom, "part" never. Wrist looks (`scripts/capture.sh --looks`): the battery in 2 or 3 looks of 3 at 0.6 to 0.85, the spark plug in 3 of 3 (T6), the relay never. "small object" finds every part of T4 at 0.8 to 0.95.
- `vision.fit` fits the box resting on the table whose outlines best match the masks: on SAM's masks of the top camera mostly 1.4 to 5 mm off on the table and 5 to 20 mm in height. With a wrist view too, on drawn masks, 0.5 mm and 3 mm.
- `vision.perception`: phrases are SAM prompts (containers as "cardboard box", by size), instances keep their names, a hidden object stays where it was last seen, a kind SAM does not know is listed as the small objects, and `look` refines a part with a wrist camera or finds one there.
- In `cap` (the oracle's motions unchanged): a look before each grasp, a look before `is_inside` answers about a part in or near a container, and a search for a name the top camera does not find, at each unnamed small object (`Skills._find`). A survey of the table was dropped: from 15 cm the wrist camera sees about 30 cm.
- `cap_vision.py` for T1 to T6, from the vision prompt (the oracle's plus a paragraph on cameras), one answer each, and the `cap_vision` condition (cameras at 1280x720). `scripts/run.sh` checks the service is up.

### Risks

- The 9-volt battery (T1, T2, T4, T5, T6) is hard for SAM 3.1 from the top camera (step 4): tiles or zoomed crops and the wrist look are needed.
- In T5, "battery" and "fuse" each also match the other kind's parts, and the right arm hides the batteries at the ready pose.
- The relay is never found by name: T4 lists it as a small object ("part"), and in T6 it is a distractor.
- T5's small box is half hidden by the right arm at the ready pose (step 1). The look into a container is the remedy.
- T4's "part" is a vague phrase for a detector. It may need "object", with the containers left out.
- The smallest fuses, and parts under an arm or in the gripper.
- Two programs: `cap` and `cap_vision` differ in their program as well as their perception, so a gap between them is not all perception. The report shows the programs' diff, and running `cap_oracle.py` with the vision perception is the check if time allows.
- The look moves an arm inside `is_inside`, so a query now costs simulated time, and it could disturb the scene.
- The SAM 3.1 service is a new dependency outside the repository's venv (Meta's `sam3` package, its PyTorch, and the gated checkpoint under Meta's licence), to confirm before adding it.
- Tuning on the evaluated layouts would repeat a threat already in REPORT.md, so every perception change, and the vision prompt, is made on development seeds.

Size: about 7 to 9 days: steps 1 to 5 about 5, the prompt and programs half a day, the pilot and the batches 1 to 2. Free apart from the time and about 6 Claude requests: the regular instance, no Dream-1.

### Later: RGB-D

The D435 and the D405 are depth cameras, and Isaac renders depth (`distance_to_image_plane`). With depth, a mask gives the part's 3D points, so position, size and yaw no longer need the table plane or a second view. Try it as a variant of `cap_vision` once the RGB condition runs, with noise like the real sensors' added, so the depth is not perfect, and report it as a condition of its own.

## Phase 7: freeze and report

1. Freeze: tag the repo (`results-v2`), freeze `results.csv`, and archive the logs and videos (`scripts/archive.sh v2`). Make the contact sheets first, since the archive moves the videos.
2. Report, in REPORT.md (its threats to validity are drafted):
   - a table and figures per task and condition, and one across the six tasks
   - contact sheets of representative successes and failures
   - where this CaP sits: zero-shot synthesis, the first rung of the survey's ladder (Jena et al. 2026). The strong CaP results against VLAs (MAESTRO, HexaShell, OpenRUA) keep a model in the loop at run time, so this result measures the cheapest form of CaP
   - deviations from the paper: no LLM call at run time (so no `parse_obj_name`), no recursive function generation, no object list in the prompt, 10 trials per task where the paper ran 50
   - threats to validity: the oracle is privileged, there are 10 trials, Dream-1 is a beta, CaP runs on `yam_arena_rec` while Dream-1 runs on the stock embodiment, and network latency affects Dream-1

## Budget

- Batches: 2 on each of T1 to T6 (dream, cap), so 12 batches and 120 trials.
- Sim time: at the current 6 minutes per trial, up to 20 hours. With the physics fallback fixed (about 2 minutes per trial), about 7 hours. These are estimates.
- Dream-1: 6 batches of 10 trials, up to 3,000 requests (about 50 per trial).
- Instance: billed hourly, so stop it when no batch is queued.

## Infrastructure work in parallel

- Fix the Isaac Lab physics fallback ("Failed to update transform hierarchy on the GPU", physics on the CPU). It is the biggest time saver for phases 4 and 5.
- Check whether Live View streaming slows the Dream-1 trials.
- Keep the instance disk free with `scripts/clean-up.sh`.

## Later, not in this plan

- Refinement on development layouts with execution traces, then a frozen program (ASPIRE went from 14% to 62% with traces). It would be a second CaP condition that shows what execution feedback is worth.
- A model in the loop at run time (URAI: 56% against 24% for a program written in advance, with the same tools). It breaks the rule that batches never call the LLM.
- Relation models such as RelateAnything, for relations that geometry cannot decide. Its spatial predicates are at chance, and position and size already answer "inside" and "left of".
- Learned grasp models, motion planners and keypoint constraints. A top-down grasp of the battery does not need them.

## Open decisions

0. The prompt's examples (`red block`, `green block`, `yellow block`, a blue bowl) share names with T1's distractors. They are kept for T1, so the T1 program was generated from them. Rethink them for T2 to T6, and say so in the report.

1. Prompt v2: regenerate T1 and rerun its 20 trials (clean claim: one prompt for all tasks), or keep T1 on the old prompt and say so in the report.
1b. The `objects(kind)` primitive is the one API addition. It changes the prompt, so it changes every request hash.
2. One pre-declared program per condition and task (step 4 of phase 4).
