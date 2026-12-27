# Instructions for coding agents

phd-cap compares Code as Policies (CaP) with Dream-1 on the bimanual I2RT YAM in Isaac Lab-Arena. It is a PhD class
project (PPGCAP-SI, UDESC).

# Packages and boundaries

| Package | Owns | May import | Never imports |
|---|---|---|---|
| `cap` | CaP: predefined functions, motion, sandbox, prompt, LLM call, policy | plain `yam_arena` modules (constants, demo, ik, rig, station, task_file, urdf), `inspect_robots` | `oracle`, `vision`, `harness`, the simulator, even indirectly |
| `oracle` | Perception from exact simulator state (privileged) | `cap.perception`, `harness`, `yam_arena` constants and task_file | `vision`, the rest of `cap`, the simulator except through `harness` |
| `vision` | Perception from camera images | `cap.perception`, `yam_arena` constants and station (and the plain modules station uses) | `oracle`, `harness`, the rest of `cap`, the simulator, even indirectly |
| `harness` | What every policy shares: experiment commands, SimReady props, recording embodiment. All of MuJoCo in `harness.mujoco` | `assets`, any `yam_arena` module, the simulator | `cap`, `oracle`, `vision` |
| `analysis` | Logs and traces to tables and statistics | `harness` (not its `simready`), `yam_arena.task_file` | `cap`, `oracle`, `vision`, the simulator, even indirectly |
| `assets` | Files kept in the repository (SimReady props, Git LFS) | the standard library | anything else |

The simulator is Isaac Lab, Isaac Lab-Arena, USD, MuJoCo (the local twin, `harness.mujoco`), and the `yam_arena`
modules that build or read the simulation (actions, embodiment, inspect_embodiment, robot, runtime, scene).

- Top-level modules (`phd_cap/__init__.py`, `phd_cap/plugins.py`, `phd_cap/gen.py`) wire the packages together and may import any of
  them.
- The contracts in `pyproject.toml` (`[tool.importlinter]`) are the source of truth: `uv run lint-imports` checks
  them, and so does `tests/test_boundaries.py`, which also fails for a package without a contract. Change the
  contracts and this table together, in a commit of their own.
- Keep `cap/__init__.py` free of imports: `oracle` and `vision` import `cap.perception`, and that must not load the rest
  of CaP.

# Spending

- Ask before starting the Brev instance. It is billed hourly.
- Ask before any `--policy dream` run, with the number of trials and the estimated requests (about 50 per 2,400-step
  trial).
- Claude is called only by `phd-cap gen`, on the Mac. Batch runs never call the LLM.
- `--policy yam_scripted`, the offline tests and local MuJoCo runs (`scripts/local.sh`) are free.

# Experiment rules

- Every condition of a task runs with the same flags, built by `harness.experiments` from `tasks/experiments.toml`.
- Dream-1 runs on the stock `yam_arena` embodiment. Only CaP runs on `yam_arena_rec`.
- Runs never download assets: SimReady props are vendored in `phd_cap.assets` (`scripts/vendor_simready.py`).
- MuJoCo runs (`scripts/local.sh`, `yam_mujoco`) check code on this Mac. Their contacts are not PhysX's, so their
  trials stay in `tasks/<task>/logs-mujoco/` and never go into `results.csv` or the report.
- Tasks are T1 to T6, variants of one scene. Each has its folder, `tasks/<task>/`: `task.py` (the task every condition runs), `demo.py` (the task plus the
  scripted demo), the CaP programs, `results.csv`, and `logs/` (not committed). Their tests are in
  `tests/tasks/<task>/`, and what every task's demo shares is checked once in `tests/tasks/test_demos.py`. A task file is loaded by path and cannot import its neighbours, and its sha256 is the
  task's revision, so each task file carries its own copy of what it shares (the picking bin and its scoring helpers).
  `tests/test_tasks.py` fails when a task's bin differs from T1's. The scoring helpers are not checked, and a task may
  tune them. The name matching `objects(kind)` uses is shared the other way, in `cap/perception.py`.
- The CaP prompt gets the instruction, the API and the few-shot examples. It gets no object list from the scene, and no
  example built on the tasks' scene.
- Generated programs are reviewed and committed before a batch uses them. They live in the task's folder, one per perception
  (`cap_oracle.py`, `cap_vision.py`).

# Setup

```bash
brew install git-lfs gum jq   # once
git lfs install && git lfs pull
uv sync                       # Python 3.12 (.python-version), dev tools, yam-arena for the offline tests, MuJoCo
uv run pytest                 # on every core (pytest-xdist): about 15 s
uv run pytest -n 0            # in one process, about 60 s: for --pdb, or to time a test
uv run ruff check
uv run ruff format
```

`scripts/sync.sh` copies the repository to `~/phd-cap` on the instance and installs it into Arena's venv, editable and
with `--no-deps`, so Arena's own packages stay as they are.

# Scripts

Run from the repository root. They need `brev` (instance state only), `ssh`, `rsync`, `gum`, `jq` and `uv`. Commands on the
instance go over plain `ssh <instance>`, because `brev exec` hangs.

- `scripts/run.sh <task> <condition> [--epochs N | --trials 2,4,6] [--seed S] [--tag T] [--dry-run]`: sync, run on
  the instance with the flags from `tasks/experiments.toml`, wait, pull the logs, summarize and update
  `tasks/<task>/results.csv`. `--trials` replays those trials on their layouts and needs a tag: with `--tag retry`,
  the report counts them in place of the untagged run's trials that errored. Dream-1 asks first. It says which trial
  is running, and Dream-1 runs stream to Dream's Live View (`live_view` in `tasks/experiments.toml`, through
  `inspect-robots-live` on the instance).
- `scripts/watch.sh <task> <condition> [--tag T] [--port P] [--stop]`: the run's trial reports in the browser, also
  while it runs (`inspect-robots view` on the instance, port 8301 forwarded, or `--port` for a second instance).
- `scripts/pull.sh <task> <condition> [--tag T] [--cams top,left,right]`: the run's log and videos into
  `tasks/<task>/logs/<condition>[-<tag>]/`.
- `scripts/sync.sh [--install]`: the repository to the instance, then the import check.
- `scripts/run-sheet.sh <task> <condition> [--tag T] --trial 1,2,4`: contact sheets of those trials, from the pulled
  videos, into the run's `sheets/`.
- `scripts/capture.sh <task> [--seed S] [--epochs N] [--width W --height H] [--hold N] [--probes] [--overlay]`:
  camera frames of development layouts (seed 1 by default, never 0) at 1280x720 on the instance, with each camera's
  pose and intrinsics and each object's exact state, into `captures/<task>/<W>x<H>/` (ignored by git). `--probes` also
  puts each part inside each container, and `--overlay` draws the objects' boxes on the images (`scripts/overlay.py`).
- `scripts/sam3.sh setup|start|status|stop [--local]`: SAM 3.1, the vision perception's detector, as a local service
  (port 8310) on the instance (BREV_INSTANCE, the cloud one for vision) or on this Mac: its own environment (Meta's
  `sam3` code pinned, its PyTorch, the gated checkpoint, downloaded with `HUGGINGFACE_API_KEY` from `.env`).
- `python scripts/vision_benchmark.py captures [--tasks T1,T2] [--report]`: how well SAM 3.1 finds each part in the
  captures against its true box, run where the service runs. It saves the answers next to each frame.
- `uv run python scripts/overlay.py <capture folder> [--camera top_cam]`: each object's exact box drawn on a capture's
  image, which checks the camera model.
- `scripts/remote-run.sh <job> -- <cmd>`: a detached job on the instance, then `--wait`, `--status`, `--tail`, `--kill`.
  A run's job is `<task> <condition> [--tag T]`, any other job a name.
- `scripts/vendor_simready.py [packages] [--revision latest]`: SimReady props into `phd_cap.assets`.
- `scripts/archive.sh <version> [--restore] [--dry-run]`: every task's `logs/`, `logs-mujoco/` and `results.csv` into
  `backup/<version>/` (ignored by git), with a manifest, so a new round of runs starts from empty folders. Nothing on
  the instance is touched.
- `scripts/analysis.sh <task> [<condition> [--tag T]]`: the summary, `tasks/<task>/results.csv`, and the page
  `tasks/report.html` (every task on one page, static, from all the CSVs, not committed), which opens in the browser
  from a terminal. All on this Mac.
- `scripts/local.sh <task> <condition> [--epochs N] [--seed S] [--tag T] [--viewer] [--dry-run]`: the run in MuJoCo
  on this Mac, with the instance's flags and the `yam_mujoco` embodiment, into
  `tasks/<task>/logs-mujoco/<condition>[-<tag>]/` with its videos. `--viewer` shows it live through the top camera, at
  real time. Dream-1 is refused. The first run with a SimReady prop converts it to MuJoCo meshes (about 20 s for the
  bin), cached in `~/.cache/phd-cap/mujoco/`.
- `uv run phd-cap gen <task> [--perception oracle] [--repairs 2] [--force]`: Claude writes the task's program
  (`tasks/<task>/cap_<perception>.py`), checked by the sandbox and a dry run on simulated layouts, with its requests
  and answers kept in `tasks/<task>/gen/<perception>/`. It refuses to replace a program that exists.
- `uv run python -m phd_cap.harness.experiments list`: the tasks and conditions, and which runs can start (a
  condition whose program file is missing shows ✗).

New shell scripts: `set -euo pipefail`, source `scripts/lib.sh` and use its helpers. Take a run as `<task> <condition>
[--tag T]`, as `run.sh` does (`run_logs` and `run_name` in `lib.sh`). Use `gum confirm` before anything that costs
money. List them here.

# Project page

`index.html` and `static/` at the root are the paper's page, https://alanfachini.com/cap-vs-dream/. GitHub Pages serves
the root of `main`, so a push to `main` publishes it. Its files are plain git, never Git LFS, which Pages does not serve.
Text between its `build:` comments is generated by `paper/build_page.py`.

# File names

A run is `<task>-<condition>[-<tag>]` (`T1-dream`), and its folder holds that run only:
`tasks/<task>/logs/<condition>[-<tag>]/` on this Mac, `~/yam-eval/<run>/` on the instance. A repeat needs a `--tag`. A
trial is the run plus inspect-robots' epoch, counted from 0 (`T1-dream-e0` is the first). Files on this Mac start with
the run:

```
tasks/T1/results.csv
tasks/T1/logs/dream/T1-dream_3cb8c721.json      the log, with inspect-robots' id after the "_"
tasks/T1/logs/dream/videos/T1-dream-e0-top.mp4  trial e0, top camera (top, left, right)
tasks/T1/logs/dream/sheets/T1-dream-e1-top.png  a contact sheet of trial e1
```

`trial_file` in `scripts/lib.sh` makes the trial names. On the instance inspect-robots names files itself:
`t1_<id>.json`, frames `~f1~%541-e0~top_cam_000000.npy` (`%54` is "T"). Our task plugin (`phd_cap.harness.task`) gives
them the task's name. `scripts/pull.sh` renames what it copies.

# Conventions

- Confirm before adding a production dependency.
- Smallest working change first.
- One branch per phase, named by version (`v0.1-skeleton`), merged after review.
- Commits: imperative subject, body says why.
- Write documentation only when asked. Keep `docs/` for what the user asks to document.
- Never commit `.env`, keys, tokens or `logs/`.
- Docs and comments: straight quotes, no em dashes, no emojis, no semicolons, sentence case headings.
