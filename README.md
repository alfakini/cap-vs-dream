# Code as Policies Versus a World Action Model

Code, data and project page of "Code as Policies Versus a World Action Model: A Paired Comparison on Simulated Pick-and-Place", by Alan R. Fachini (UDESC and Zion Robotics), João Pedro Girardi (UDESC) and Douglas Wildgrube Bertol (UDESC).

- Page, with the videos of all 120 trials: https://alanfachini.com/cap-vs-dream/
- Paper: [static/pdfs/paper.pdf](static/pdfs/paper.pdf)

The paper compares Code as Policies (CaP) and Dream-1 on the bimanual I2RT YAM arms in Isaac Lab-Arena.

Dream-1 is a world action model: it maps camera images and an instruction to joint actions. In CaP, a language model writes a Python program against a small robot API, and the program drives the arms. This repository holds our CaP, the harness both run on, the task scenes and the analysis. Dream-1's policy comes from
[inspect-robots-dream](https://github.com/kairosiann/inspect-robots-dream).

## Layout

| Path | |
|---|---|
| `src/phd_cap/cap/` | Code as Policies: the predefined functions, motion, sandbox, prompt, policy |
| `src/phd_cap/oracle/` | Perception from exact simulator state (privileged) |
| `src/phd_cap/vision/` | Perception from camera images |
| `src/phd_cap/harness/` | Shared by every policy: the experiment commands, SimReady props, the recording embodiment |
| `src/phd_cap/analysis/` | Logs to trials, statistics and the results CSVs |
| `src/phd_cap/assets/` | The SimReady props the tasks use (Git LFS), so no run downloads anything |
| `tasks/experiments.toml` | The tasks (T1 to T6, variants of one scene) and the conditions (policies) |
| `tasks/T1/` | T1, the 9-volt battery into the picking bin with four blocks as distractors: `task.py` (run by every condition), `demo.py` (the scripted demo), the CaP programs (`cap_oracle.py`, `cap_vision.py`), `results.csv` (one row per trial), `logs/` (not committed) |
| `scripts/` | Running the experiments, on the instance or locally |
| `tests/` | Offline tests. `test_boundaries.py` runs the import contracts in `pyproject.toml` |
| `index.html`, `static/` | The project page. GitHub Pages serves them from here |
| `paper/` | The paper's LaTeX source and figures, and `build_page.py`, which makes the page's generated parts |

## Conditions

| Condition | `--policy` | `-P` | `--embodiment` |
|---|---|---|---|
| Scripted demo (`demo`), a reference | `yam_scripted` | | `yam_arena`, `object_jitter=0` |
| Dream-1 (`dream`) | `dream` | `model=dreamlabs/dream-1-beta record=false rows_per_request=16` | `yam_arena` |
| CaP-oracle (`cap`) | `cap` | `perception=oracle` | `yam_arena_rec` |
| CaP-vision (`cap_vision`) | `cap` | `perception=vision` | `yam_arena_rec` |

Dream-1 runs on the stock embodiment. The paper compares Dream-1 with CaP-vision. CaP-oracle only checked the setup.

## Setup

On a Mac, with [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/):

```bash
brew install git-lfs gum jq ffmpeg
git lfs install && git lfs pull
uv sync           # Python 3.12, the development tools and MuJoCo
uv run pytest     # offline: no simulator on a GPU, no API key
```

The props take about 400 MB on disk. `GIT_LFS_SKIP_SMUDGE=1 git clone ...` leaves them out, for reading the code only.

## What runs where, and what it costs

| | Runs on | Needs | Costs |
|---|---|---|---|
| Tests | this machine | nothing else | free |
| `scripts/analysis.sh` | this machine | the runs' logs | free |
| `scripts/local.sh`, the scripted demo only | this machine, in MuJoCo | nothing else | free |
| `phd-cap gen`, Claude writes a task's program | this machine | `ANTHROPIC_API_KEY` | Claude API |
| `scripts/run.sh`, the paper's trials | a GPU instance, in Isaac Lab-Arena | the instance, and Dream-1's credentials for `dream` | the instance, billed by the hour, and for 10 `dream` trials up to 2,230 Dream-1 requests (T1 to T4), 4,480 (T6) or 5,980 (T5) |

- **Settings:** copy `.env.example` to `.env`. It holds the API key and `BREV_INSTANCE`, the name of the [Brev](https://brev.nvidia.com) instance. The scripts also need Brev's command line tool, `brev`, logged in: it writes the ssh alias they use.
- **The instance:** it needs an NVIDIA RTX GPU and [yam-isaac-lab-arena](https://github.com/kairosiann/yam-isaac-lab-arena) installed. The scripts expect it in `/data/IsaacLab-Arena`, a path written in `scripts/lib.sh` and `scripts/remote-run.sh`.
- **Dream-1:** its client reads its own credentials, from `~/.dreamlabs/credentials` on the instance. The run also needs `inspect-robots-live` there, or `live_view = false` in `tasks/experiments.toml`.
- **SAM 3.1:** CaP-vision asks a local service, which `scripts/sam3.sh setup` and `start` prepare. Its checkpoint is gated on Hugging Face, so setup needs `HUGGINGFACE_API_KEY` in `.env`.
- MuJoCo's contacts are not PhysX's. A local run checks the code, not the success rate, and never goes into `results.csv`.

## Running a condition

A run is a task and a condition: `T1 dream`, `T3 cap_vision`.

```bash
scripts/local.sh T1 demo --viewer      # the scripted demo in MuJoCo, watched live
scripts/run.sh T1 dream --dry-run      # the exact command, nothing runs
scripts/run.sh T1 dream --tag mine     # asks first: 10 trials, up to 2,230 Dream-1 requests
scripts/watch.sh T1 dream --tag mine   # its trial reports in the browser, also while it runs
scripts/pull.sh T1 dream --tag mine    # the videos, into tasks/T1/logs/dream-mine/videos/
scripts/analysis.sh T1 dream --tag mine   # its rows of tasks/T1/results.csv again
```

When a run ends, `run.sh` pulls its logs into `tasks/T1/logs/dream-mine/` and updates `tasks/T1/results.csv`, replacing the rows with the same condition and tag. Without a `--tag`, those are the paper's rows. Every script prints its options with `--help`.

| Script | |
|---|---|
| `run.sh`, `local.sh` | One run on the instance, or the scripted demo in MuJoCo |
| `watch.sh`, `pull.sh`, `run-sheet.sh` | Follow a run, copy its log and videos, make contact sheets of its trials |
| `analysis.sh` | Logs to `results.csv` and `tasks/report.html` |
| `sync.sh`, `remote-run.sh` | Copy the repository to the instance, run a detached job there. `run.sh` calls both |
| `sam3.sh` | The SAM 3.1 service |
| `capture.sh`, `overlay.py`, `vision_benchmark.py` | Camera frames of development layouts, the objects' boxes drawn on them, and how well SAM 3.1 finds each part |
| `vendor_simready.py` | Copy SimReady props into `phd_cap.assets` |
| `report_assets.py` | Tables and figures from the logs. The paper's and the page's scripts use its readers |

The trial logs are not in the repository, so `analysis.sh`, `report_assets.py`, `paper/figures/make_figures.py` and most of `paper/build_page.py` run only where they are.

## Results and names

- `tasks/<task>/results.csv` has one row per trial. The paper counts the untagged `dream` and `cap_vision` runs with seed 0, and a `retry` trial in place of each of the four Dream-1 trials that errored: those have `scored` False and no `task_score`. `status` is the whole run's, not the trial's.
- `cause` and `perception_error` in `results.csv` are not the causes the paper gives. They come from the trial's last failed call and perception's latest answers (`src/phd_cap/analysis/failures.py`). The paper sorts CaP's 19 failures with `classify` in `scripts/report_assets.py`, which looks first for a pick of a wrongly named part anywhere in the trial. So `results.csv` has 9 `wrong_object` where the paper has 13 wrong names.
- A trial is the run and its epoch, counted from 0: `T1-dream-e0` is the first. The epoch and the seed give the layout, so `e0` is the same layout for Dream-1 and CaP.
- Seed 0 has the evaluated layouts. They were not held out: a first round on them led to changes in the scene and in both methods' settings, as the paper says. The camera perception was developed on seed 1, and `capture.sh` refuses seed 0.
- Claude wrote each program through `phd-cap gen`, before its runs. The camera programs were generated a second time after a pilot, and `tasks/<task>/gen/` keeps the requests and answers of both. No run calls the language model.

## Rules the code keeps

- `cap` sees the world only through `cap.perception`, which `oracle` and `vision` implement. `vision` never reaches the simulator, so exact object states cannot leak into it. The contracts are in `pyproject.toml` (`[tool.importlinter]`), and `uv run lint-imports` and the tests check them.
- Every condition of a task runs with the same flags, from `tasks/experiments.toml`, except what a condition overrides there.
- A task file is loaded by path and its sha256 is the task's revision, so each one carries its own copy of the bin and the scoring helpers.
- Pushing to `main` publishes the project page. Its files are plain git, since GitHub Pages does not serve Git LFS. `paper/build_page.py` generates the text between its `build:` comments.

## Credits and licences

The code is under the [MIT licence](LICENSE): `src/`, `scripts/`, `tasks/`, `tests/` and the Python files in `paper/`. Some parts have other terms:

- The props in `src/phd_cap/assets/simready/` are NVIDIA's [SimReady assets](https://huggingface.co/datasets/nvidia/simready-assets), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files are unchanged, without the thumbnails and the second copies of the textures. The `.mdl` shaders have NVIDIA's BSD 3-clause terms in their headers.
- The station, its cameras and the scoring contract come from [yam-isaac-lab-arena](https://github.com/kairosiann/yam-isaac-lab-arena), most of it ported from [YAM-inspect-Isaac](https://github.com/ttpierson/YAM-inspect-Isaac) by Thomas Pierson. `src/phd_cap/harness/mujoco/embodiment.py` follows its `inspect_embodiment.py`, and about 30 lines are the same, marked in the file. Neither repository has a licence yet, so ours does not cover those lines.
- The page is built on the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template), adopted from the [Nerfies](https://nerfies.github.io) page. The page's code is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The paper, its text, the images and the videos are not. `static/css/bulma.min.css` is [Bulma](https://bulma.io) 0.9.1, under the MIT licence.
