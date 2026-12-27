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
| `scripts/` | Running on the instance: `sync.sh`, `run.sh`, `pull.sh`, and helpers |
| `tests/` | Offline tests. `test_boundaries.py` runs the import contracts in `pyproject.toml` |
| `PLAN.md`, `REPORT.md` | The working plan, and the threats to validity in full |
| `index.html`, `static/` | The project page. GitHub Pages serves them from here |
| `paper/` | The paper's LaTeX source and figures, and `build_page.py`, which makes the page's generated parts |

## Conditions

| Condition | `--policy` | `-P` | `--embodiment` |
|---|---|---|---|
| Scripted demo (reference) | `yam_scripted` | | `yam_arena`, `object_jitter=0` |
| Dream-1 | `dream` | `model=dreamlabs/dream-1-beta record=false` | `yam_arena` |
| CaP-oracle | `cap` | `perception=oracle` | `yam_arena_rec` |
| CaP-vision | `cap` | `perception=vision` | `yam_arena_rec` |

Dream-1 runs on the stock embodiment. The paper compares Dream-1 with CaP-vision. CaP-oracle only checked the setup.

## Setup

The props take about 400 MB. `GIT_LFS_SKIP_SMUDGE=1 git clone ...` leaves them out, for reading the code only.

```bash
git lfs install && git lfs pull
uv sync
uv run pytest
```

## Running a condition

```bash
scripts/run.sh T1 dream --dry-run      # the exact command, nothing runs
scripts/run.sh T1 dream                # asks first: 10 trials, up to 500 Dream-1 requests
scripts/watch.sh T1 dream              # its trial reports in the browser, also while it runs
scripts/pull.sh T1 dream               # the videos, into tasks/T1/logs/dream/videos/
scripts/analysis.sh T1                 # every run of T1 again, into tasks/T1/results.csv
```

`run.sh` pulls the run's logs into `tasks/T1/logs/dream/` and updates `tasks/T1/results.csv` when the run ends.

Conventions and spending rules: [AGENTS.md](AGENTS.md).

## Credits and licences

- The props in `src/phd_cap/assets/simready/` are NVIDIA's [SimReady assets](https://huggingface.co/datasets/nvidia/simready-assets), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The station, its cameras and the scoring contract come from [yam-isaac-lab-arena](https://github.com/kairosiann/yam-isaac-lab-arena). `src/phd_cap/harness/mujoco/embodiment.py` follows its `inspect_embodiment.py`.
- The page is built on the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template), adopted from the [Nerfies](https://nerfies.github.io) page. The page's code is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The paper, its text, the images and the videos are not.
