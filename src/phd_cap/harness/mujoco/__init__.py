"""The local simulator: the bimanual YAM and a task file's scene in MuJoCo, on this Mac. Everything MuJoCo is here.

- :mod:`.embodiment`: Inspect Robots embodiment ``yam_mujoco``, with the contract of Isaac Lab-Arena's ``yam_arena``,
  so the same policies, task files and flags run on it. ``-E viewer=true`` shows it live.
- :mod:`.model`: its MJCF, from yam_arena's URDF, the rig and the task file.
- :mod:`.local`: the instance's command for a (task, condition) with ``yam_mujoco``, for ``scripts/local.sh``, whose
  logs go to ``tasks/<task>/logs-mujoco/``.
- :mod:`.meshes`: the SimReady props vendored in ``phd_cap.assets`` as MuJoCo meshes, converted on first use and
  cached in ``~/.cache/phd-cap/mujoco/`` (nothing of it is committed).

MuJoCo's contacts are not PhysX's, so a local run checks that the code works, not how often it succeeds: results come
from the instance only, and nothing outside this package reads a local run. MuJoCo is the dependency group ``mujoco``
(installed by ``uv sync``) and never reaches the instance. Importing this package loads no MuJoCo.
"""
