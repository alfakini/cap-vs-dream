"""Harness: what every policy shares (Dream-1, CaP, the scripted demo). It knows nothing about CaP.

Modules, with the version that adds them:

- ``experiments`` (v0.2): reads ``tasks/experiments.toml`` (pydantic models) and builds the inspect-robots command
  for a task and a condition, so every condition runs with the same flags.
- ``runs`` (v0.2): run names (``<task>-<condition>[-<tag>]``) and their log folders, on this Mac and on the instance.
  The standard library only, so the analysis can use it.
- ``task`` (v0.2): the inspect-robots task plugin ``phd_cap`` (``--task phd_cap -T name=T1 ...``), so a run's log and
  trials carry our task's name instead of ``adhoc`` and ``scene-0``. Registered in pyproject.toml.
- ``progress`` (v0.2): which trial a run is in, from inspect-robots' live snapshots, for ``scripts/run.sh``. The
  standard library only: it runs on the instance.
- ``simready`` (v0.2): ``SimReady``, NVIDIA SimReady props in a task file, from the files in ``phd_cap.assets``.
- ``embodiment`` (v0.3): ``yam_arena_rec``, the ``yam_arena`` embodiment plus a trace of object states every N steps,
  and the handle to the live states that ``oracle`` reads. It only reads: physics and rendering are unchanged. CaP
  runs on it. Dream-1 runs on the stock ``yam_arena``.
- ``jitter`` (v0.7): seeded resets also turn a task file's loose parts about the vertical, by its ``YAW_JITTER``,
  on both ``yam_arena`` embodiments (a hook on yam_arena's reset, which every task file installs by importing it) and
  in the MuJoCo twin.
- ``hooks`` (v0.10): ``when_imported``, which patches a yam_arena module as it is imported (it needs Isaac Sim, which
  starts inside yam_arena). ``simready``, ``jitter`` and ``embodiment`` hook yam_arena through it.
- ``capture`` (v0.10): camera frames of development layouts, with the cameras' poses and the objects' exact states,
  for building and checking the vision perception (``scripts/capture.sh``).
- ``mujoco`` (v0.3.1): everything MuJoCo, kept apart. ``yam_mujoco``, the ``yam_arena`` contract in MuJoCo, so a
  task's runs work on this Mac (``scripts/local.sh``) before they go to the instance, and the props as MuJoCo meshes.
  It checks code, not success rates, and no other module reads its runs.

The only package that may import the simulator (Isaac Sim, Isaac Lab, Omniverse, USD, MuJoCo) and any ``yam_arena``
module.
Imports ``assets``. Never imports ``cap``, ``oracle`` or ``vision``.
"""
