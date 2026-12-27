"""Code as Policies (CaP). Everything the paper calls CaP is in this package.

Modules:

- ``perception``: the ``Perception`` protocol, CaP's only view of the world. ``oracle`` and ``vision``
  implement it. A perception may also be ``Oriented``: how a part is turned, for ``pick``'s grip only.
- ``primitives``: the predefined functions a generated program may call (``locate``, ``pick``, ``place``,
  ``move``, ...). Their docstrings are the API section of the prompt.
- ``motion``: primitives to ``yam_arena.demo`` waypoints, with reach and IK checks.
- ``sandbox``: runs a program with only the primitives in scope and records the calls.
- ``policy``: the inspect-robots policy that plays a program.
- ``prompt``, ``examples/``: the prompt and its few-shot programs.
- ``llm``: the Claude call and its cache. The only place a model is called, by ``phd-cap gen`` on the Mac.
- ``dryrun``: a generated program run on simulated layouts before any batch uses it.
- ``codegen``: instruction to one program, repaired only from the dry run's errors.

Imports: the plain-Python ``yam_arena`` modules (constants, demo, ik, station, task_file, urdf) and ``inspect_robots``.
Never ``oracle``, ``vision``, ``harness`` or the simulator.

Keep this ``__init__`` free of imports. ``oracle`` and ``vision`` import ``cap.perception``, and that must not load the
rest of CaP.
"""
