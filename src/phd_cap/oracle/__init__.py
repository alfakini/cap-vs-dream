"""Oracle perception: exact object poses read from the simulator.

It is privileged information, so CaP with the oracle is an upper bound, and the paper says so.

Modules, with the version that adds them:

- ``perception`` (v0.3): ``OraclePerception``. It maps a phrase from the program ("9-volt battery") to a scene object
  through the task's alias list in ``tasks/experiments.toml``, and returns that object's pose and size from the live
  states that ``harness`` publishes. ``locate_noise`` puts each loose object's x and y off by a Gaussian error, fixed
  for the trial. Since v0.7 it also tells ``pick`` how a part is turned (``footprint``, from the state's orientation
  and the box the task file declares), outside the prompt.
- ``audit`` (v0.10): ``Audit``, another perception's answers checked against the exact state as it gives them, for
  the trial's log. CaP with the cameras runs with it, and the analysis reads it to tell a failure the cameras caused.

Imports: ``phd_cap.cap.perception``, ``phd_cap.harness``, and the ``yam_arena`` modules constants and task_file. Never
``vision``, the rest of ``cap``, or the simulator directly.
"""
