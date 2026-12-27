"""Vision perception: object poses from camera images only.

Like Dream-1, it sees only the cameras. Its images are larger (1280x720, against 320x176 for Dream-1), as
``tasks/experiments.toml`` says.

Modules:

- ``camera``: a calibrated camera image (``View``): world points to pixels, pixels to rays and to a plane,
  and a point seen from two views, on OpenCV and SciPy.
- ``segment``: the detector, SAM 3.1 masks for a phrase, as a client of a local service.
- ``perception``: ``VisionPerception``.

Imports: ``phd_cap.cap.perception``, and the ``yam_arena`` modules constants and station (camera calibration). Never
``oracle``, ``harness``, the rest of ``cap``, or the simulator.
"""
