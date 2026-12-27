"""Vision perception: object poses from camera images only.

This is the fair counterpart of Dream-1, which also sees only the cameras (and the joint state).

Modules, with the version that adds them:

- ``camera`` (v0.10): a calibrated camera image (``View``): world points to pixels, pixels to rays and to a plane,
  and a point seen from two views, on OpenCV and SciPy.
- ``segment`` (v0.10, to come): the detector, SAM 3.1 masks for a phrase, as a client of a local service.
- ``perception`` (v0.10, to come): ``VisionPerception``.

Imports: ``phd_cap.cap.perception``, and the ``yam_arena`` modules constants and station (camera calibration). Never
``oracle``, ``harness``, the rest of ``cap``, or the simulator.
"""
