"""A calibrated camera image: from a world point to a pixel, and from a pixel back to a ray, a point on a plane, or a
point seen from two views.

A :class:`View` is one image with the camera's pose and intrinsics at the moment it was taken. The pose is in the ROS
optical convention, as Isaac Lab reports it (``quat_w_ros``): the camera looks along its +z, with +x to the image's
right and +y down, which is OpenCV's camera frame too. Views are to be built from what ``yam_arena_rec`` publishes
(``live_frames``) outside this package, so this module needs nothing from the simulator. OpenCV projects, undistorts and
triangulates, SciPy turns quaternions into rotations.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True, eq=False)
class View:
    """One camera image and the camera as it was: ``rot`` turns camera axes into world axes, ``pos`` is the optical
    centre in the world frame (metres), ``k`` the intrinsics at the image's size."""

    rgb: np.ndarray  # (height, width, 3) uint8
    pos: np.ndarray  # (3,)
    rot: np.ndarray  # (3, 3) camera to world
    k: np.ndarray  # (3, 3)

    def __post_init__(self) -> None:  # floats, as OpenCV needs, whatever the caller passed
        for name in ("pos", "rot", "k"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))

    @classmethod
    def from_pose(cls, rgb, pos, rot_xyzw, k) -> View:
        """A view from a quaternion as Isaac Lab gives it, (x, y, z, w): SciPy's order too."""
        rot = Rotation.from_quat(rot_xyzw).as_matrix()
        return cls(np.asarray(rgb), np.asarray(pos, dtype=float), rot, np.asarray(k, dtype=float))

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        return int(self.rgb.shape[1]), int(self.rgb.shape[0])

    @property
    def world_to_camera(self) -> tuple[np.ndarray, np.ndarray]:
        """OpenCV's extrinsics: ``R`` and ``t`` with a point in camera axes being ``R @ world + t``."""
        r = self.rot.T
        return r, -r @ self.pos

    @property
    def projection(self) -> np.ndarray:
        """The 3x4 matrix ``K [R | t]`` from homogeneous world points to homogeneous pixels."""
        return self.k @ np.column_stack(self.world_to_camera)

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) to pixels (N, 2) as (u right, v down), and their depth along the optical axis (N,).
        OpenCV projects a point behind the camera too: its depth is 0 or less, and its pixel means nothing."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        r, t = self.world_to_camera
        uv, _ = cv2.projectPoints(points, cv2.Rodrigues(r)[0], t, self.k, None)
        return uv.reshape(-1, 2), points @ r[2] + t[2]

    def rays(self, uv) -> np.ndarray:
        """The world direction (N, 3), of unit length, from the optical centre through each pixel (N, 2)."""
        normalized = cv2.undistortPoints(np.asarray(uv, dtype=float).reshape(-1, 1, 2), self.k, None).reshape(-1, 2)
        directions = np.column_stack([normalized, np.ones(len(normalized))]) @ self.rot.T
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def on_plane(self, uv, z: float) -> np.ndarray:
        """Where each pixel's ray meets the horizontal plane at height ``z`` (N, 3). NaN for a ray that runs parallel
        to the plane or meets it behind the camera."""
        rays = self.rays(uv)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - self.pos[2]) / rays[:, 2]
        t = np.where(np.isfinite(t) & (t > 0), t, np.nan)  # a parallel ray gives inf, or nan on the camera's plane
        return self.pos + rays * t[:, None]


def triangulate(a: View, uv_a, b: View, uv_b) -> tuple[np.ndarray, float]:
    """The world point that pixel ``uv_a`` of view ``a`` and pixel ``uv_b`` of view ``b`` both see (OpenCV's linear
    triangulation), and the larger of its reprojection errors in the two views (pixels): small when the views agree.
    NaN and inf when the rays do not meet in front of both cameras (parallel rays, or a wrong match)."""
    pixels = [np.asarray(uv, dtype=float).reshape(2, 1) for uv in (uv_a, uv_b)]
    homogeneous = cv2.triangulatePoints(a.projection, b.projection, *pixels)[:, 0]
    if abs(homogeneous[3]) < 1e-12:
        return np.full(3, np.nan), float("inf")
    point = homogeneous[:3] / homogeneous[3]
    errors = []
    for view, pixel in zip((a, b), pixels, strict=True):
        uv, depth = view.project(point)
        if depth[0] <= 0:
            return np.full(3, np.nan), float("inf")
        errors.append(float(np.linalg.norm(uv[0] - pixel.ravel())))
    return point, max(errors)
