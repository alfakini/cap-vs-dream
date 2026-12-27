"""A part's box from its masks: the box resting at a known height whose outline, seen through each calibrated camera,
best matches the mask's outline in that camera's image.

A mask says which pixels show the part, and a camera model says which ray each pixel is, but one image does not say
how far along the ray the part is. The table does: a part rests on it (or on a container's floor), so its box has six
unknowns, its place on that plane (x, y), its turn about the vertical and its three sides. :func:`fit_box` finds them by
drawing the box's outline (the convex hull of its eight corners, projected) in every view and moving the box until
each outline lies on the matching mask's outline (the convex hull of the mask), with SciPy's Nelder-Mead. One view
from the top camera, pitched about 45 degrees, gives the box with its height and depth partly traded against each
other; adding a wrist camera looking down pins the outline on the table. :class:`Box` is the answer, with the mean
gap between the outlines (pixels) to say how well it fits.

NumPy, SciPy and OpenCV only. Masks and views come from ``segment`` and ``camera``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from phd_cap.vision.camera import View

MIN_SIDE, MAX_SIDE = 0.004, 0.6  # m: what a box's side may be while it is fitted
START_HEIGHT = 0.03  # m: a part's height before the fit, about a fuse's or a battery's
OUTLINE_POINTS = 64  # points sampled along each outline to compare them


@dataclass(frozen=True, eq=False)
class Box:
    """A box resting at height ``bottom``: its centre on the table plane (x, y), its sides (length along its own x,
    width, height), and its turn ``yaw`` about the vertical (rad)."""

    xy: np.ndarray  # (2,)
    sides: np.ndarray  # (3,) length, width, height
    yaw: float
    bottom: float
    gap: float = float("nan")  # the fit's mean distance between the outlines, pixels

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.xy[0], self.xy[1], self.bottom + self.sides[2] / 2])

    @property
    def world_size(self) -> np.ndarray:
        """The sides of its world-aligned bounding box (dx, dy, dz)."""
        c, s = abs(math.cos(self.yaw)), abs(math.sin(self.yaw))
        length, width, height = self.sides
        return np.array([c * length + s * width, s * length + c * width, height])

    def corners(self) -> np.ndarray:
        """Its eight corners in the world frame (8, 3)."""
        length, width, height = self.sides
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        local = np.array([[sx * length / 2, sy * width / 2] for sx in (-1, 1) for sy in (-1, 1)])
        xy = self.xy + local @ np.array([[c, s], [-s, c]])
        return np.array([[x, y, z] for z in (self.bottom, self.bottom + height) for x, y in xy])


def outline(view: View, box: Box) -> np.ndarray | None:
    """The box's outline in the view's image: the convex hull of its projected corners (N, 2), or None when a corner
    is behind the camera."""
    uv, depth = view.project(box.corners())
    if (depth <= 0).any():
        return None
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(float)


def mask_outline(mask: np.ndarray) -> np.ndarray | None:
    """The convex hull of a mask's pixels (N, 2) as (u, v), or None for an empty mask."""
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None or len(points) < 3:
        return None
    return cv2.convexHull(points).reshape(-1, 2).astype(float) + 0.5  # pixel centres


def _along(polygon: np.ndarray, n: int = OUTLINE_POINTS) -> np.ndarray:
    """``n`` points spread evenly along a closed polygon's edges."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    at = np.linspace(0, lengths.sum(), n, endpoint=False)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    i = np.clip(np.searchsorted(starts, at, side="right") - 1, 0, len(polygon) - 1)
    t = (at - starts[i]) / np.where(lengths[i] > 0, lengths[i], 1)
    return polygon[i] + edges[i] * t[:, None]


def _to_edges(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest edge of a closed polygon."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    ab = b - a
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=-1).min(axis=1)


def outline_gap(a: np.ndarray, b: np.ndarray) -> float:
    """The mean distance between two closed outlines, each way (pixels): 0 when they coincide."""
    return float((_to_edges(_along(a), b).mean() + _to_edges(_along(b), a).mean()) / 2)


def start_box(view: View, mask: np.ndarray, bottom: float, height: float = START_HEIGHT) -> Box | None:
    """A first guess from one view: the mask's pixels put on the plane halfway up a part of ``height``, and their
    spread (principal axes) taken for its turn and sides."""
    hull = mask_outline(mask)
    if hull is None:
        return None
    points = view.on_plane(cv2.findNonZero(mask.astype(np.uint8)).reshape(-1, 2) + 0.5, bottom + height / 2)[:, :2]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        return None
    centre = points.mean(axis=0)
    vectors = np.linalg.svd(points - centre, full_matrices=False)[2]
    yaw = math.atan2(vectors[0][1], vectors[0][0])
    along = (points - centre) @ vectors.T
    sides = np.clip(np.percentile(along, 98, axis=0) - np.percentile(along, 2, axis=0), MIN_SIDE, MAX_SIDE)
    return Box(centre, np.array([sides[0], sides[1], height]), yaw, bottom)


def whole(mask: np.ndarray) -> bool:
    """Whether a mask is whole in its image: it does not touch the border, where the object would be cut off."""
    return bool(mask.any()) and not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def fit_box(views: Sequence[tuple[View, np.ndarray]], bottom: float, start: Box | None = None) -> Box | None:
    """The box resting at height ``bottom`` whose outlines best match the masks in all the views (each a view and a
    mask of its image's size), from ``start`` or a guess from the first view with a mask. None when no view has a
    whole mask: one cut off by its image's border would pull the box out of shape.

    Each view's gap is taken relative to its mask's size, so a close view does not outweigh a far one. The first view
    is fitted alone, from two turns and three heights (a tall box seen from one side can look like a short deep one),
    each run briefly and the best one on, and the other views then refine that box."""
    views = [(view, mask) for view, mask in views if whole(mask)]
    if not views:
        return None
    if len(views) > 1:
        first = fit_box(views[:1], bottom, start)
        return None if first is None else _fit(views, bottom, first, many=False)
    return _fit(views, bottom, start, many=True)


def _fit(views: Sequence[tuple[View, np.ndarray]], bottom: float, start: Box | None, many: bool) -> Box | None:
    targets = [
        (view, hull, math.sqrt(cv2.contourArea(hull.astype(np.float32))) or 1.0)
        for view, mask in views
        if (hull := mask_outline(mask)) is not None
    ]
    if not targets:
        return None
    if start is None:
        first = next((view, mask) for view, mask in views if mask_outline(mask) is not None)
        start = start_box(*first, bottom)
        if start is None:
            return None

    def box_of(p: np.ndarray) -> Box:
        return Box(p[:2], np.clip(np.exp(p[3:6]), MIN_SIDE, MAX_SIDE), float(p[2]), bottom)

    def cost(p: np.ndarray) -> float:
        box = box_of(p)
        total = 0.0
        for view, hull, scale in targets:
            drawn = outline(view, box)
            if drawn is None or len(drawn) < 3:
                return 1e6
            total += outline_gap(drawn, hull) / scale
        return total / len(targets)

    def search(p0: np.ndarray, iterations: int):
        simplex = np.vstack([p0, p0 + np.diag(np.r_[0.01, 0.01, 0.3, 0.3, 0.3, 0.3])])
        options = {"initial_simplex": simplex, "maxiter": iterations, "xatol": 1e-4, "fatol": 1e-5}
        return minimize(cost, p0, method="Nelder-Mead", options=options)

    if many:
        starts = [
            np.r_[start.xy, start.yaw + turn, np.log(start.sides[:2]), math.log(height)]
            for turn in (0.0, math.pi / 4)
            for height in sorted({float(start.sides[2]), 0.06, 0.15})
        ]
        best = search(min((search(p0, 300) for p0 in starts), key=lambda r: r.fun).x, 3000)
    else:
        best = search(np.r_[start.xy, start.yaw, np.log(start.sides)], 3000)
    box = box_of(best.x)
    length, width, height = box.sides
    yaw = box.yaw
    if width > length:  # the length along its own x: the longer side
        length, width, yaw = width, length, yaw + math.pi / 2
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2  # a box turned by half a turn is the same box
    drawn = [outline(view, Box(box.xy, np.array([length, width, height]), yaw, bottom)) for view, _, _ in targets]
    gap = float(np.mean([outline_gap(d, hull) for d, (_, hull, _) in zip(drawn, targets, strict=True)]))
    return Box(box.xy, np.array([length, width, height]), yaw, bottom, gap=gap)
