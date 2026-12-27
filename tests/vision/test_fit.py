"""A box, its outline in a view and the fit, against numbers worked out by hand.

The perception's tests (test_perception.py) draw their masks with ``fit.outline`` itself, so they would not notice a
box turned the wrong way or corners in the wrong place: drawn and fitted with the same mistake, the two agree. Here
the corners and the pixels come from the test's own arithmetic."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from phd_cap.vision.camera import View
from phd_cap.vision.fit import Box, fit_box, mask_outline, outline, outline_gap, whole

F, CX, CY = 500.0, 200.0, 150.0  # the lens of the camera below, for a 400x300 image


def overhead(height: float, x: float = 0.0, y: float = 0.0) -> View:
    """A camera ``height`` above the point (x, y) of the plane z = 0, looking straight down: the image's right is
    the world's +x and its down the world's -y. A point (X, Y, Z) is then at depth ``height - Z``, on the pixel
    ``(CX + F (X - x) / depth, CY - F (Y - y) / depth)``."""
    rot = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # right, down, forward (ROS optical)
    k = np.array([[F, 0.0, CX], [0.0, F, CY], [0.0, 0.0, 1.0]])
    return View(np.zeros((300, 400, 3), np.uint8), np.array([x, y, height]), rot, k)


def by_rows(points) -> list[tuple[float, ...]]:
    return sorted(tuple(round(float(v), 6) for v in point) for point in points)


def test_a_box_turned_a_quarter_lies_with_its_length_along_y():
    box = Box(np.array([1.0, 2.0]), np.array([0.4, 0.2, 0.1]), math.pi / 2, 0.5)
    expected = [(1 + dx, 2 + dy, z) for z in (0.5, 0.6) for dx in (-0.1, 0.1) for dy in (-0.2, 0.2)]
    assert by_rows(box.corners()) == by_rows(expected)
    assert box.centre == pytest.approx((1.0, 2.0, 0.55)) and box.world_size == pytest.approx((0.2, 0.4, 0.1))


def test_a_positive_turn_is_anticlockwise_seen_from_above():
    """Turned 30 degrees, the corner at the end of its length and on its left goes to (0.2 cos 30 - 0.1 sin 30,
    0.2 sin 30 + 0.1 cos 30) from the centre. Turned the other way it would be at (0.223, -0.013)."""
    box = Box(np.array([0.0, 0.0]), np.array([0.4, 0.2, 0.1]), math.radians(30), 0.0)
    corner = (0.2 * math.cos(math.pi / 6) - 0.05, 0.1 + 0.1 * math.cos(math.pi / 6))  # (0.1232, 0.1866)
    assert any(c[:2] == pytest.approx(corner) for c in box.corners())
    spread = box.corners().max(axis=0) - box.corners().min(axis=0)
    assert spread == pytest.approx((0.4464, 0.3732, 0.1), abs=1e-4)  # c L + s W, s L + c W
    assert box.world_size == pytest.approx(spread)


def test_a_boxs_outline_from_straight_above_is_its_top_face():
    """A 40 x 20 x 10 cm box under a camera 1.1 m up: its top is 1 m away, so 200 x 100 pixels around the centre, and
    its bottom, farther, falls inside that."""
    box = Box(np.array([0.0, 0.0]), np.array([0.4, 0.2, 0.1]), 0.0, 0.0)
    assert by_rows(outline(overhead(1.1), box)) == [(100, 100), (100, 200), (300, 100), (300, 200)]
    aside = overhead(1.1, x=0.1)  # the camera 10 cm to the box's right: the box is 50 pixels to the left at its top
    assert outline(aside, box)[:, 0].min() == pytest.approx(CX + F * (-0.2 - 0.1) / 1.0)
    assert outline(overhead(0.05), box) is None  # the camera inside the box: corners behind it


def test_the_gap_between_two_outlines_is_their_mean_distance_each_way():
    def square(half):
        return np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=float)

    assert outline_gap(square(50), square(50)) == pytest.approx(0.0, abs=1e-9)
    # One 10 inside the other. From the inner one every point is 10 away. From the outer one the middle 80 of each
    # 100 are 10 away, and the 10 at each end are sqrt(100 + t^2) from the inner corner, t from 0 to 10: 11.48 on
    # average. So (10 + (0.8 x 10 + 0.2 x 11.48)) / 2 = 10.15.
    assert outline_gap(square(40), square(50)) == pytest.approx(10.15, abs=0.05)
    assert outline_gap(square(50), square(40)) == pytest.approx(outline_gap(square(40), square(50)))


def test_a_masks_outline_runs_through_its_corner_pixels_centres_and_needs_three_pixels():
    mask = np.zeros((40, 60), bool)
    mask[10:20, 30:50] = True
    assert by_rows(mask_outline(mask)) == [(30.5, 10.5), (30.5, 19.5), (49.5, 10.5), (49.5, 19.5)]
    assert mask_outline(np.zeros((40, 60), bool)) is None
    two = np.zeros((40, 60), bool)
    two[5, 5:7] = True
    assert mask_outline(two) is None


def test_a_mask_is_whole_when_it_touches_no_border():
    inside = np.zeros((40, 60), bool)
    inside[10:20, 30:50] = True
    assert whole(inside) and not whole(np.zeros((40, 60), bool))
    for rows, columns in ((0, slice(30, 50)), (39, slice(30, 50)), (slice(10, 20), 0), (slice(10, 20), 59)):
        cut = inside.copy()
        cut[rows, columns] = True
        assert not whole(cut)


def drawn(view: View, xy, sides, yaw: float) -> np.ndarray:
    """The mask of a box standing on z = 0, drawn from the test's own corners and the pinhole of :func:`overhead`."""
    length, width, height = sides
    c, s = math.cos(yaw), math.sin(yaw)
    pixels = []
    for z in (0.0, height):
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x = xy[0] + a * length / 2 * c - b * width / 2 * s
            y = xy[1] + a * length / 2 * s + b * width / 2 * c
            depth = view.pos[2] - z
            pixels.append((CX + F * (x - view.pos[0]) / depth, CY - F * (y - view.pos[1]) / depth))
    mask = np.zeros(view.rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 1)
    return mask.astype(bool)


def test_the_fit_finds_a_box_where_it_is_and_turned_the_way_it_is():
    """Seen from the side, so that its near wall shows and the view tells its height from its distance."""
    view = overhead(0.8, x=-0.08, y=0.05)
    mask = drawn(view, (0.05, -0.04), (0.20, 0.10, 0.06), math.radians(30))
    assert whole(mask)
    box = fit_box([(view, mask)], 0.0)
    assert box.xy == pytest.approx((0.05, -0.04), abs=0.005)
    assert math.degrees(box.yaw) == pytest.approx(30, abs=3)  # not -30
    assert box.sides[:2] == pytest.approx((0.20, 0.10), abs=0.01) and box.gap < 1.0
    assert box.sides[2] == pytest.approx(0.06, abs=0.02)  # one view trades some height for depth


def test_a_mask_cut_off_by_the_images_border_is_not_fitted():
    view = overhead(0.8)
    mask = drawn(view, (0.26, 0.0), (0.20, 0.10, 0.06), 0.0)  # its far end is beyond the image's right edge
    assert mask[:, -1].any() and fit_box([(view, mask)], 0.0) is None
    assert fit_box([(view, np.zeros_like(mask))], 0.0) is None
