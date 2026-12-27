"""A calibrated view: world points to pixels and back, to a plane, and from two views."""

from __future__ import annotations

import numpy as np
import pytest
from yam_arena.station import TABLE_TOP as TABLE_Z

from phd_cap.vision.camera import View, triangulate

K = [[780.0, 0.0, 640.0], [0.0, 780.0, 360.0], [0.0, 0.0, 1.0]]
BLANK = np.zeros((720, 1280, 3), np.uint8)

# T1's top camera, development seed 1, epoch 0, as yam_arena_rec published it at 1280x720 (harness.capture). On that
# image the battery's centre is at about pixel (618, 506): checked by eye on the overlay of its box.
TOP_CAM = {
    "pos": [-0.16649487614631653, -0.008999999612569809, 1.691820502281189],
    "rot_xyzw": [-0.6830132007598877, 0.6830132007598877, -0.18301084637641907, 0.18301084637641907],
    "k": [[784.3912353515625, 0.0, 636.7788696289062], [0.0, 783.4447021484375, 355.75262451171875], [0, 0, 1.0]],
}
BATTERY = [0.15153542160987854, 0.013963710516691208, 0.7741270065307617]


def looking_down(pos, pitch_deg):
    """A camera at ``pos`` facing +x, pitched down by ``pitch_deg`` (ROS optical axes: z forward, x right, y down)."""
    p = np.radians(pitch_deg)
    forward = np.array([np.cos(p), 0.0, -np.sin(p)])
    right = np.array([0.0, -1.0, 0.0])  # facing +x, the image's right is the world's -y
    down = np.cross(forward, right)
    return View(BLANK, np.asarray(pos, float), np.column_stack([right, down, forward]), np.asarray(K))


def test_the_published_pose_puts_the_battery_where_it_is_in_the_image():
    view = View.from_pose(BLANK, TOP_CAM["pos"], TOP_CAM["rot_xyzw"], TOP_CAM["k"])
    uv, depth = view.project([BATTERY])
    assert uv[0] == pytest.approx([618, 506], abs=2) and depth[0] == pytest.approx(0.954, abs=0.01)


def test_a_pixel_s_ray_passes_through_the_point_it_shows():
    view = looking_down([-0.2, 0.0, 1.2], 45)
    points = np.array([[0.3, 0.1, 0.75], [0.2, -0.15, 0.8], [0.45, 0.0, 0.76]])
    uv, depth = view.project(points)
    assert (depth > 0).all()
    towards = (points - view.pos) / np.linalg.norm(points - view.pos, axis=1, keepdims=True)
    assert view.rays(uv) == pytest.approx(towards, abs=1e-9)


def test_a_pixel_on_the_table_comes_back_to_its_point_on_the_table():
    view = looking_down([-0.2, 0.0, 1.2], 45)
    points = np.array([[0.3, 0.1, TABLE_Z], [0.1, -0.2, TABLE_Z]])
    uv, _ = view.project(points)
    assert view.on_plane(uv, TABLE_Z) == pytest.approx(points, abs=1e-9)


def test_a_ray_that_never_meets_the_plane_in_front_gives_nan():
    view = looking_down([0.0, 0.0, 1.2], 45)
    above = view.project([[0.5, 0.0, 1.5]])[0]  # a pixel looking up, above the horizon
    assert np.isnan(view.on_plane(above, TABLE_Z)).all()


def test_a_point_behind_the_camera_has_no_depth():
    view = looking_down([0.0, 0.0, 1.2], 45)
    assert view.project([[-1.0, 0.0, 1.2]])[1][0] < 0


def test_two_views_of_a_point_triangulate_to_it_and_say_how_well_they_agree():
    top, wrist = looking_down([-0.2, 0.0, 1.2], 45), looking_down([0.2, 0.05, 1.0], 80)
    point = np.array([0.32, 0.04, 0.79])
    found, error = triangulate(top, top.project([point])[0], wrist, wrist.project([point])[0])
    assert found == pytest.approx(point, abs=1e-6) and error == pytest.approx(0.0, abs=1e-3)
    off = [triangulate(top, top.project([point])[0] + [0, dv], wrist, wrist.project([point])[0])[1] for dv in (5, 10)]
    assert 0.5 < off[0] < off[1] < 10  # pixels off in one view: the point fits neither exactly, more as it is more off


def test_rays_that_do_not_meet_in_front_of_both_cameras_do_not_triangulate():
    a, b = looking_down([0.0, 0.0, 1.0], 45), looking_down([0.0, 0.5, 1.0], 45)
    found, error = triangulate(a, [[640, 360]], b, [[640, 360]])  # parallel: they meet at infinity
    assert np.isnan(found).all() and error == float("inf")
    found, error = triangulate(a, [[640, 300]], b, [[640, 420]])  # they cross behind the cameras
    assert np.isnan(found).all() and error == float("inf")


def test_a_pose_s_quaternion_is_x_y_z_w():
    assert View.from_pose(BLANK, [0, 0, 0], [0, 0, 0, 1], K).rot == pytest.approx(np.eye(3))
    quarter = View.from_pose(BLANK, [0, 0, 0], [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)], K)  # 90 degrees about z
    assert quarter.rot @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-12)
