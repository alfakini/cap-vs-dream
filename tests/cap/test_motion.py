"""Grips, arms and release points: the geometry a program never sees."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from yam_arena import station

from phd_cap.cap import motion
from phd_cap.cap.perception import Footprint, Located

TOP = station.TABLE_TOP
BASES = station.BASES


def box(x, y, size, z=None):
    """An object resting on the table, centred over (x, y)."""
    return Located(pos=np.array([x, y, TOP + size[2] / 2 if z is None else z]), size=np.array(size))


BATTERY = box(0.19, 0.0, (0.0175, 0.027, 0.0534))
BLOCK = box(0.13, 0.08, (0.04, 0.04, 0.04))
BIN = box(0.34, 0.0, (0.2275, 0.275, 0.136))  # the tasks' picking bin


def test_a_grasp_holds_the_object_at_a_third_of_its_height_up_to_two_centimetres():
    assert motion.grasp_z(BATTERY) == pytest.approx(TOP + 0.0534 / 3 + 0.013)  # the pad tips 1.8 cm up
    assert motion.grasp_z(BLOCK) == pytest.approx(TOP + 0.04 / 3 + 0.013)
    tall = box(0.2, 0.0, (0.03, 0.03, 0.09))
    assert motion.grasp_z(tall) == pytest.approx(TOP + 0.02 + 0.013)  # never higher than 2 cm


def test_without_a_footprint_the_fingers_close_across_y_unless_the_object_is_too_wide_that_way():
    assert motion.grip_yaw(BATTERY) == 0.0
    wide_in_y = box(0.2, 0.0, (0.03, 0.12, 0.05))
    assert motion.grip_yaw(wide_in_y) == pytest.approx(math.pi / 2)
    assert motion.grip_yaw(box(0.2, 0.0, (0.15, 0.15, 0.05))) is None


@pytest.mark.parametrize("turn", [0.0, 0.4, -1.2, math.pi / 2, 2.8, -math.pi])
def test_with_a_footprint_the_fingers_close_across_its_narrow_side_whichever_way_it_is_turned(turn):
    """Yaw 0 closes the fingers along y: across a part whose narrow side lies along y."""
    narrow_y = Footprint(yaw=turn, size=np.array([0.106, 0.051]))  # the multimeter: its own y is the narrow side
    yaw = motion.grip_yaw(box(0.2, 0.0, (0.1, 0.1, 0.026)), narrow_y)
    assert -math.pi / 2 <= yaw < math.pi / 2
    assert math.cos(2 * (yaw - turn)) == pytest.approx(1.0)  # the same grip as yaw = turn, up to a half turn
    narrow_x = Footprint(yaw=turn, size=np.array([0.0175, 0.027]))  # the battery: its own x is the narrow side
    yaw = motion.grip_yaw(BATTERY, narrow_x)
    assert math.cos(2 * (yaw - turn + math.pi / 2)) == pytest.approx(1.0)
    assert motion.grip_yaw(BATTERY, Footprint(yaw=turn, size=np.array([0.12, 0.10]))) is None  # too wide either way


def test_the_wrist_takes_the_half_turn_of_the_grip_within_a_quarter_of_its_heading():
    """A half turn closes the fingers the same way. The left arm grips a part turned a quarter at -pi/2, which its
    wrist roll reaches, where +pi/2 is past its limit."""
    for arm, xy in (("right", (0.2, -0.1)), ("left", (0.2, 0.1)), ("right", (0.05, -0.1)), ("left", (0.3, 0.3))):
        heading = math.atan2(xy[1] - BASES[arm][1], xy[0] - BASES[arm][0])
        for yaw in np.linspace(-math.pi / 2, math.pi / 2, 7, endpoint=False):
            wrist = motion.wrist_yaw(yaw, BASES[arm], xy)
            assert abs(wrist - heading) <= math.pi / 2 + 1e-9 and math.cos(2 * (wrist - yaw)) == pytest.approx(1.0)
    assert motion.wrist_yaw(math.pi / 2, BASES["right"], (0.2, -0.1)) == math.pi / 2
    assert motion.wrist_yaw(math.pi / 2, BASES["left"], (0.2, 0.1)) == -math.pi / 2
    assert motion.wrist_yaw(0.0, BASES["left"], (0.2, 0.1)) == 0.0


def test_the_wrist_carries_at_the_nearer_of_its_arms_two_quarter_turns():
    assert motion.carry_yaw(0.3, BASES["right"]) == 0.0
    assert motion.carry_yaw(1.0, BASES["right"]) == math.pi / 2
    assert motion.carry_yaw(2.5, BASES["right"]) == math.pi / 2
    assert motion.carry_yaw(-1.0, BASES["left"]) == -math.pi / 2
    assert motion.carry_yaw(-0.5, BASES["left"]) == 0.0


def test_a_carried_part_turns_with_the_wrist_and_lies_square_once_it_has():
    multimeter = box(0.2, 0.0, (0.1, 0.1, 0.026))
    outline = Footprint(yaw=0.5, size=np.array([0.106, 0.051]))
    assert motion.carried_size(multimeter, outline, -0.5) == pytest.approx([0.106, 0.051, 0.026])
    assert motion.carried_size(multimeter, outline, math.pi / 2 - 0.5) == pytest.approx([0.051, 0.106, 0.026])
    assert motion.carried_size(BATTERY, None, 0.0) == pytest.approx(BATTERY.size)  # no footprint: as it was


def test_the_nearest_arm_that_reaches_is_chosen():
    poses = lambda o: [(*o.pos[:2], 0.12 + TOP), (*o.pos[:2], motion.grasp_z(o))]  # noqa: E731
    assert motion.choose_arm(BASES, poses(box(0.19, -0.03, (0.0175, 0.027, 0.0534))), 0.0) == "right"
    assert motion.choose_arm(BASES, poses(box(0.19, 0.03, (0.0175, 0.027, 0.0534))), 0.0) == "left"
    assert motion.choose_arm(BASES, poses(box(1.5, 0.0, (0.04, 0.04, 0.04))), 0.0) is None  # out of reach


def test_each_arm_lets_go_in_the_bins_middle_which_it_reaches_at_the_carry_height():
    for arm in ("right", "left"):
        drop = motion.drop_point(BIN, BATTERY.size, 0.0, 0.033, BASES[arm], TOP, TOP + motion.TRAVEL_HEIGHT)
        assert drop is not None
        (x, y, z), travel_z = drop
        assert (x, y) == pytest.approx(BIN.pos[:2])
        assert z == pytest.approx(TOP + motion.RELEASE_GAP + 0.033)  # the battery's base just above the floor
        assert travel_z == pytest.approx(TOP + motion.TRAVEL_HEIGHT)


def test_a_part_goes_in_where_it_stays_farthest_from_the_parts_already_in_the_bin():
    """Not on top of them: the reachable release point with the most room from what is inside."""
    multimeter = box(0.34, 0.0, (0.106, 0.051, 0.026), z=TOP + 0.015)  # let go in the middle
    travel = TOP + motion.TRAVEL_HEIGHT
    (x, y, _), _ = motion.drop_point(BIN, BATTERY.size, 0.0, 0.033, BASES["right"], TOP, travel, [multimeter])
    room = motion.clearance((x, y), BATTERY.size, [multimeter])
    assert room > 0.03  # well clear of it
    inside = motion._middle_first(BIN, BATTERY.size, 0.0)
    reachable = [
        p
        for p in inside
        if motion.reaches(BASES["right"], (*p, TOP + motion.RELEASE_GAP + 0.033), 0.0)
        and motion.reaches(BASES["right"], (*p, travel), 0.0)
    ]
    assert room == pytest.approx(max(motion.clearance(p, BATTERY.size, [multimeter]) for p in reachable))
    assert motion.clearance((0.3, 0.0), BATTERY.size, []) == math.inf


def test_the_carry_goes_into_a_container_over_its_front_wall():
    """First in front of the front wall (back toward the robot if it starts beside the bin), then straight in."""
    front = BIN.pos[0] - BIN.size[0] / 2
    way = motion.entry(BIN, BATTERY.size, (0.36, -0.04), (0.12, -0.2))
    assert len(way) == 1 and way[0][1] == -0.04 and way[0][0] < front - BATTERY.size[0] / 2
    way = motion.entry(BIN, BATTERY.size, (0.36, -0.04), (0.30, -0.25))  # beside the bin
    assert [y for _, y in way] == [-0.25, -0.04] and all(x < front for x, _ in way)
    waypoints = motion.carry((0.36, -0.04, TOP + 0.05), TOP + 0.12, 0.0, way)
    assert [w.label for w in waypoints] == ["carry"] * 3 and waypoints[-1].pos[:2] == (0.36, -0.04)


def test_a_flat_target_takes_the_object_on_top_and_a_position_takes_it_on_the_table():
    plate = box(0.30, -0.10, (0.18, 0.18, 0.015))
    (x, y, z), _ = motion.drop_point(plate, BLOCK.size, 0.0, 0.033, BASES["right"], TOP, TOP + 0.12)
    assert (x, y) == (0.30, -0.10)
    assert z == pytest.approx(plate.top + motion.ON_TOP_GAP + 0.033)
    (x, y, z), _ = motion.drop_point((0.25, -0.05), BLOCK.size, 0.0, 0.033, BASES["right"], TOP, TOP + 0.12)
    assert (x, y) == (0.25, -0.05) and z == pytest.approx(TOP + motion.ON_TOP_GAP + 0.033)


def test_a_block_on_a_block_is_not_a_container_and_a_bin_is():
    assert not motion.is_container(BLOCK, BLOCK.size)
    assert not motion.is_container(box(0.3, 0.0, (0.18, 0.18, 0.015)), BLOCK.size)  # a plate: lower than the block
    assert motion.is_container(BIN, BATTERY.size)


def test_a_target_out_of_reach_has_no_drop_point():
    far = box(1.2, 0.0, (0.1, 0.1, 0.02))
    assert motion.drop_point(far, BLOCK.size, 0.0, 0.033, BASES["right"], TOP, TOP + 0.12) is None


def test_the_waypoints_close_on_the_object_lift_and_let_go():
    grab = motion.grab(BATTERY, 0.0, TOP + 0.12)
    assert [w.label for w in grab] == ["to the object", "descend", "close", "settle"]
    assert grab[0].pos[2] == pytest.approx(TOP + 0.12) and grab[1].pos[2] == pytest.approx(motion.grasp_z(BATTERY))
    assert motion.lift(BATTERY, 0.0, TOP + 0.12)[0].label == "lift"
    out = motion.release((0.35, -0.04, TOP + 0.05), TOP + 0.12, 0.0)
    assert [w.label for w in out] == ["lower", "release", "retreat", "settle"]


def test_a_turn_of_the_wrist_longer_than_max_turn_is_played_in_steps_the_way_the_wrist_can_go():
    """The plan turns the short way round between waypoints: from +pi/2 to -2.6 rad that is the way past the wrist
    roll's limit, so the turn is split into steps of at most MAX_TURN, each the short way, which together go the long
    way round."""
    start, target = (0.34, -0.05, TOP + 0.12), (0.06, -0.43, TOP + 0.12)
    (one,) = motion.unwind(start, 0.0, [motion.Waypoint(1.5, target, motion.FINGER_OPEN, "to the object", -1.0)])
    assert one.yaw == -1.0 and one.duration == 1.5  # short enough: as it was
    steps = motion.unwind(start, math.pi / 2, [motion.Waypoint(1.5, target, motion.FINGER_OPEN, "to the object", -2.6)])
    assert len(steps) == 2 and steps[-1].yaw == -2.6 and steps[-1].pos == target
    yaws = [math.pi / 2, *(w.yaw for w in steps)]
    assert all(abs(b - a) <= motion.MAX_TURN for a, b in itertools.pairwise(yaws))
    assert sum(w.duration for w in steps) == pytest.approx(1.5) and {w.label for w in steps} == {"to the object"}
    assert steps[0].pos == pytest.approx(np.add(start, target) / 2)


def test_an_arm_backs_out_of_the_bin_over_its_front_wall_then_stands_clear_over_its_own_side_where_it_reaches():
    """Straight back from where it let go, so the open fingers leave over the low front wall, not through a side wall
    (the bin's front wall is at x = 0.30, its side walls at y = +-0.1375)."""
    travel_z = TOP + motion.TRAVEL_HEIGHT
    for arm, base in station.BASES.items():
        at = (0.375, 0.045 * np.sign(base[1]), travel_z)  # over the bin, as far to its side as a release goes
        out, clear = motion.stand_clear(base, at, travel_z)
        assert out.pos[1] == at[1] and out.pos[0] < 0.30 - motion.OPEN_GAP / 2  # out of the bin, not sideways
        assert np.sign(clear.pos[1]) == np.sign(base[1]) and clear.pos[0] == out.pos[0]
        for waypoint in (out, clear):
            assert waypoint.finger == motion.FINGER_OPEN and motion.reaches(base, waypoint.pos, waypoint.yaw), arm


def test_the_look_puts_the_wrist_cameras_view_on_the_part():
    look = motion.look(0.20, -0.03, TOP, yaw=0.0)
    assert look[0].pos == pytest.approx((0.23, -0.03, TOP + motion.LOOK_HEIGHT))  # the camera aims 3 cm back
    turned = motion.look(0.20, -0.03, TOP, yaw=np.pi / 2)
    assert turned[0].pos[:2] == pytest.approx((0.20, 0.0))  # turned with the grip
