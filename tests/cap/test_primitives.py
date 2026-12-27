"""The primitives' contract: what they return, in which situation, and what they leave unmoved."""

from __future__ import annotations

import numpy as np
import pytest
from yam_arena import station

from phd_cap.cap import motion, sandbox
from phd_cap.cap.perception import Footprint, Located, UnknownObject
from phd_cap.cap.primitives import INSIDE_MARGIN, Result, Skills

TOP = station.TABLE_TOP
BATTERY_SIZE = (0.0175, 0.027, 0.0534)  # T1's 9-volt battery, standing
BIN_SIZE = (0.2275, 0.275, 0.136)  # the tasks' picking bin


def box(x, y, size):
    return Located(pos=np.array([x, y, TOP + size[2] / 2]), size=np.array(size))


class Scene:
    """Perception over a dict of objects."""

    def __init__(self, **objects):
        self.known = objects

    def locate(self, name):
        try:
            return self.known[name]
        except KeyError:
            raise UnknownObject(name) from None

    def objects(self, kind):
        return [name for name in self.known if kind in name]


class Body:
    """Records the motions, and reports the gripper as the test scripts it: a list of openings, one per reading."""

    bases = station.BASES

    def __init__(self, grips=()):
        self.played, self.grips = [], list(grips)

    def play(self, arm, waypoints):
        self.played.append((arm, [w.label for w in waypoints]))

    def grip(self, arm):
        return self.grips.pop(0) if self.grips else 0.3  # holding the battery

    def pose(self, arm, joints, duration):
        self.played.append((arm, ["folded" if tuple(joints) == motion.FOLDED else "ready"]))


def skills(body=None, **objects):
    objects = objects or {
        "battery": box(0.19, -0.02, BATTERY_SIZE),
        "bin": box(0.415, 0.0, BIN_SIZE),
    }
    return Skills(Scene(**objects), body or Body(), TOP)


def test_locate_returns_the_perceived_position_and_size():
    found = skills().locate("battery")
    assert found.pos == pytest.approx([0.19, -0.02, TOP + 0.0267]) and found.size[2] == pytest.approx(0.0534)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.locate("ghost"),
        lambda s: s.pick("ghost"),
        lambda s: s.move("ghost", 0.05, 0.0),
        lambda s: s.is_inside("ghost", "bin"),
        lambda s: s.is_inside("battery", "ghost"),
    ],
    ids=["locate", "pick", "move", "is_inside-the-object", "is_inside-the-container"],
)
def test_an_unknown_name_raises_for_every_primitive_that_takes_one(call):
    body = Body()
    with pytest.raises(UnknownObject):
        call(skills(body))
    assert body.played == []  # and nothing moved


def test_placing_on_an_unknown_name_raises_and_the_part_stays_in_the_hand():
    s = skills()
    s.pick("battery")
    with pytest.raises(UnknownObject):
        s.place("ghost")
    assert s.held is not None and s.held.name == "battery"


def test_pick_closes_checks_the_fingers_then_lifts():
    body = Body()
    s = skills(body)
    assert s.pick("battery") == Result(True, "done")
    assert body.played == [("right", ["to the object", "descend", "close", "settle"]), ("right", ["lift"])]
    assert s.held is not None and s.held.arm == "right" and s.held.hang == pytest.approx(0.0534 / 3 + 0.013)


def test_before_an_arm_moves_the_other_one_stands_clear_if_it_has_moved():
    """An arm stays where it let go, over the bin: the left one would hit it reaching in."""
    body = Body()
    s = skills(
        body,
        right_part=box(0.19, -0.10, (0.02, 0.02, 0.02)),
        left_part=box(0.19, 0.10, (0.02, 0.02, 0.02)),
        bin=box(0.415, 0.0, BIN_SIZE),
    )
    assert s.pick("right_part").ok and s.place("bin").ok
    body.played.clear()
    assert s.pick("left_part").ok
    assert body.played[0] == ("right", ["back out", "stand clear"]) and body.played[1][0] == "left"
    assert s.place("bin").ok and s.pick("right_part").ok  # in the bin now, so picked from there, by the right arm
    assert ("left", ["back out", "stand clear"]) in body.played


def test_an_arm_that_does_all_the_work_never_stands_clear():
    body = Body()
    s = skills(body)
    for _ in range(2):
        assert s.pick("battery").ok and s.place("bin").ok
    assert all("stand clear" not in labels for _, labels in body.played)


def test_pick_with_nothing_between_the_fingers_backs_off_and_says_so():
    body = Body(grips=[0.0])
    s = skills(body)
    assert s.pick("battery") == Result(False, "empty_grasp")
    assert [labels for _, labels in body.played][-1] == ["open", "back up"]
    assert s.held is None


def test_pick_that_loses_the_object_in_the_lift_says_empty_grasp():
    s = skills(Body(grips=[0.3, 0.0]))
    assert s.pick("battery") == Result(False, "empty_grasp") and s.held is None


def test_pick_with_a_full_hand_moves_nothing():
    body = Body()
    s = skills(body)
    s.pick("battery")
    moved = len(body.played)
    assert s.pick("battery") == Result(False, "holding") and len(body.played) == moved


def test_pick_of_what_is_out_of_reach_or_too_wide_moves_nothing():
    body = Body()
    s = skills(body, far=box(1.5, 0.0, (0.04, 0.04, 0.04)), slab=box(0.2, 0.0, (0.2, 0.2, 0.05)))
    assert s.pick("far") == Result(False, "unreachable")
    assert s.pick("slab") == Result(False, "too_wide")
    assert body.played == []


def test_place_carries_checks_the_fingers_lowers_and_lets_go():
    body = Body()
    s = skills(body)
    s.pick("battery")
    body.played.clear()
    assert s.place("bin") == Result(True, "done")
    # Carried in front of the bin's front wall first, then straight in over it.
    assert body.played == [("right", ["carry", "carry"]), ("right", ["lower", "release", "retreat", "settle"])]
    assert s.held is None


def test_place_without_a_pick_moves_nothing():
    body = Body()
    assert skills(body).place("bin") == Result(False, "not_holding") and body.played == []


def test_place_of_what_slipped_away_in_the_carry_says_dropped():
    s = skills(Body(grips=[0.3, 0.3, 0.0]))
    s.pick("battery")
    assert s.place("bin") == Result(False, "dropped") and s.held is None


def test_place_out_of_the_pickers_reach_moves_nothing_and_keeps_holding():
    """The oracle's place, as the docstring its programs were generated from says. With the cameras it puts the part
    back (test_with_the_cameras_a_place_out_of_reach_puts_the_part_back_where_it_was_picked_and_frees_the_hand)."""
    body = Body()
    s = skills(body, far=box(1.5, 0.0, (0.1, 0.1, 0.02)), battery=box(0.19, -0.02, BATTERY_SIZE))
    s.pick("battery")
    body.played.clear()
    assert s.place("far") == Result(False, "unreachable") and body.played == [] and s.held is not None


def test_place_at_a_position_needs_no_object():
    body = Body()
    s = skills(body)
    s.pick("battery")
    assert s.place((0.25, -0.05)).ok


def test_move_is_a_pick_then_a_place_at_the_shifted_position():
    body = Recorder()
    s = skills(body)
    assert s.move("battery", 0.05, -0.03).ok
    assert [labels[0] for _, labels in body.played] == ["to the object", "lift", "carry", "lower"]
    (release,) = (w for _, waypoints in body.waypoints for w in waypoints if w.label == "release")
    assert release.pos[:2] == pytest.approx((0.19 + 0.05, -0.02 - 0.03))  # let go 5 cm ahead and 3 cm to the right
    assert skills(Body(grips=[0.0])).move("battery", 0.05, 0.0) == Result(False, "empty_grasp")


def test_is_inside_looks_at_the_footprint_and_the_top():
    inside = box(0.4, 0.05, BATTERY_SIZE)
    s = skills(battery=inside, bin=box(0.415, 0.0, BIN_SIZE), out=box(0.19, 0.0, (0.02, 0.02, 0.05)))
    assert s.is_inside("battery", "bin") is True
    assert s.is_inside("out", "bin") is False
    lifted = Located(pos=np.array([0.4, 0.05, TOP + 0.25]), size=np.array([0.02, 0.02, 0.05]))
    assert skills(battery=lifted, bin=box(0.415, 0.0, BIN_SIZE)).is_inside("battery", "bin") is False


def test_is_inside_wants_the_centre_as_far_inside_the_walls_as_the_tasks_score_it():
    """The task files' INSIDE_MARGIN: a centre over the footprint but within 12 mm of a wall is not inside."""
    from yam_arena.task_file import load

    from phd_cap.harness.runs import TASKS

    margins = {load(path).module.INSIDE_MARGIN for path in TASKS.glob("T*/task.py")}
    assert margins == {INSIDE_MARGIN}
    bin_ = box(0.415, 0.0, BIN_SIZE)
    wall = 0.275 / 2
    for offset, inside in [(wall - INSIDE_MARGIN - 0.001, True), (wall - INSIDE_MARGIN + 0.001, False), (wall, False)]:
        part = box(0.415, offset, BATTERY_SIZE)
        assert skills(battery=part, bin=bin_).is_inside("battery", "bin") is inside, offset
        mirrored = box(0.415, -offset, BATTERY_SIZE)
        assert skills(battery=mirrored, bin=bin_).is_inside("battery", "bin") is inside, -offset


def test_a_program_that_polls_forever_keeps_a_bounded_trace():
    s = skills()
    sandbox.run("for _ in range(1500):\n    locate('battery')", s.api())
    assert len(s.trace) == 1000 and s.dropped == 500


def test_a_program_through_the_api_records_its_calls_and_results():
    s = skills()
    outcome = sandbox.run("p = pick('battery')\nif p.ok:\n    place('bin')\nlocate('ghost')", s.api())
    assert outcome.status == "error" and "UnknownObject" in outcome.error
    assert [(e["call"], e.get("result")) for e in s.trace] == [
        ("pick", {"ok": True, "reason": "done"}),
        ("place", {"ok": True, "reason": "done"}),
        ("locate", None),
    ]
    assert s.trace[0]["args"] == ["battery"] and "error" in s.trace[2]
    assert not any("seen" in e for e in s.trace)  # a perception that is not audited adds nothing


class AuditedScene(Scene):
    """Perception that records each answer for the log, as ``oracle.audit`` does: here only the name asked."""

    def __init__(self, **objects):
        super().__init__(**objects)
        self.records = []

    def locate(self, name):
        self.records.append({"locate": name})
        return super().locate(name)

    def audit(self):
        out, self.records = self.records, []
        return out


def test_with_an_audited_perception_each_call_keeps_the_answers_given_while_it_ran():
    scene = AuditedScene(battery=box(0.19, -0.02, BATTERY_SIZE), bin=box(0.415, 0.0, BIN_SIZE))
    s = Skills(scene, Body(), TOP)
    outcome = sandbox.run("objects('battery')\npick('battery')\nplace('bin')\nlocate('ghost')", s.api())
    assert outcome.status == "error"
    listed, picked, placed, ghost = s.trace
    assert "seen" not in listed  # no answer was recorded while it ran
    assert picked["seen"] and {r["locate"] for r in picked["seen"]} == {"battery"}
    assert {"locate": "bin"} in placed["seen"]
    assert ghost["seen"] == [{"locate": "ghost"}] and "error" in ghost  # the answer that raised is kept too
    assert scene.records == []  # every answer went to the call that asked


def test_objects_asks_perception_and_is_recorded_like_every_call():
    s = skills(battery=box(0.19, 0.0, (0.02, 0.02, 0.05)), bin=box(0.4, 0.0, (0.2, 0.2, 0.1)))
    assert s.objects("battery") == ["battery"] and s.objects("fuse") == []
    outcome = sandbox.run("names = objects('bin')\nprint(names)", s.api())
    assert outcome.status == "finished" and outcome.output == ["['bin']"]
    assert s.trace[-1]["call"] == "objects" and s.trace[-1]["result"] == ["bin"]


class TurnedScene(Scene):
    """Perception that also knows how each object is turned (as the oracle does)."""

    def __init__(self, outlines, **objects):
        super().__init__(**objects)
        self.outlines = outlines

    def footprint(self, name):
        return self.outlines.get(name)


class Recorder(Body):
    """Keeps the waypoints themselves."""

    def __init__(self):
        super().__init__()
        self.waypoints = []

    def play(self, arm, waypoints):
        super().play(arm, waypoints)
        self.waypoints.append((arm, list(waypoints)))


def test_pick_grips_a_turned_part_across_its_narrow_side_and_squares_it_as_it_lifts():
    """The multimeter turned 0.6 rad: the fingers close across its 51 mm side at that turn, and the wrist turns to a
    quarter turn of its own while it lifts, so the part is carried square to the table's axes."""
    import math

    turn = 0.6
    c, s = abs(math.cos(turn)), abs(math.sin(turn))
    aabb = (c * 0.106 + s * 0.051, s * 0.106 + c * 0.051, 0.026)
    body = Recorder()
    scene = TurnedScene(
        {"multimeter": Footprint(yaw=turn, size=np.array([0.106, 0.051]))},
        multimeter=box(0.15, -0.10, aabb),
        bin=box(0.34, 0.0, BIN_SIZE),
    )
    skills = Skills(scene, body, TOP)
    assert skills.pick("multimeter").ok
    (_, grab), (_, lift) = body.waypoints
    assert math.cos(2 * (grab[2].yaw - turn)) == pytest.approx(1.0)  # closing across its own y, the narrow side
    up, turned = lift  # straight up, then the turn, clear of the table
    assert up.yaw == grab[2].yaw and up.pos == turned.pos and up.label == turned.label == "lift"
    assert turned.yaw in (0.0, math.pi / 2)  # the right arm's two quarter turns
    assert skills.held.yaw == turned.yaw
    expected = [0.106, 0.051] if turned.yaw == 0.0 else [0.051, 0.106]  # its narrow side across the fingers
    assert skills.held.size[:2] == pytest.approx(expected)
    assert skills.place("bin").ok
    assert all(w.yaw == turned.yaw for _, ws in body.waypoints[2:] for w in ws)


def test_a_perception_without_footprints_grips_by_the_world_aligned_box():
    body = Recorder()
    s = skills(body)
    assert s.pick("battery").ok
    assert all(w.yaw == 0.0 for _, ws in body.waypoints for w in ws)  # across y, as the box fits that way


def test_place_lets_the_next_part_go_clear_of_the_parts_already_in_the_bin():
    """The first lands in the middle, and the second where it has the most room from the first, not on top of it."""
    battery = BATTERY_SIZE
    body = Recorder()
    scene = Scene(one=box(0.15, -0.10, battery), two=box(0.15, -0.20, battery), bin=box(0.34, 0.0, BIN_SIZE))
    s = Skills(scene, body, TOP)

    def let_go():
        release = next(w for _, ws in reversed(body.waypoints) for w in ws if w.label == "release")
        return np.array(release.pos[:2])

    assert s.pick("one").ok and s.place("bin").ok
    first = let_go()
    assert first == pytest.approx([0.34, 0.0])
    scene.known["one"] = box(*first, battery)  # it lies where it was let go
    assert s.pick("two").ok and s.place("bin").ok
    assert np.max(np.abs(let_go() - first) - np.array(battery[:2])) > 0.03  # well clear of the first


def test_an_arm_backs_out_over_the_bins_front_wall_before_it_picks_again():
    """Straight from over the bin to a part beside it, the open fingers would cross the bin's side wall."""
    body = Recorder()
    battery = BATTERY_SIZE
    s = Skills(
        Scene(one=box(0.15, -0.05, battery), two=box(0.30, -0.25, battery), bin=box(0.34, 0.0, BIN_SIZE)),
        body,
        TOP,
    )
    assert s.pick("one").ok and s.place("bin").ok
    released = body.waypoints[-1][1][-1].pos
    body.waypoints.clear()
    assert s.pick("two").ok
    (_, (out,)), (_, grab) = body.waypoints[:2]
    assert out.label == "back out" and out.pos[1] == released[1] and out.pos[0] < 0.34 - 0.2275 / 2
    assert grab[0].label == "to the object"
    body.waypoints.clear()
    assert s.place((0.2, -0.2)).ok and s.pick("one").ok  # let go on the table: nothing to back out of
    assert all(w.label != "back out" for _, ws in body.waypoints for w in ws)


# -- a perception that looks with the wrist cameras (vision) ---------------------------------------------------------


class LookingScene(Scene):
    """A scene whose objects a look measures again: what the wrist camera sees is ``after``, and the looks are kept."""

    def __init__(self, after=None, unnamed=(), **objects):
        super().__init__(**objects)
        self.after, self.looks, self.unnamed = after or {}, [], [np.array(xy) for xy in unnamed]
        self.kept = 0  # the views kept for a look
        self.moves: list = []  # what moved() was told

    def keep_view(self):
        self.kept += 1

    def drop_view(self):
        self.kept = 0

    def look(self, phrase, arm):
        self.looks.append((phrase, arm))
        self.known.update(self.after)

    def moved(self, name, at):
        self.moves.append((name, at))
        self.known[name] = at

    def candidates(self):
        return list(self.unnamed)


def test_a_looking_perception_looks_at_the_part_before_the_grasp_and_the_grasp_follows_what_it_saw():
    body = Body()
    seen = box(0.20, -0.03, BATTERY_SIZE)  # a centimetre off what the top camera said
    scene = LookingScene({"battery": seen}, battery=box(0.19, -0.02, BATTERY_SIZE))
    s = Skills(scene, body, TOP)
    assert s.pick("battery") == Result(True, "done")
    assert scene.looks == [("battery", "right")]
    folds = [("left", ["ready"]), ("left", ["folded"]), ("right", ["ready"]), ("right", ["folded"])]
    assert body.played[:4] == folds  # both arms out of the top camera's view before it measures
    assert body.played[4:7] == [  # then the arm that picks: back to the ready pose, a look, the grasp
        ("right", ["ready"]),
        ("right", ["look", "hold still"]),
        ("right", ["to the object", "descend", "close", "settle"]),
    ]


def test_the_view_is_kept_for_a_look_before_the_arm_moves_out_over_the_object_and_dropped_before_it_moves_on():
    """Over the object, the arm hides it from the top camera: the look, and what the pick asks after it, measure with
    the view from before. Once the arm moves on, the cameras' views stand for themselves again."""
    order = []

    class Watched(LookingScene):
        def keep_view(self):
            order.append("kept")

        def drop_view(self):
            order.append("dropped")

    class Moving(Body):
        def play(self, arm, waypoints):
            order.append(waypoints[0].label)
            super().play(arm, waypoints)

    scene = Watched(battery=box(0.19, -0.02, BATTERY_SIZE))
    assert Skills(scene, Moving(), TOP).pick("battery").ok
    assert order[order.index("kept") :][:4] == ["kept", "look", "dropped", "to the object"]
    assert order[: order.index("kept")] == ["dropped", "dropped"]  # each arm folded out of the view, a motion too


def test_a_look_that_measures_the_part_far_from_where_it_looked_saw_another_one_and_the_grip_keeps_the_first():
    """T6: over a spark plug the arm hid it, and the look measured the orange fuse, 50 cm away and out of the arm's
    reach. The pick said "unreachable". The grip now goes where the plug was measured before the look."""
    body = Recorder()
    plug = box(0.10, -0.16, (0.079, 0.016, 0.014))
    fuse = box(0.19, -0.34 + 0.5, (0.06, 0.03, 0.03))  # on the other side of the table
    scene = LookingScene({"spark plug": fuse}, **{"spark plug": plug})
    assert Skills(scene, body, TOP).pick("spark plug") == Result(True, "done")
    (grab,) = (w for _, ws in body.waypoints for w in ws if w.label == "descend")
    assert grab.pos[:2] == pytest.approx(plug.pos[:2])
    near = box(0.11, -0.17, (0.079, 0.016, 0.014))  # a centimetre or two off: the look's measure wins, as before
    body = Recorder()
    assert Skills(LookingScene({"spark plug": near}, **{"spark plug": plug}), body, TOP).pick("spark plug").ok
    (grab,) = (w for _, ws in body.waypoints for w in ws if w.label == "descend")
    assert grab.pos[:2] == pytest.approx(near.pos[:2])


def test_with_the_cameras_a_place_out_of_reach_puts_the_part_back_where_it_was_picked_and_frees_the_hand():
    """T5: the left arm took the orange fuse for a battery and could not reach the batteries' box. Its hand stayed
    full, and every pick after it said "holding". With the cameras it now sets the part back down where it lifted it."""
    body = Recorder()
    part = box(0.19, 0.02, BATTERY_SIZE)
    scene = LookingScene(battery=part, other=box(0.19, -0.10, BATTERY_SIZE), far=box(1.5, 0.0, (0.1, 0.1, 0.02)))
    s = Skills(scene, body, TOP)
    assert s.pick("battery").ok
    body.waypoints.clear()
    assert s.place("far") == Result(False, "unreachable") and s.held is None
    (release,) = (w for _, ws in body.waypoints for w in ws if w.label == "release")
    assert release.pos[:2] == pytest.approx(part.pos[:2])  # down where it was picked up
    assert [name for name, _ in scene.moves] == ["battery"] and "battery" not in s.placed
    assert s.pick("other") == Result(True, "done")  # the hand is free


def test_is_inside_looks_only_at_an_object_in_or_near_the_container():
    body = Body()
    scene = LookingScene(
        battery=box(0.19, -0.30, BATTERY_SIZE),  # far out on the table: answered at once
        fuse=box(0.34, 0.02, (0.03, 0.06, 0.03)),  # in the bin: looked at first
        bin=box(0.415, 0.0, BIN_SIZE),
    )
    s = Skills(scene, body, TOP)
    assert not s.is_inside("battery", "bin") and scene.looks == []
    assert all(labels in (["ready"], ["folded"]) for _, labels in body.played)  # it only cleared the view
    assert s.is_inside("fuse", "bin") and [p for p, _ in scene.looks] == ["fuse"]


def test_the_oracle_never_looks():
    body = Body()
    s = skills(body)
    s.pick("battery")
    assert all("look" not in labels for _, labels in body.played)


def test_a_name_the_cameras_do_not_find_is_looked_for_at_the_unnamed_objects_until_found():
    body = Body()
    plug = box(0.20, -0.05, (0.079, 0.016, 0.014))
    scene = LookingScene({"spark plug": plug}, unnamed=[(0.15, 0.10), (0.20, -0.05)])
    s = Skills(scene, body, TOP)
    assert s.locate("spark plug").pos == pytest.approx(plug.pos)  # found at the first look: the look reveals it
    assert scene.looks == [("spark plug", "left")]  # the first candidate, on the left
    with pytest.raises(UnknownObject):
        Skills(LookingScene(unnamed=[(0.15, 0.10)]), Body(), TOP).locate("relay")  # looked for, never found


def test_the_search_skips_what_lies_on_an_arm_base():
    plug = box(0.20, -0.05, (0.079, 0.016, 0.014))
    on_base = (0.007, -0.30)  # what SAM calls a small object on the right arm's base plate: the robot
    scene = LookingScene({"spark plug": plug}, unnamed=[on_base, (0.20, -0.05)])
    assert Skills(scene, Body(), TOP).locate("spark plug").pos == pytest.approx(plug.pos)
    assert len(scene.looks) == 1  # the plug at once, not the base first


def test_place_tells_a_tracking_perception_where_it_let_the_object_go():
    moved = []

    class TrackingScene(Scene):
        def moved(self, name, at):
            moved.append((name, at))

    body = Body()
    s = Skills(
        TrackingScene(battery=box(0.19, -0.02, BATTERY_SIZE), bin=box(0.34, 0.0, BIN_SIZE)),
        body,
        TOP,
    )
    assert s.pick("battery").ok and s.place("bin").ok
    ((name, at),) = moved
    assert name == "battery" and at.pos[:2] == pytest.approx((0.34, 0.0))  # the middle of the empty bin
    assert at.bottom == pytest.approx(TOP + motion.RELEASE_GAP)  # let go just above the table the bin stands on


def test_a_name_looked_for_everywhere_is_not_looked_for_again():
    body = Body()
    scene = LookingScene(unnamed=[(0.15, 0.10), (0.20, -0.05)])
    s = Skills(scene, body, TOP)
    with pytest.raises(UnknownObject):
        s.locate("relay")
    assert [p for p, _ in scene.looks] == ["relay", "relay"]  # each candidate once
    with pytest.raises(UnknownObject):
        s.locate("relay")
    assert len(scene.looks) == 2  # given up on: no more looks


def test_place_and_the_oracle_never_fold_the_arms():
    body = Body()
    s = skills(body)
    s.pick("battery")
    s.place("bin")
    assert all("folded" not in labels for _, labels in body.played)
