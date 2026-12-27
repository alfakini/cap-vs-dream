"""The audit: a perception's answers passed on unchanged, each recorded with the object it really was."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from yam_arena import station, task_file

from phd_cap.analysis.failures import judge
from phd_cap.cap import sandbox
from phd_cap.cap.perception import Audited, Footprint, Located, Looking, Oriented, PerTrial, Tracking, UnknownObject
from phd_cap.cap.primitives import Skills
from phd_cap.oracle.audit import Audit
from phd_cap.oracle.perception import OraclePerception
from phd_cap.vision.camera import View
from phd_cap.vision.fit import Box, outline
from phd_cap.vision.perception import VisionPerception
from phd_cap.vision.segment import Mask


def state(x, y, size=(0.02, 0.03, 0.05)):
    size = np.array(size, dtype=float)
    pos = np.array([x, y, 0.75 + size[2] / 2])
    zero = np.zeros(3)
    return task_file.ObjectState(pos, np.array([0, 0, 0, 1.0]), zero, zero, pos - size / 2, pos + size / 2)


# T5's scene, as its task file names it: its batteries are called "battery 1" and "battery 2", as vision names the
# first two batteries it finds
STATES = {
    "picking_bin": state(0.34, 0.0, (0.23, 0.27, 0.14)),
    "small_box": state(0.40, -0.33, (0.18, 0.22, 0.11)),
    "orange_fuse": state(0.08, -0.05),
    "white_fuse": state(0.20, -0.20),
    "battery_1": state(0.08, -0.43),
    "battery_2": state(0.24, -0.43),
}
NAMES = {
    "picking_bin": ("picking_bin", "bin"),
    "small_box": ("small_box",),
    "orange_fuse": ("orange_fuse", "mega fuse"),
    "white_fuse": ("white_fuse",),
    "battery_1": ("battery_1",),
    "battery_2": ("battery_2",),
}


def truth():
    return OraclePerception(NAMES, lambda: STATES, fixed=["picking_bin", "small_box"])


def at(x, y):
    return Located(np.array([x, y, 0.775]), np.array([0.02, 0.03, 0.05]))


class Cameras:
    """A perception with every optional protocol, answering from ``answers`` and logging what it is asked."""

    def __init__(self, answers, kinds=None):
        self.answers, self.kinds, self.asked = answers, kinds or {}, []

    def locate(self, name):
        self.asked.append(("locate", name))
        if name not in self.answers:
            raise UnknownObject(name)
        return self.answers[name]

    def objects(self, kind):
        return list(self.kinds.get(kind, []))

    def footprint(self, name):
        self.asked.append(("footprint", name))
        return Footprint(0.5, np.array([0.03, 0.02]))

    def keep_view(self):
        self.asked.append(("keep_view",))

    def drop_view(self):
        self.asked.append(("drop_view",))

    def look(self, phrase, arm):
        self.asked.append(("look", phrase, arm))

    def candidates(self):
        return [np.array([0.1, 0.1])]

    def moved(self, name, at):
        self.asked.append(("moved", name))

    def start_trial(self, trial):
        self.asked.append(("start_trial", trial))


def test_answers_pass_through_and_each_is_recorded_with_the_object_nearest_it():
    answer = at(0.085, -0.05)  # half a centimetre from the orange fuse
    audit = Audit(Cameras({"orange fuse": answer}), truth())
    assert audit.locate("orange fuse") is answer
    (record,) = audit.audit()
    assert record == {
        "locate": "orange fuse",
        "pos": [0.085, -0.05, 0.775],
        "is": "orange fuse",
        "away": pytest.approx(0.005),
        "meant": ["orange fuse"],
        "off": pytest.approx(0.005),
    }
    assert audit.audit() == []  # taken once


def test_a_name_objects_gave_means_any_object_of_its_kind_even_where_the_task_uses_the_same_name():
    """Vision's "battery 1" is the first battery SAM found, whichever battery the task file calls battery_1."""
    cameras = Cameras({"battery 1": at(0.24, -0.43)}, kinds={"battery": ["battery 1", "battery 2"]})
    audit = Audit(cameras, truth())
    assert audit.objects("battery") == ["battery 1", "battery 2"]
    audit.locate("battery 1")
    listed, located = audit.audit()
    assert listed == {"objects": "battery", "names": ["battery 1", "battery 2"], "meant": ["battery 1", "battery 2"]}
    assert located["is"] == "battery 2" and located["meant"] == ["battery 1", "battery 2"]
    assert located["off"] == pytest.approx(0.0)


def test_another_object_taken_for_the_name_is_the_one_nearest_the_answer():
    """T5 in a pilot: SAM called the orange fuse a battery."""
    cameras = Cameras({"battery 3": at(0.08, -0.06)}, kinds={"battery": ["battery 3"]})
    audit = Audit(cameras, truth())
    audit.objects("battery")
    audit.locate("battery 3")
    record = audit.audit()[-1]
    assert record["is"] == "orange fuse" and "orange fuse" not in record["meant"]
    assert record["off"] == pytest.approx(np.hypot(0.0, 0.37), abs=1e-3)  # to the nearer battery


def test_a_box_is_compared_with_the_boxes_and_a_part_with_the_parts():
    bin_at = Located(np.array([0.33, 0.01, 0.82]), np.array([0.27, 0.23, 0.14]))
    audit = Audit(Cameras({"bin": bin_at, "white fuse": at(0.34, 0.0)}), truth())
    audit.locate("bin")
    audit.locate("white fuse")  # at the bin's middle: no part there
    box, part = audit.audit()
    assert box["is"] == "picking bin" and box["container"] is True
    assert box["off"] == pytest.approx(np.hypot(0.01, 0.01), abs=1e-4)  # rounded to a tenth of a millimetre
    assert part["is"] != "picking bin" and "container" not in part and part["away"] > 0.1


def test_an_unknown_answer_is_recorded_with_what_the_name_means_and_raised():
    audit = Audit(Cameras({}), truth())
    with pytest.raises(UnknownObject):
        audit.locate("mega fuse")
    with pytest.raises(UnknownObject):
        audit.locate("red block")
    assert audit.audit() == [
        {"locate": "mega fuse", "found": False, "meant": ["orange fuse"]},
        {"locate": "red block", "found": False, "meant": []},
    ]


def test_an_answer_where_cap_let_the_object_go_is_marked_as_remembered():
    drop = Located(np.array([0.33, 0.02, 0.8]), np.array([0.1, 0.04, 0.04]))
    cameras = Cameras({"white fuse": drop})
    audit = Audit(cameras, truth())
    audit.moved("white fuse", drop)
    audit.locate("white fuse")
    assert audit.audit()[0]["put"] is True and ("moved", "white fuse") in cameras.asked
    cameras.answers["white fuse"] = at(0.2, -0.2)  # measured again, where it is
    audit.locate("white fuse")
    assert "put" not in audit.audit()[0]


def test_it_forwards_every_protocol_and_a_new_trial_forgets_the_last_ones_records_and_names():
    cameras = Cameras({"battery 1": at(0.24, -0.43)}, kinds={"battery": ["battery 1"]})
    audit = Audit(cameras, truth())
    assert all(isinstance(audit, p) for p in (Audited, Oriented, Looking, Tracking, PerTrial))
    assert audit.footprint("battery 1").yaw == 0.5 and audit.candidates()[0] == pytest.approx([0.1, 0.1])
    audit.keep_view()
    audit.look("battery 1", "right")
    audit.drop_view()
    assert cameras.asked[-3:] == [("keep_view",), ("look", "battery 1", "right"), ("drop_view",)]
    audit.objects("battery")
    audit.locate("battery 1")
    audit.start_trial(3)
    assert audit.audit() == [] and cameras.asked[-1] == ("start_trial", 3)
    audit.locate("battery 1")  # not from objects() in this trial: the task's battery_1
    assert audit.audit()[0]["meant"] == ["battery 1"]


def test_a_check_that_fails_is_recorded_and_never_changes_the_answer():
    """The states lack an object the task names (a state not published yet): the program still gets its answer."""
    partial = OraclePerception(NAMES, lambda: {"orange_fuse": STATES["orange_fuse"]})
    answer = at(0.08, -0.05)
    audit = Audit(Cameras({"orange fuse": answer}), partial)
    assert audit.locate("orange fuse") is answer
    (record,) = audit.audit()
    assert record["unchecked"] == "orange fuse" and record["error"].startswith("KeyError")


def test_it_refuses_a_perception_without_every_protocol_and_a_truth_with_noise():
    class Plain:
        def locate(self, name): ...

        def objects(self, kind): ...

    with pytest.raises(TypeError, match="Looking"):
        Audit(Plain(), truth())
    noisy = OraclePerception(NAMES, lambda: STATES, noise=0.02)
    with pytest.raises(ValueError, match="without noise"):
        Audit(Cameras({}), noisy)


# -- end to end: the cameras, the audit, the trace and the verdict --------------------------------------------------

TOP_CAM = {  # T1's top camera, as yam_arena_rec published it (development seed 1, epoch 0)
    "pos": [-0.16649487614631653, -0.008999999612569809, 1.691820502281189],
    "rot_xyzw": [-0.6830132007598877, 0.6830132007598877, -0.18301084637641907, 0.18301084637641907],
    "k": [[784.3912353515625, 0.0, 636.7788696289062], [0.0, 783.4447021484375, 355.75262451171875], [0, 0, 1.0]],
}


class Drawn:
    """A segmenter that answers each phrase with the masks of the boxes ``found`` gives it, drawn in the top camera."""

    def __init__(self, view, found):
        self.view, self.found = view, found

    def find(self, rgb, phrase):
        masks = []
        for box in self.found.get(phrase, []):
            mask = np.zeros(rgb.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, np.round(outline(self.view, box)).astype(np.int32), 1)
            ys, xs = np.nonzero(mask)
            masks.append(Mask(0.9, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), mask.astype(bool)))
        return masks


class Body:
    bases = station.BASES

    def play(self, arm, waypoints): ...

    def grip(self, arm):
        return 0.3

    def pose(self, arm, joints, duration): ...


def test_through_the_cameras_a_part_sam_took_for_another_is_put_down_to_sam():
    """The chain end to end, as in T5's pilot: SAM's mask for "battery" outlines the orange fuse, the vision perception
    fits a box to it, the audit records that the box is the fuse, the trace keeps the record with the call that asked,
    and the analysis puts the failure down to SAM taking another object."""
    top = View.from_pose(np.zeros((720, 1280, 3), np.uint8), TOP_CAM["pos"], TOP_CAM["rot_xyzw"], TOP_CAM["k"])
    fuse = Box(np.array([0.12, -0.05]), np.array([0.103, 0.039, 0.039]), 0.0, station.TABLE_TOP)
    cameras = VisionPerception(lambda: {"top_cam": top}, Drawn(top, {"battery": [fuse]}), station.TABLE_TOP)
    exact = {  # the audit compares x and y only
        "battery": state(0.15, 0.20, (0.0175, 0.027, 0.0534)),
        "orange_fuse": state(0.12, -0.05, (0.103, 0.039, 0.039)),
    }
    truth = OraclePerception({"battery": ("battery",), "orange_fuse": ("orange fuse",)}, lambda: exact)
    skills = Skills(Audit(cameras, truth), Body(), station.TABLE_TOP)
    outcome = sandbox.run("names = objects('battery')\nprint(locate(names[0]).pos)", skills.api())
    assert outcome.status == "finished", outcome.error
    listed, located = skills.trace
    assert listed["seen"] == [{"objects": "battery", "names": ["battery 1"], "meant": ["battery"]}]
    (seen,) = located["seen"]
    assert seen["is"] == "orange fuse" and seen["away"] < 0.01 and seen["meant"] == ["battery"]
    transcript = {"program": "cap_vision.py", "status": "finished", "calls": skills.trace, "audited": True}
    assert judge(transcript, "max_steps", "place") == ("wrong_object", "'battery 1' was the orange fuse")
