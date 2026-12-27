"""The vision perception on a drawn scene: boxes on the table seen through T1's top camera (and a wrist camera looking
down), masks drawn from them, and a stand-in segmenter that returns the masks of the objects a phrase names."""

from __future__ import annotations

import hashlib
import logging
import math

import cv2
import numpy as np
import pytest
from yam_arena.station import TABLE_TOP

from phd_cap.cap.perception import Located, Looking, Oriented, PerTrial, Tracking, UnknownObject
from phd_cap.vision.camera import View
from phd_cap.vision.fit import Box, fit_box, outline
from phd_cap.vision.perception import VisionPerception, agrees, plausible_part
from phd_cap.vision.segment import Mask

TOP_CAM = {  # T1's top camera, as yam_arena_rec published it (development seed 1, epoch 0)
    "pos": [-0.16649487614631653, -0.008999999612569809, 1.691820502281189],
    "rot_xyzw": [-0.6830132007598877, 0.6830132007598877, -0.18301084637641907, 0.18301084637641907],
    "k": [[784.3912353515625, 0.0, 636.7788696289062], [0.0, 783.4447021484375, 355.75262451171875], [0, 0, 1.0]],
}


def frame(view_id: int) -> np.ndarray:
    rgb = np.zeros((720, 1280, 3), np.uint8)
    rgb[0, 0, 0] = view_id  # which view an image is, for the stand-in segmenter
    return rgb


def top_view() -> View:
    return View.from_pose(frame(1), TOP_CAM["pos"], TOP_CAM["rot_xyzw"], TOP_CAM["k"])


def wrist_view(x: float, y: float) -> View:
    """A wrist camera 0.2 m above the table over (x, y), looking straight down."""
    rot = np.column_stack([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    k = np.array([[640.0, 0, 640], [0, 640, 360], [0, 0, 1]])
    return View(frame(2), np.array([x, y, TABLE_TOP + 0.2]), rot, k)


FAINT = 0.25  # the score SAM gives a stretch of table or wall it calls a box (0.22 to 0.3 seen)
STAMP = 20  # bytes of the scene's state stamped in each image's second row (a sha1)


class Scene:
    """Boxes by phrase, and a segmenter that draws their masks in whichever view it is asked about, best score first.
    A box given as ``(box, score)`` has that score, the others 0.9, then 0.1 less for each one after the first of a
    phrase."""

    def __init__(self, objects: dict[str, list[Box | tuple[Box, float]]]) -> None:
        self.objects = objects
        self.views = {1: top_view()}
        self.shown: dict[bytes, dict] = {}  # by stamp: the objects as they were when frames() took that image

    def mask(self, view: View, box: Box) -> np.ndarray:
        m = np.zeros((720, 1280), np.uint8)
        cv2.fillConvexPoly(m, np.round(outline(view, box)).astype(np.int32), 1)
        return m.astype(bool)

    def find(self, rgb: np.ndarray, phrase: str) -> list[Mask]:
        """The masks in the image as it was taken: an image kept from before shows the scene from before."""
        view_id = int(rgb[0, 0, 0])
        view = self.views[view_id]
        objects = self.shown.get(rgb[1, :STAMP, 0].tobytes(), self.objects)
        out = []
        for i, item in enumerate(objects.get((phrase, view_id), objects.get(phrase, []))):
            box, score = item if isinstance(item, tuple) else (item, 0.9 - 0.1 * i)  # a score of its own, or by rank
            m = self.mask(view, box)
            if m.any():
                ys, xs = np.nonzero(m)
                out.append(Mask(score, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), m))
        return sorted(out, key=lambda m: -m.score)

    def frames(self):
        """The views, each image stamped with the scene's state, as a camera's image changes when anything moves."""

        def plain(item):
            box, score = item if isinstance(item, tuple) else (item, None)
            return box.xy.tolist(), box.sides.tolist(), box.yaw, score

        state = repr(sorted((str(k), [plain(b) for b in v]) for k, v in self.objects.items()))
        stamp = np.frombuffer(hashlib.sha1(state.encode()).digest(), np.uint8)
        self.shown[stamp.tobytes()] = {k: list(v) for k, v in self.objects.items()}
        out = {}
        for name, view_id in (("top_cam", 1), ("right_cam", 2)):
            if view_id in self.views:
                view = self.views[view_id]
                rgb = view.rgb.copy()
                rgb[1, : len(stamp), 0] = stamp
                out[name] = View(rgb, view.pos, view.rot, view.k)
        return out


def box(x, y, length, width, height, yaw=0.0):
    return Box(np.array([x, y]), np.array([length, width, height]), yaw, TABLE_TOP)


BIN = box(0.34, 0.0, 0.275, 0.2275, 0.136, math.pi / 2)
SMALL_BOX = box(0.40, -0.33, 0.22, 0.18, 0.105)
BATTERY = box(0.15, 0.014, 0.053, 0.027, 0.0175, 0.3)


def perception(scene: Scene) -> VisionPerception:
    return VisionPerception(scene.frames, scene, TABLE_TOP)


FITTED: dict[bytes, Box | None] = {}  # each fit this file has asked for, by its masks, cameras, height and start


@pytest.fixture(autouse=True)
def fit_each_mask_once(monkeypatch):
    """The perception's fits, each run once for the whole file. The tests draw the same few boxes again and again
    (the bin and the battery through the top camera), and of the 42 fits they ask for 24 repeat one already done,
    at about half a second each. The fit is the real one and keeps no state, so the answer it gave is the answer it
    would give again. Each test gets its own copy of it."""

    def remembered(views, bottom, start=None):
        views = list(views)
        asked = hashlib.sha1(repr((bottom, start and (start.xy.tolist(), start.sides.tolist(), start.yaw))).encode())
        for view, mask in views:
            asked.update(repr(mask.shape).encode())
            for part in (mask, view.pos, view.rot, view.k):
                asked.update(np.ascontiguousarray(part).tobytes())
        key = asked.digest()
        if key not in FITTED:
            FITTED[key] = fit_box(views, bottom, start)
        found = FITTED[key]
        return found and Box(found.xy.copy(), found.sides.copy(), found.yaw, found.bottom, found.gap)

    monkeypatch.setattr("phd_cap.vision.perception.fit_box", remembered)


def test_it_is_a_perception_that_turns_resets_per_trial_and_looks():
    p = perception(Scene({}))
    assert isinstance(p, Oriented) and isinstance(p, PerTrial) and isinstance(p, Looking)


def test_a_part_is_located_and_turned_from_its_mask_in_the_top_camera():
    p = perception(Scene({"battery": [BATTERY], "cardboard box": [BIN]}))
    found = p.locate("the battery")
    assert found.pos[:2] == pytest.approx(BATTERY.xy, abs=0.004)
    footprint = p.footprint("battery")
    assert abs((footprint.yaw - BATTERY.yaw + math.pi / 2) % math.pi - math.pi / 2) < math.radians(3)
    assert sorted(footprint.size) == pytest.approx(sorted(BATTERY.sides[:2]), abs=0.005)


def test_a_container_is_looked_for_as_a_cardboard_box_the_smallest_for_small_and_else_the_largest():
    p = perception(Scene({"cardboard box": [BIN, SMALL_BOX], "battery": [BATTERY]}))
    assert p.locate("cardboard picking bin").pos[:2] == pytest.approx(BIN.xy, abs=0.01)
    assert p.locate("bin").size[2] == pytest.approx(BIN.sides[2], abs=0.02)
    assert p.locate("small box").pos[:2] == pytest.approx(SMALL_BOX.xy, abs=0.01)
    assert p.objects("battery") == ["battery 1"]


def test_a_container_is_never_a_part_and_a_part_never_a_container():
    """Whatever SAM calls them: here it also finds the small box as a battery and the battery as a cardboard box."""
    boxes = [BIN, SMALL_BOX, (BATTERY, 0.88)]  # as sure of the battery as of the boxes: only its size rules it out
    p = perception(Scene({"battery": [BATTERY, SMALL_BOX], "cardboard box": boxes}))
    assert p.objects("battery") == ["battery 1"]
    assert p.locate("battery 1").pos[:2] == pytest.approx(BATTERY.xy, abs=0.004)
    assert p.locate("small box").pos[:2] == pytest.approx(SMALL_BOX.xy, abs=0.01)  # not the battery, smaller still


def test_what_sam_calls_a_small_object_but_stands_too_tall_is_no_part():
    arm = box(0.22, -0.22, 0.10, 0.06, 0.25)  # a link of an arm over the table: small from above, 25 cm tall
    p = perception(Scene({"small object": [RELAY, arm]}))  # "part" finds nothing
    assert p.objects("part") == ["part 1"]
    assert p.locate("part 1").pos[:2] == pytest.approx(RELAY.xy, abs=0.004)


def test_a_speck_is_no_part():
    speck = box(0.22, -0.10, 0.012, 0.010, 0.010)  # a mark on the table, smaller than the smallest part
    p = perception(Scene({"battery": [BATTERY, speck]}))
    assert p.objects("battery") == ["battery 1"]


def test_a_small_part_the_top_camera_fits_short_and_tall_is_still_a_part():
    """T1's 9 V battery (48 x 26 x 17 mm) as the top camera alone fitted it in a pilot: its length went into height."""
    assert plausible_part(box(0.147, 0.013, 0.027, 0.011, 0.028))
    assert plausible_part(box(0.149, 0.014, 0.023, 0.016, 0.055))
    assert not plausible_part(box(0.22, -0.10, 0.012, 0.010, 0.010))  # the speck above


def test_the_same_object_found_twice_is_one_object():
    fuse = box(0.10, 0.10, 0.06, 0.03, 0.03)
    body = box(0.105, 0.10, 0.05, 0.03, 0.03)  # SAM outlines its body too, a piece of it 5 mm off its centre
    p = perception(Scene({"fuse": [fuse, body]}))
    assert p.objects("fuse") == ["fuse 1"]
    assert p.locate("fuse 1").size[:2] == pytest.approx(fuse.world_size[:2], abs=0.005)  # the surer one: the whole


def test_of_two_things_a_name_finds_the_one_near_its_last_sighting_is_it():
    scene = Scene({"battery": [BATTERY]})
    p = perception(scene)
    p.locate("battery")
    scene.objects["battery"] = [box(0.25, -0.15, 0.053, 0.027, 0.0175), BATTERY]  # another one, and SAM is surer of it
    assert p.locate("battery").pos[:2] == pytest.approx(BATTERY.xy, abs=0.004)


def test_instances_keep_their_names_as_they_move():
    fuses = [box(0.10, 0.10, 0.06, 0.03, 0.03), box(0.12, -0.12, 0.10, 0.04, 0.04)]
    scene = Scene({"fuse": fuses})
    p = perception(scene)
    assert p.objects("fuse") == ["fuse 1", "fuse 2"]
    second = p.locate("fuse 2").pos[:2]
    scene.objects["fuse"] = [fuses[1], box(0.13, 0.11, 0.06, 0.03, 0.03)]  # found in the other order, one moved 3 cm
    assert p.objects("fuse") == ["fuse 1", "fuse 2"]
    assert p.locate("fuse 2").pos[:2] == pytest.approx(second, abs=0.004)  # still the long one
    assert p.locate("fuse 1").pos[:2] == pytest.approx([0.13, 0.11], abs=0.004)


def test_a_hidden_object_is_where_it_was_last_seen_and_one_never_seen_is_unknown():
    scene = Scene({"battery": [BATTERY]})
    p = perception(scene)
    seen = p.locate("battery").pos
    scene.objects["battery"] = []  # an arm over it
    assert p.locate("battery").pos == pytest.approx(seen)
    with pytest.raises(UnknownObject):
        p.locate("spark plug")
    with pytest.raises(UnknownObject):
        p.locate("fuse 7")
    p.start_trial(1)  # a new trial forgets
    with pytest.raises(UnknownObject):
        p.locate("battery")


def test_a_look_with_a_wrist_camera_pins_the_height_the_top_camera_trades_for_depth():
    scene = Scene({"battery": [BATTERY]})
    p = perception(scene)
    top_only = abs(p.locate("battery").size[2] - BATTERY.sides[2])
    scene.views[2] = wrist_view(*BATTERY.xy)
    p.look("battery", "right")
    looked = abs(p.locate("battery").size[2] - BATTERY.sides[2])  # the top camera alone again: the look is kept
    assert looked < 0.004 and looked < top_only
    del scene.views[2]
    scene.objects["battery"] = [box(0.20, 0.05, 0.053, 0.027, 0.0175, 0.3)]  # it moved: the top camera's box again
    assert p.locate("battery").pos[:2] == pytest.approx([0.20, 0.05], abs=0.004)


RELAY = box(0.28, 0.10, 0.081, 0.055, 0.030)
PLUG = box(0.20, -0.06, 0.079, 0.016, 0.014, 0.9)


FAR_FUSE = box(0.19, -0.34, 0.06, 0.03, 0.03)  # T6's orange fuse, which SAM called "spark plug" at 0.44


def looked_at_a_hidden_plug(keep: bool):
    """The spark plug measured, the view kept (or not), then a look from over it: the arm hides the plug from the top
    camera, which finds only the orange fuse by its name. The scene, the perception and where it then has the plug."""
    scene = Scene({"spark plug": [PLUG]})
    p = perception(scene)
    p.locate("spark plug")
    if keep:
        p.keep_view()
    scene.objects = {("spark plug", 1): [FAR_FUSE], ("spark plug", 2): [PLUG]}
    scene.views[2] = wrist_view(*PLUG.xy)
    p.look("spark plug", "right")
    return scene, p, p.locate("spark plug").pos[:2]


def test_a_look_measures_with_the_top_cameras_view_from_before_its_own_arm_hid_the_part():
    """T6: over the spark plug, the arm hid it from the top camera, and the look took the orange fuse, 50 cm away, for
    it. The pick then said "unreachable". With the view kept before the arm moved out, the look finds the plug."""
    assert looked_at_a_hidden_plug(keep=False)[2] == pytest.approx(FAR_FUSE.xy, abs=0.004)  # the pilot's look
    _, p, plug = looked_at_a_hidden_plug(keep=True)
    assert plug == pytest.approx(PLUG.xy, abs=0.004) and p.seen["spark plug"].looked


def test_the_view_kept_for_a_look_stands_until_an_arm_moves_on_though_the_top_cameras_image_changes():
    """The simulator steps once more after a motion ends, with the program awake: the top camera's image changes under
    the still arm. A pilot that waited for an unchanged image measured the multimeter again from the covered one."""
    scene, p, _ = looked_at_a_hidden_plug(keep=True)
    scene.objects[("relay", 1)] = [RELAY]  # one more step: the image is not the one the look saw
    assert p.locate("spark plug").pos[:2] == pytest.approx(PLUG.xy, abs=0.004)  # still where the look measured it
    p.drop_view()  # the arm moves on, and the plug was nudged: seen as it is now
    moved = box(0.24, -0.02, 0.079, 0.016, 0.014, 0.9)
    scene.objects = {"spark plug": [moved]}
    del scene.views[2]
    assert p.locate("spark plug").pos[:2] == pytest.approx(moved.xy, abs=0.004)


def test_an_instance_measured_by_its_name_is_logged_as_a_named_object_is(caplog):
    """T5's log said nothing of where "battery 2" was, so which arm took it could only be read off the arms' poses."""
    fuses = [box(0.10, 0.10, 0.06, 0.03, 0.03), box(0.12, -0.12, 0.10, 0.04, 0.04)]
    scene = Scene({"fuse": fuses})
    p = perception(scene)
    log = logging.getLogger("phd_cap.vision")  # it logs to stderr only, not up to the root logger caplog listens to
    log.addHandler(caplog.handler)
    try:
        p.objects("fuse")
        p.locate("fuse 2")
        scene.objects["fuse"] = [fuses[0]]  # the second one hidden now
        p.locate("fuse 2")
    finally:
        log.removeHandler(caplog.handler)
    assert caplog.messages[-2].startswith("'fuse 2': at (0.1") and caplog.messages[-2].endswith("of 2 found")
    assert caplog.messages[-1] == "'fuse 2' not seen now: last seen"


def test_a_kind_sam_does_not_know_is_looked_for_as_small_objects_and_never_a_container():
    scene = Scene({"small object": [RELAY, BATTERY], "cardboard box": [BIN]})  # "part" finds nothing
    p = perception(scene)
    assert p.objects("part") == ["part 1", "part 2"]
    centres = np.array(sorted(tuple(p.locate(n).pos[:2]) for n in ("part 1", "part 2")))
    assert centres == pytest.approx(np.array([BATTERY.xy, RELAY.xy]), abs=0.004)  # by x: the battery, then the relay


def test_the_unnamed_small_objects_are_where_to_look_and_a_close_look_finds_one_by_name():
    scene = Scene({"small object": [RELAY, PLUG, BATTERY], "battery": [BATTERY]})  # "spark plug" finds nothing above
    p = perception(scene)
    p.locate("battery")
    assert np.array(p.candidates()) == pytest.approx(np.array([PLUG.xy, RELAY.xy]), abs=0.004)  # nearest first
    with pytest.raises(UnknownObject):
        p.locate("spark plug")
    scene.views[2] = wrist_view(*PLUG.xy)
    scene.objects[("spark plug", 2)] = [PLUG]  # close by, in the wrist camera's image only, SAM knows it
    p.look("spark plug", "right")
    assert p.locate("spark plug").pos[:2] == pytest.approx(PLUG.xy, abs=0.004)  # the top camera alone: remembered
    assert p.seen["spark plug"].looked


def test_a_part_the_robot_put_down_and_the_cameras_do_not_see_is_where_it_was_put():
    scene = Scene({"battery": [BATTERY]})
    p = perception(scene)
    assert isinstance(p, Tracking)
    p.locate("battery")
    scene.objects["battery"] = []  # down in the bin, out of the cameras' sight
    p.moved("battery", Located(np.array([0.33, 0.02, TABLE_TOP + 0.02]), np.array([0.027, 0.053, 0.0175])))
    assert p.locate("battery").pos[:2] == pytest.approx([0.33, 0.02])  # where it went, not where it was picked
    scene.objects["battery"] = [box(0.34, 0.03, 0.053, 0.027, 0.0175)]  # seen again: measured wins
    assert p.locate("battery").pos[:2] == pytest.approx([0.34, 0.03], abs=0.004)


def test_a_faint_box_is_no_container():
    """Alone in the image, so that it is not the better box beside it that rules it out."""
    wall = box(0.45, -0.2, 0.38, 0.30, 0.10)  # the size of a container
    with pytest.raises(UnknownObject):
        perception(Scene({"cardboard box": [(wall, FAINT)]})).locate("bin")
    assert perception(Scene({"cardboard box": [(wall, 0.6)]})).locate("bin").pos[:2] == pytest.approx(wall.xy, abs=0.01)


def test_a_huge_box_is_no_container():
    table = box(0.45, -0.2, 0.48, 0.30, 0.10)  # a stretch of table SAM is sure is a box, longer than any container
    p = perception(Scene({"cardboard box": [BIN, table]}))
    assert p.locate("bin").pos[:2] == pytest.approx(BIN.xy, abs=0.01)  # the largest that can be one, not the table


def test_a_refinement_agrees_only_when_it_keeps_the_box_in_place_and_in_shape():
    assert agrees(BATTERY, box(0.155, 0.014, 0.055, 0.028, 0.03, 0.3))
    assert not agrees(BATTERY, box(0.12, -0.01, 0.045, 0.014, 0.038))  # moved 3 cm and half as wide


def test_the_bin_is_the_best_scoring_large_box_not_a_faint_larger_one():
    corner = box(0.40, -0.40, 0.33, 0.24, 0.05)  # a stretch of table and wall, as SAM gave it at 0.52
    p = perception(Scene({"cardboard box": [(corner, 0.52), (BIN, 0.94)]}))
    assert p.locate("bin").pos[:2] == pytest.approx(BIN.xy, abs=0.01)


def test_a_part_named_at_a_low_score_is_not_taken_for_it():
    p = perception(Scene({"spark plug": [(RELAY, 0.21)]}))  # another part, faintly
    with pytest.raises(UnknownObject):
        p.locate("spark plug")


def test_what_sam_finds_by_a_kind_is_of_that_kind_even_when_another_kind_finds_it_too():
    """SAM's misnaming is the model's, and the experiment measures it: no rule takes a part from one kind to another."""
    fuse, other = box(0.12, -0.15, 0.10, 0.04, 0.04), box(0.20, 0.10, 0.053, 0.027, 0.0175)
    scene = Scene({"fuse": [(fuse, 0.85), (other, 0.45)], "battery": [(other, 0.74)]})
    p = perception(scene)
    assert p.objects("fuse") == ["fuse 1", "fuse 2"]
    assert p.objects("battery") == ["battery 1"]
    assert p.objects("fuse") == ["fuse 1", "fuse 2"]  # the battery, as SAM's "fuse" finds it, stays fuse 2
