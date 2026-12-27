"""Oracle perception: phrases to objects, and noise (an error in x and y per loose object, fixed for a trial)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from yam_arena import task_file

from phd_cap.cap.perception import UnknownObject, is_kind, normalize, same_word
from phd_cap.oracle.perception import OraclePerception, kinds_of, names_of, shapes_of

T1 = Path(__file__).resolve().parents[2] / "tasks" / "T1" / "task.py"


def state(pos, size):
    pos, size = np.array(pos, dtype=float), np.array(size, dtype=float)
    zero = np.zeros(3)
    return task_file.ObjectState(pos, np.array([0, 0, 0, 1.0]), zero, zero, pos - size / 2, pos + size / 2)


STATES = {
    "battery": state((0.19, 0.0, 0.775), (0.0175, 0.027, 0.0534)),
    "picking_bin": state((0.415, 0.0, 0.815), (0.2275, 0.275, 0.136)),
}
NAMES = {"battery": ("9-volt battery", "battery"), "picking_bin": ("cardboard picking bin", "picking_bin")}


def oracle(**kwargs):
    return OraclePerception(NAMES, lambda: STATES, **kwargs)


def test_phrases_match_ignoring_case_hyphens_spacing_and_a_leading_article():
    assert normalize("The 9-Volt  battery") == "9 volt battery"
    assert normalize("picking_bin") == "picking bin"
    found = oracle().locate("the 9 Volt Battery")
    assert found.pos == pytest.approx([0.19, 0.0, 0.775])
    assert found.size == pytest.approx([0.0175, 0.027, 0.0534])


def test_an_object_is_known_by_its_own_name_too_and_an_unknown_phrase_raises():
    assert oracle().locate("picking bin").size[2] == pytest.approx(0.136)
    with pytest.raises(UnknownObject, match="red block"):
        oracle().locate("red block")


def test_a_phrase_for_two_objects_is_refused():
    with pytest.raises(ValueError, match="names both"):
        OraclePerception({"a": ("block",), "b": ("the block",)}, lambda: STATES)


def test_without_noise_it_reports_the_exact_position_every_time():
    perception = oracle()
    for _ in range(2):
        assert np.array_equal(perception.locate("battery").pos, STATES["battery"].pos)


def test_noise_is_one_error_in_x_and_y_per_object_for_the_whole_trial():
    perception = oracle(noise=0.01, seed=1)
    first = perception.locate("battery")
    off = first.pos - STATES["battery"].pos
    assert np.any(off[:2] != 0) and off[2] == 0  # the height is exact
    assert np.array_equal(perception.locate("9-volt battery").pos, first.pos)  # the same error, by any name
    assert first.size == pytest.approx([0.0175, 0.027, 0.0534])  # the size is exact
    perception.start_trial(1)
    assert not np.array_equal(perception.locate("battery").pos, first.pos)  # a new trial, a new error


def test_noise_is_gaussian_over_trials():
    perception = oracle(noise=0.01, seed=1)
    draws = []
    for trial in range(2000):
        perception.start_trial(trial)
        draws.append(perception.locate("battery").pos - STATES["battery"].pos)
    draws = np.array(draws)
    assert draws[:, :2].mean(axis=0) == pytest.approx([0, 0], abs=1e-3)
    assert draws[:, :2].std(axis=0) == pytest.approx([0.01, 0.01], rel=0.1)
    assert np.all(draws[:, 2] == 0)


def test_a_trials_noise_depends_on_its_seed_and_index_not_on_earlier_trials_or_the_order_of_calls():
    alone = oracle(noise=0.01, seed=7, fixed=())
    alone.start_trial(3)
    want = alone.locate("battery").pos
    busy = oracle(noise=0.01, seed=7)
    for trial in range(3):
        busy.start_trial(trial)
        busy.locate("picking bin")
        busy.locate("battery")
    busy.start_trial(3)
    busy.locate("picking bin")  # another object first this time
    assert np.array_equal(busy.locate("battery").pos, want)
    other = oracle(noise=0.01, seed=8)
    other.start_trial(3)
    assert not np.array_equal(other.locate("battery").pos, want)


def test_noise_never_moves_a_fixed_object():
    perception = oracle(noise=0.05, seed=1, fixed=["picking_bin"])
    assert np.array_equal(perception.locate("picking bin").pos, STATES["picking_bin"].pos)
    assert not np.array_equal(perception.locate("battery").pos, STATES["battery"].pos)


def test_a_negative_noise_or_seed_and_an_unknown_fixed_object_are_refused():
    with pytest.raises(ValueError, match="locate_noise"):
        oracle(noise=-0.01)
    with pytest.raises(ValueError, match="noise_seed"):
        oracle(noise=0.01, seed=-1)
    with pytest.raises(ValueError, match="ghost"):
        oracle(fixed=["ghost"])


def test_noise_given_as_text_by_a_flag_is_read():
    assert oracle(noise="0.02", seed="3").noise == pytest.approx(0.02)


def test_the_wiring_keeps_a_tasks_fixed_objects_exact():
    """phd_cap.plugins builds the oracle with noise: the bin (no mass) is never off, the battery is."""
    from phd_cap.plugins import oracle_perception

    task = task_file.load(T1)
    states = dict.fromkeys(task.names, STATES["battery"]) | {"picking_bin": STATES["picking_bin"]}
    perception = oracle_perception(task, lambda: states, noise=0.02, seed=0)
    assert np.array_equal(perception.locate("bin").pos, STATES["picking_bin"].pos)
    for name in task.free_objects:
        assert not np.array_equal(perception.locate(name).pos, states[name].pos), name


def test_t1s_phrases_cover_its_instruction():
    task = task_file.load(T1)
    names = names_of(task)
    assert set(names) == set(task.names)
    perception = OraclePerception(names, lambda: dict.fromkeys(task.names, STATES["battery"]))
    for phrase in ("9-volt battery", "cardboard picking bin", "red block"):
        perception.locate(phrase)  # known


def test_names_that_are_not_objects_are_refused(tmp_path):
    source = T1.read_text() + '\nNAMES = {"ghost": ("a ghost",)}\n'
    path = tmp_path / "ghost_task.py"
    path.write_text(source)
    with pytest.raises(ValueError, match="ghost"):
        names_of(task_file.load(path))


KINDS = {  # as names_of gives them: each object's own name first
    "midi_fuse": ("midi_fuse", "fuse"),
    "mega_fuse": ("mega_fuse", "orange fuse"),
    "battery_1": ("battery_1", "9-volt battery"),
    "battery_2": ("battery_2", "9 V battery"),
    "picking_bin": ("picking_bin", "cardboard picking bin"),
}


def kinds():
    states = {name: state((0.2, 0.0, 0.775), (0.02, 0.02, 0.02)) for name in KINDS}
    return OraclePerception(KINDS, lambda: states)


def test_objects_lists_every_object_of_a_kind_by_a_name_locate_accepts():
    perception = kinds()
    assert perception.objects("fuse") == ["midi fuse", "mega fuse"]
    for name in perception.objects("fuse"):
        perception.locate(name)


def test_objects_reads_a_plural_a_phrase_and_a_word_of_an_alias():
    perception = kinds()
    assert perception.objects("fuses") == perception.objects("Fuse")
    assert perception.objects("batteries") == ["battery 1", "battery 2"]
    assert perception.objects("9-volt battery") == ["battery 1"]
    assert perception.objects("the bin") == ["picking bin"]


def test_objects_is_empty_for_a_kind_nothing_matches_and_for_no_words():
    perception = kinds()
    assert perception.objects("block") == [] and perception.objects("  ") == []
    assert perception.objects("fuse relay") == []  # every word has to match


def test_the_word_rules_are_shared_and_read_a_plural_from_the_known_side():
    assert same_word("fuses", "fuse") and same_word("batteries", "battery") and same_word("boxes", "box")
    assert not same_word("fus", "fuse") and not same_word("buses", "fuse")
    assert is_kind("fuses", "midi fuse") and not is_kind("fuse relay", "midi fuse") and not is_kind(" ", "fuse")


def test_a_kind_several_objects_share_is_listed_by_objects_but_unknown_to_locate():
    states = {name: state((0.2, 0.0, 0.775), (0.02, 0.02, 0.02)) for name in KINDS}
    perception = OraclePerception(KINDS, lambda: states, kinds={"midi_fuse": ("part",), "battery_2": ("part",)})
    assert perception.objects("parts") == ["midi fuse", "battery 2"]
    assert perception.objects("fuse") == ["midi fuse", "mega fuse"]  # the phrases still match
    with pytest.raises(UnknownObject, match="part"):
        perception.locate("part")


def test_kinds_of_a_task_come_from_its_kinds_and_must_be_objects(tmp_path):
    assert kinds_of(task_file.load(T1)) == {}  # T1 has none
    path = tmp_path / "kinds_task.py"
    path.write_text(T1.read_text() + '\nKINDS = {"battery": ["part"]}\n')
    assert kinds_of(task_file.load(path)) == {"battery": ("part",)}
    path.write_text(T1.read_text() + '\nKINDS = {"ghost": ("part",)}\n')
    with pytest.raises(ValueError, match="ghost"):
        kinds_of(task_file.load(path))
    path.write_text(T1.read_text() + '\nKINDS = {"battery": "part"}\n')  # not ("p", "a", "r", "t")
    with pytest.raises(ValueError, match="battery"):
        kinds_of(task_file.load(path))


def turned(pos, size, quat_xyzw):
    """A state at ``pos`` with orientation ``quat_xyzw`` (its box is not read by the footprint)."""
    zero = np.zeros(3)
    pos = np.array(pos, dtype=float)
    return task_file.ObjectState(pos, np.array(quat_xyzw, dtype=float), zero, zero, pos - 0.05, pos + 0.05)


def about(axis, angle):
    """The quaternion (x, y, z, w) of a turn ``angle`` about ``axis``."""
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    return (*(axis * np.sin(angle / 2)), np.cos(angle / 2))


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def test_the_footprint_is_the_declared_box_turned_as_the_part_has_turned_since_it_spawned():
    """The relay of T4 spawns turned a quarter, with its box declared along the world's axes as it spawns."""
    shape = ((0.0809, 0.0553, 0.03), np.pi / 2)
    for turn in (0.0, 0.4, -2.0):
        states = {"relay": turned((0.2, 0.0, 0.76), shape[0], about((0, 0, 1), np.pi / 2 + turn))}
        perception = OraclePerception({"relay": ("relay",)}, lambda s=states: s, shapes={"relay": shape})
        outline = perception.footprint("relay")
        assert outline.size == pytest.approx([0.0809, 0.0553])
        assert np.cos(outline.yaw - turn) == pytest.approx(1.0)


def test_a_part_standing_on_its_end_has_the_footprint_of_its_end_and_a_tilted_one_none():
    shape = ((0.0394, 0.1029, 0.0394), 0.0)  # T3's orange fuse, lying along y
    standing = about((1, 0, 0), np.pi / 2)  # its long side up
    states = {"fuse": turned((0.2, 0.0, 0.8), shape[0], quat_mul(about((0, 0, 1), 0.3), standing))}
    perception = OraclePerception({"fuse": ("fuse",)}, lambda: states, shapes={"fuse": shape})
    outline = perception.footprint("fuse")
    assert sorted(outline.size) == pytest.approx([0.0394, 0.0394])
    states["fuse"] = turned((0.2, 0.0, 0.8), shape[0], about((1, 0, 0), np.pi / 4))  # leaning at 45 degrees
    assert perception.footprint("fuse") is None


def test_an_object_without_a_declared_box_has_no_footprint_and_an_unknown_one_raises():
    perception = oracle(shapes={"battery": ((0.0175, 0.027, 0.0534), 0.0)})
    assert perception.footprint("9-volt battery").size == pytest.approx([0.0175, 0.027])
    assert perception.footprint("picking bin") is None
    with pytest.raises(UnknownObject):
        perception.footprint("ghost")
    with pytest.raises(ValueError, match="not objects"):
        oracle(shapes={"ghost": ((0.1, 0.1, 0.1), 0.0)})


def test_the_task_files_boxes_are_the_shapes():
    task = task_file.load(T1)
    shapes = shapes_of(task)
    assert set(shapes) == set(task.names)  # every object of T1 is a box (the SimReady props too)
    assert shapes["battery"] == ((0.0175, 0.027, 0.0534), 0.0)
