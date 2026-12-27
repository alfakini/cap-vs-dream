"""The ``cap`` policy's entry point: what it refuses, and which perception a program gets on the embodiment the
policy is bound to. Checked against ``yam_arena_rec`` with the simulator's reset replaced, so the states and frames a
program reads are the ones that embodiment publishes."""

from __future__ import annotations

import socket
from types import SimpleNamespace

import numpy as np
import pytest
from inspect_robots.types import Observation
from inspect_robots_yam.packing import STATE_KEY, pack
from yam_arena import inspect_embodiment, task_file
from yam_arena.constants import READY

from phd_cap import plugins
from phd_cap.harness import embodiment
from phd_cap.harness.runs import TASKS
from phd_cap.oracle.audit import Audit
from phd_cap.vision.perception import VisionPerception
from phd_cap.vision.segment import Sam3Client

T1 = TASKS / "T1" / "task.py"
PROGRAM = TASKS / "T1" / "cap_oracle.py"
TASK = task_file.load(T1)
BATTERY_XY, BIN_XY = TASK.module.BATTERY_XY, TASK.module.BIN_XY
WHERE = 'a, b = locate("9-volt battery"), locate("cardboard picking bin")\nprint(*a.pos[:2], *b.pos[:2])\n'


def states():
    """Every object of T1 at rest where its task file puts it, standing on the table."""
    out = {}
    for spec in TASK.objects:
        size = np.array(spec.size, dtype=float)
        pos = np.array([spec.pos[0], spec.pos[1], TASK.table_top + size[2] / 2])
        out[spec.name] = task_file.ObjectState(
            pos, np.array([0, 0, 0, 1.0]), np.zeros(3), np.zeros(3), pos - size / 2, pos + size / 2
        )
    return out


@pytest.fixture
def rec(monkeypatch):
    """``rec(**options)``: T1's ``yam_arena_rec`` embodiment after its first reset, with the simulator's reset
    replaced. Its objects' states are published (its frames, with a render size, are none: a test gives its own), and
    forgotten after the test."""
    monkeypatch.setattr(embodiment, "_LIVE", {})
    monkeypatch.setattr(inspect_embodiment.YamArenaEmbodiment, "reset", lambda self, scene, *, seed=None: Observation())

    def make(**options):
        emb = embodiment.yam_arena_rec_embodiment(task=str(T1), **options)
        monkeypatch.setattr(emb, "_read_states", states)
        monkeypatch.setattr(emb, "_read_frames", dict)
        emb.reset(None)
        return emb

    return make


def program(tmp_path, source=WHERE):
    path = tmp_path / "program.py"
    path.write_text(source)
    return str(path)


def play(policy, info, steps=400):
    """Bind the policy, play one trial with the arms held at the ready pose, and return its transcript."""
    policy.bind(info)
    policy.reset(None)
    data = pack(np.r_[READY, 1.0], np.r_[READY, 1.0])
    for step in range(steps):
        chunk = policy.act(Observation(state={STATE_KEY: data}, state_time=step / info.control_hz))
        if chunk.actions[0].meta.get("request_stop"):
            return policy.transcript()
    raise AssertionError(f"the program did not end in {steps} steps: {policy.transcript()}")


def located(transcript):
    """The battery's and the bin's (x, y), as the program printed them."""
    assert transcript["status"] == "finished", transcript["error"]
    numbers = [float(n) for n in transcript["output"][0].split()]
    return numbers[:2], numbers[2:]


def test_a_program_that_is_not_a_file_or_an_unknown_perception_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match=rf"no program .*{tmp_path.name}.*missing\.py"):
        plugins.cap_policy(str(tmp_path / "missing.py"))
    with pytest.raises(ValueError, match=r"perception must be one of .*'lidar'"):
        plugins.cap_policy(str(PROGRAM), perception="lidar")


def test_an_embodiment_without_a_task_file_is_refused_when_the_policy_is_bound():
    policy = plugins.cap_policy(str(PROGRAM))
    with pytest.raises(ValueError, match=r"-E task=<file\.py>"):
        policy.bind(SimpleNamespace(control_hz=20.0, environment_id="an-embodiment-without-a-task-file"))


def test_the_program_locates_the_objects_where_the_embodiment_published_them(rec, tmp_path):
    battery, box = located(play(plugins.cap_policy(program(tmp_path), hold_s=0.0), rec().info))
    assert battery == pytest.approx(BATTERY_XY) and box == pytest.approx(BIN_XY)


def test_locate_noise_puts_the_loose_objects_off_by_the_seeds_error_and_never_the_bin(rec, tmp_path):
    info = rec().info

    def off(**options):
        battery, box = located(play(plugins.cap_policy(program(tmp_path), hold_s=0.0, **options), info))
        assert box == pytest.approx(BIN_XY)  # fixed in place: never off
        return np.array(battery) - BATTERY_XY

    first, again, other = off(locate_noise=0.02, noise_seed=7), off(locate_noise=0.02, noise_seed=7), off(noise_seed=7)
    assert 0.0 < np.linalg.norm(first) < 0.1 and first == pytest.approx(again)  # 2 cm: within five of them
    assert other == pytest.approx((0.0, 0.0))  # a seed alone moves nothing
    assert not np.allclose(off(locate_noise=0.02, noise_seed=8), first)


def test_the_vision_perception_reads_the_embodiments_frames_and_asks_the_service_it_is_given(rec, monkeypatch):
    emb = rec(frame_width=64, frame_height=36)
    rgb = np.full((36, 64, 3), 7, np.uint8)
    frame = embodiment.Frame(rgb, np.array([0.1, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0]), np.eye(3))
    monkeypatch.setattr(emb, "frames", lambda: {"top_cam": frame})
    perception = plugins.vision_perception(emb.info.environment_id, 0.75, "http://127.0.0.1:8399/")
    assert isinstance(perception, VisionPerception) and perception.table_top == 0.75
    assert perception.segmenter.url == "http://127.0.0.1:8399"
    assert plugins.vision_perception(emb.info.environment_id, 0.75).segmenter.url == Sam3Client().url
    (name, view), *others = perception.frames().items()
    assert name == "top_cam" and not others
    assert np.array_equal(view.rgb, rgb) and view.pos == pytest.approx(frame.pos) and np.array_equal(view.k, frame.k)
    assert view.rot == pytest.approx(np.diag([1.0, -1.0, -1.0]))  # (1, 0, 0, 0): half a turn about x


def test_an_embodiment_that_renders_no_frames_has_none_for_the_vision_perception(rec):
    perception = plugins.vision_perception(rec().info.environment_id, 0.75)
    with pytest.raises(LookupError, match="frame_width"):
        perception.frames()


def test_with_perception_vision_the_program_sees_through_the_cameras_and_the_service_at_sam_url(
    rec, tmp_path, monkeypatch
):
    emb = rec(frame_width=64, frame_height=36)
    frame = embodiment.Frame(
        np.zeros((36, 64, 3), np.uint8), np.array([0.0, 0.0, 1.5]), np.array([1.0, 0, 0, 0]), np.eye(3)
    )
    monkeypatch.setattr(emb, "frames", lambda: {"top_cam": frame})
    with socket.socket() as free:  # a port the system just gave out and got back: nothing listens on it
        free.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{free.getsockname()[1]}"
    transcript = play(plugins.cap_policy(program(tmp_path), perception="vision", sam_url=url, hold_s=0.0), emb.info)
    assert transcript["status"] == "error"
    assert transcript["error"].startswith(f"SegmenterUnavailable: no SAM 3.1 service at {url} ")
    assert transcript["audited"] is True


def test_the_vision_perceptions_answers_are_checked_against_the_states_the_embodiment_published(rec):
    """The program gets the cameras' answers, and the trial's log the truth beside them: an exact oracle of the same
    embodiment's states. The oracle's own condition is not checked."""
    emb = rec(frame_width=64, frame_height=36)
    policy = plugins.cap_policy(str(PROGRAM), perception="vision")
    policy.bind(emb.info)
    audit = policy._perception
    assert isinstance(audit, Audit) and isinstance(audit.perception, VisionPerception)
    assert audit.truth.noise == 0.0
    assert audit.truth.locate("9-volt battery").pos[:2] == pytest.approx(BATTERY_XY)
    oracle = plugins.cap_policy(str(PROGRAM), locate_noise=0.02)
    oracle.bind(emb.info)
    assert not isinstance(oracle._perception, Audit)
