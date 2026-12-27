"""T1's scripted demo in MuJoCo: yam_scripted plays it on yam_mujoco, on the fixed layout, as ``scripts/local.sh T1
demo`` does, and the battery ends on the bin floor. It checks the pipeline, not Isaac Sim's success rate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco")  # the dependency group mujoco: this Mac only, never the instance's Arena venv

from inspect_robots.types import Action
from yam_arena.scripted import yam_scripted_policy

from phd_cap.harness.mujoco.embodiment import yam_mujoco_embodiment
from phd_cap.harness.runs import TASKS

T1 = TASKS / "T1" / "demo.py"


def test_the_demo_puts_the_battery_in_the_bin():
    emb = yam_mujoco_embodiment(task=str(T1), cam_width=320, cam_height=176, control_hz=20, object_jitter=0)
    policy = yam_scripted_policy()
    policy.bind(emb.info)
    scene = SimpleNamespace(instruction="Put the 9-volt battery in the cardboard picking bin.", target=None)
    obs = emb.reset(scene)
    policy.reset(scene)
    for _ in range(600):  # the demo condition's max_steps
        result = emb.step(Action(data=policy.act(obs).actions[0].data))
        obs = result.observation
        if result.terminated:
            break
    emb.close()
    assert result.termination_reason == "success", result.info
