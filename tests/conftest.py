"""What the tests share."""

from __future__ import annotations

import contextlib

# USD's maths module is loaded here, before any test file loads OpenCV, SciPy, pandas or MuJoCo. Loaded after them, a
# prop's meshes take six times as long to read (2.1 s for the battery against 0.34 s): harness.mujoco.meshes makes one
# Gf.Vec3d per point, each ends on a C++ exception inside USD's bindings, and an exception is slower the more
# libraries were loaded before the one that throws it. These 75 ms save the suite about 6 s. Left out where pxr is
# not installed (the dependency group mujoco: this Mac only), as the tests that read a prop are.
with contextlib.suppress(ImportError):
    import pxr.Gf  # noqa: F401

from types import SimpleNamespace

import pytest

from phd_cap.cap import llm


def pytest_addoption(parser, pluginmanager):
    """pyproject.toml asks for every core. Where pytest-xdist is not installed (the instance's Arena venv), its two
    options are taken here and do nothing, so the same command runs the tests in one process."""
    if not pluginmanager.hasplugin("xdist"):
        parser.addoption("--numprocesses", help="needs pytest-xdist: without it the tests run in one process")
        parser.addoption("--dist", help="needs pytest-xdist")


class FakeClient:
    """Stands in for ``anthropic.Anthropic``: answers from a list, keeps what it was asked and counts the calls."""

    def __init__(self, *answers, stop_reason="end_turn"):
        self.answers, self.stop_reason, self.requests = list(answers), stop_reason, []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **request):
        self.requests.append(request)
        block = SimpleNamespace(type="text", text=self.answers.pop(0))
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        return SimpleNamespace(content=[block], stop_reason=self.stop_reason, model="claude-opus-5-5", usage=usage)


@pytest.fixture
def fake_client():
    """The :class:`FakeClient` class."""
    return FakeClient


@pytest.fixture
def ask(tmp_path):
    """``ask("answer", ...)``: Claude caching in ``tmp_path``, and the fake client behind it giving those answers."""

    def make(*answers, **kwargs):
        client = FakeClient(*answers, **kwargs)
        return llm.Claude(tmp_path, client), client

    return make
