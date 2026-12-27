"""Which package of phd_cap may import which: the contracts in pyproject.toml ([tool.importlinter]), checked by
import-linter on the source code, direct and indirect imports both, without importing anything."""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("importlinter")  # a dev tool: the instance's Arena venv doesn't have it

from importlinter.cli import lint_imports

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
WIRING = {"plugins", "gen"}  # top-level modules that wire the packages together and may import any of them


@pytest.fixture
def loggers_as_they_were():
    """import-linter configures logging, which switches off every logger there is (``disabled``), phd_cap.vision's
    too: a test that reads its log would then pass or fail with the order of the tests."""
    loggers = [log for log in logging.root.manager.loggerDict.values() if isinstance(log, logging.Logger)]
    before = [log.disabled for log in loggers]
    yield
    for log, disabled in zip(loggers, before, strict=True):
        log.disabled = disabled


def test_the_import_contracts_hold(capsys, loggers_as_they_were):
    assert lint_imports(config_filename=str(PYPROJECT), no_cache=True, no_logo=True) == 0, capsys.readouterr().out


def test_every_package_has_a_contract():
    contracts = tomllib.loads(PYPROJECT.read_text())["tool"]["importlinter"]["contracts"]
    covered = {module for contract in contracts for module in contract["source_modules"]}
    package = ROOT / "src" / "phd_cap"
    found = {f"phd_cap.{p.name}" for p in package.iterdir() if (p / "__init__.py").is_file()}
    found |= {f"phd_cap.{p.stem}" for p in package.glob("*.py") if p.stem != "__init__" and p.stem not in WIRING}
    assert found <= covered, f"no import contract for {sorted(found - covered)}: add one to pyproject.toml"
