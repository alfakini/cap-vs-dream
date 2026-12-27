"""Patching a yam_arena module when it is imported. Several of them import Isaac Sim at their top, and Isaac Sim starts
inside yam_arena's own code, so a patch has to wait for the import: :func:`when_imported`. Standard library only.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any


def when_imported(name: str, patch: Callable[[ModuleType], None]) -> Callable[[], None]:
    """Call ``patch`` on the module ``name``: now if it is imported, else right after its first import. Returns a
    function that stops the wait (it does nothing once the module was patched)."""
    if name in sys.modules:
        patch(sys.modules[name])
        return lambda: None
    finder = _PatchOnImport(name, patch)
    sys.meta_path.insert(0, finder)

    def stop() -> None:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    return stop


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Finds the module ``name`` as Python would, and has its loader call ``patch`` once it has run it. Once only: a
    module is imported once per process."""

    def __init__(self, name: str, patch: Callable[[ModuleType], None]) -> None:
        self.name, self.patch = name, patch

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != self.name:
            return None
        sys.meta_path.remove(self)  # out of the way of the real search, and done with
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return None
        exec_module = spec.loader.exec_module

        def exec_and_patch(module: ModuleType) -> None:
            exec_module(module)
            self.patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec
