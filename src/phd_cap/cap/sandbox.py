"""Runs a generated program with only the primitives in reach.

As in Code as Policies (Liang et al. 2023, Section III): a program is refused if it imports, names anything that
starts with ``__``, or calls ``exec`` or ``eval``. Besides those, nothing that reaches the file system or the
interpreter (``open``, ``getattr``, ...) is allowed, nor are NumPy's file functions (``np.save``, ``np.load``, ...)
or any attribute starting with ``_``. What passes runs with ``np`` and the primitives as its globals and a short
list of safe builtins.

The end of the trial reaches a program as an exception it cannot catch (:class:`ProgramAborted`), and so do the dry
run's limits. A program is refused what would catch or replace one: an ``except`` with no name, an ``except`` that
names anything but the exceptions in scope (the name is looked up while the exception is handled, and the NameError
takes its place), and ``finally`` (what it raises or returns takes its place too).

``str.format`` and ``format_map`` are refused too: a format string can read the attributes the check above refuses
(``"{0.__class__}".format(x)``), and an f-string cannot, because its expressions are checked like any other.

This guards against a model's mistakes. It is not isolation from a hostile program, and does not try to be: the
programs come from ``phd-cap gen`` and are reviewed and committed before a batch runs them.
"""

from __future__ import annotations

import ast
import builtins
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FORBIDDEN_CALLS = frozenset(
    [
        "exec", "eval", "compile", "open", "input", "getattr", "setattr", "delattr", "vars", "globals", "locals",
        "breakpoint", "help", "dir",
    ]
)  # fmt: skip
SAFE_BUILTINS = [
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len", "list", "map",
    "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
]  # fmt: skip
EXCEPTIONS = [  # in scope too, and all an ``except`` may name
    "Exception", "ValueError", "KeyError", "IndexError", "TypeError", "LookupError", "RuntimeError",
    "ZeroDivisionError",
]  # fmt: skip


FORBIDDEN_ATTRIBUTES = frozenset(
    ["load", "loadtxt", "genfromtxt", "fromfile", "memmap", "save", "savez", "savez_compressed", "savetxt", "tofile",
     "dump", "dumps", "ctypeslib", "f2py", "testing", "lib", "fromregex", "DataSource", "open_memmap", "recfromcsv",
     "recfromtxt"]
)  # fmt: skip
FORMATTERS = frozenset(["format", "format_map"])  # refused with their own message: the fix is an f-string


class ProgramRejected(Exception):
    """The program uses something a program may not."""


class ProgramAborted(BaseException):
    """The trial ended while the program was still running. Not an ``Exception``, so a program cannot catch it."""


@dataclass
class Outcome:
    status: str  # "finished", "error" (it raised) or "rejected" (it was not run)
    error: str | None = None
    output: list[str] = field(default_factory=list)  # what it printed
    trace: str | None = field(default=None, repr=False)  # where it raised, for the run's log (not the transcript)


def check(source: str) -> ast.Module:
    """Parse the program and refuse what a program may not do."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            raise ProgramRejected("import is not allowed: np and the primitives are already in scope")
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            raise ProgramRejected("a bare except is not allowed: it would also catch the end of the trial")
        if isinstance(node, ast.ExceptHandler):
            for named in node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]:
                if not (isinstance(named, ast.Name) and named.id in EXCEPTIONS):
                    raise ProgramRejected(
                        f"except {ast.unparse(named)} is not allowed: an except may name only {', '.join(EXCEPTIONS)}"
                    )
        if isinstance(node, ast.Try | ast.TryStar) and node.finalbody:
            raise ProgramRejected("finally is not allowed: what it raises or returns would hide the end of the trial")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ProgramRejected(f"{node.id} is not allowed: names starting with __ are off limits")
        if isinstance(node, ast.Attribute) and node.attr in FORMATTERS:
            raise ProgramRejected(f".{node.attr} is not allowed: use an f-string, whose expressions are checked")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES):
            raise ProgramRejected(f".{node.attr} is not allowed: it is private or reaches the file system")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALLS:
            raise ProgramRejected(f"{node.id} is not allowed")
    return tree


def run(source: str, api: Mapping[str, Callable[..., Any]]) -> Outcome:
    """Run the program with ``np`` and ``api`` in scope. It does not raise: a refused program is "rejected" and one
    that raises is "error". (:class:`ProgramAborted` does go through.)"""
    output: list[str] = []
    try:
        code = compile(check(source), "<program>", "exec")
    except (ProgramRejected, SyntaxError) as error:
        return Outcome("rejected", f"{type(error).__name__}: {error}")
    safe = {name: getattr(builtins, name) for name in (*SAFE_BUILTINS, *EXCEPTIONS)}
    safe["print"] = lambda *args, **_: output.append(" ".join(str(a) for a in args))
    scope: dict[str, Any] = {"__builtins__": safe, "np": np, **api}
    try:
        exec(code, scope)  # the sandbox: the program was checked above
    except Exception as error:
        return Outcome("error", f"{type(error).__name__}: {error}", output, traceback.format_exc())
    return Outcome("finished", None, output)
