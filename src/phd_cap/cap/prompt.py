"""The prompt a program is generated from: the API, a few example programs, and the instruction. Nothing else.

As in Code as Policies (Liang et al. 2023): hints about what is in scope (here the primitives' signatures and
docstrings, taken from :class:`~phd_cap.cap.primitives.Skills` so the prompt cannot drift from the code), a few full
examples with comments, then the instruction. The examples use a desk of markers, mugs and trays, not the tasks'
scene. The prompt gets no list of the scene's objects: a program names what the instruction names, or asks
``objects(kind)``.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path

from phd_cap.cap.perception import Located
from phd_cap.cap.primitives import Result, Skills

EXAMPLES = Path(__file__).with_name("examples")

RULES = """\
You write a short Python program that makes a robot do what an instruction says. The robot has two arms over a
table. The program runs once, from the top, with the functions below already in scope: do not import anything, and do
not use `open`, `getattr`, `exec`, `eval`, `.format` (write f-strings instead) or names that start with an underscore.
`np` (NumPy) is in scope too.

- Refer to objects by the names the instruction uses, for example "mug". You are given no list of the scene's
  objects: when the instruction speaks of a kind ("every marker"), ask `objects(kind)` for their names. Never write
  coordinates, heights or arm names of your own: take a position from `locate`, and measure it again whenever
  something may have moved.
- `pick` and `place` return a `Result`. It is true when the motion worked, and its `reason` says what went wrong
  otherwise. A motion that fails leaves the scene as it was or the object somewhere else, so look at the world
  again before trying again. Retry a few times, at most, and use `print` to say what failed.
- Check that the instruction's goal holds at the end (`is_inside`, or a comparison of `locate` positions).
- World frame, in metres: x grows away from the robot (farther), y grows to the left, z grows up. "To the right" is
  -y and "in front of" is a smaller x.

Answer with the program only, in one ```python block, with comments where they help."""


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


def api() -> str:
    """The functions in scope, as stubs with their docstrings, and the two classes they return."""
    stubs = []
    for cls in (Located, Result):
        stubs.append(f'class {cls.__name__}:\n    """{_doc(cls)}"""')
    for name in Skills.PRIMITIVES:
        method = getattr(Skills, name)
        signature = inspect.signature(method)
        params = list(signature.parameters.values())[1:]  # without self
        shown = str(signature.replace(parameters=params)).replace("'", "")  # annotations are strings: no quotes
        stubs.append(f'def {name}{shown}:\n    """{_doc(method)}"""')
    return "\n\n".join(stubs)


def _doc(item: object) -> str:
    return " ".join((inspect.getdoc(item) or "").split())


def examples() -> list[str]:
    """The example programs, each starting with its ``# Instruction:`` line, in name order."""
    return [path.read_text().strip() for path in sorted(EXAMPLES.glob("*.py"))]


# What a program written for the cameras is told besides: the vision perception measures, the oracle knows.
CAMERAS = """\
- The robot sees the table through cameras, so what `locate` and `objects` return is measured, not known: a position
  can be off by a centimetre or two, an object hidden behind an arm may not be found (`locate` then raises an error,
  which ends the program), and `objects(kind)` can miss an object or give one too many. Check the goal at the end and
  retry what failed, rather than trusting that a motion worked.
- When `place` returns "unreachable", the robot has put the object back down where `pick` lifted it, so the hand is
  empty again and the next `pick` can go ahead."""


def build(instruction: str, perception: str = "oracle") -> Prompt:
    """The prompt for ``instruction``. A ``perception`` of "vision" adds what seeing through cameras changes (the
    oracle's prompt is the one its committed programs were generated from, unchanged)."""
    shown = "\n\n".join(f"```python\n{example}\n```" for example in examples())
    rules = f"{RULES}\n{CAMERAS}" if perception == "vision" else RULES
    system = f"{rules}\n\nIn scope:\n\n```python\n{api()}\n```\n\nExamples:\n\n{shown}"
    return Prompt(system, f"# Instruction: {instruction.strip()}")


def repair(error: str) -> str:
    """What the next message says when the answer failed the checks (no program, the sandbox or the dry run)."""
    return (
        f"That answer failed the checks:\n\n{error}\n\nAnswer with the corrected program only, in one ```python block."
    )


def extract_program(reply: str) -> str:
    """The program in a reply: the first ```python block (one with no language counts too). Raises ``ValueError`` if
    there is none. Fences are read line by line, so the closing fence of another block is never taken for an
    opening one."""
    lang: str | None = None  # the language of the block being read, None outside a block
    body: list[str] = []
    for line in reply.splitlines():
        fence = line.strip()
        if lang is None:
            if fence.startswith("```"):
                lang, body = fence[3:].strip().lower(), []
        elif fence == "```":
            if lang in ("python", "py", ""):
                program = "\n".join(body).strip("\n")
                if not program.strip():
                    raise ValueError("the ```python block is empty")
                return program + "\n"
            lang = None
        else:
            body.append(line)
    raise ValueError("the reply has no ```python block")
