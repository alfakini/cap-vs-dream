"""From an instruction to one frozen program: ask, check, and repair only from the checks' errors.

The rule, fixed before any batch: the first answer that passes the checks is the program. An answer that fails them
is sent back with the error text and nothing else, up to ``repairs`` times. No answer is chosen by how it does in a
batch, which would bias the comparison with Dream-1: the paper does the same (one output, no repair from results).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from phd_cap.cap import llm, prompt, sandbox

Check = Callable[[str], str | None]  # a program -> what is wrong with it, or None


@dataclass
class Attempt:
    reply: llm.Reply
    error: str | None  # what the checks said, None for the one that passed


@dataclass
class Generated:
    program: str
    attempts: list[Attempt] = field(default_factory=list)


class Failed(RuntimeError):
    """No answer passed the checks."""

    def __init__(self, attempts: list[Attempt]) -> None:
        super().__init__(f"no program passed the checks in {len(attempts)} attempts; the last: {attempts[-1].error}")
        self.attempts = attempts


def static_check(program: str) -> str | None:
    """The sandbox's own refusals, before anything runs."""
    try:
        sandbox.check(program)
    except (sandbox.ProgramRejected, SyntaxError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def generate(
    instruction: str, claude: llm.Claude, check: Check, repairs: int = 2, perception: str = "oracle"
) -> Generated:
    """The program for ``instruction``: the first answer whose :func:`static_check` and ``check`` both pass, asked
    with the prompt for ``perception``."""
    if repairs < 0:
        raise ValueError(f"repairs must be 0 or more, got {repairs}")
    asked = prompt.build(instruction, perception)
    messages = [("user", asked.user)]
    attempts: list[Attempt] = []
    for _ in range(repairs + 1):
        reply = claude.complete(llm.Request(asked.system, tuple(messages)))
        try:
            program = prompt.extract_program(reply.text)
            error = static_check(program) or check(program)
        except ValueError as no_program:  # the reply had no ```python block
            program, error = "", str(no_program)
        attempts.append(Attempt(reply, error))
        if error is None:
            return Generated(program, attempts)
        messages += [("assistant", reply.text), ("user", prompt.repair(error))]
    raise Failed(attempts)
