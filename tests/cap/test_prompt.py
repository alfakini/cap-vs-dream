"""The prompt: what the model is told, and what it is not."""

from __future__ import annotations

import pytest

from phd_cap.cap import prompt
from phd_cap.cap.primitives import Skills


def test_the_api_section_is_the_primitives_signatures_and_docstrings():
    api = prompt.api()
    for name in Skills.PRIMITIVES:
        assert f"def {name}(" in api
    assert "def pick(name: str) -> Result:" in api and "self" not in api
    assert "empty_grasp" in api and "def place(target: str | Sequence[float]) -> Result:" in api


def test_the_prompt_gives_the_instruction_stripped_and_the_api_with_its_examples():
    built = prompt.build("Put the 9-volt battery in the cardboard picking bin. ")
    assert built.user == "# Instruction: Put the 9-volt battery in the cardboard picking bin."
    assert "mug" in built.system
    assert "def objects(kind: str) -> list[str]:" in built.system


def test_no_object_of_any_task_is_named_in_the_prompt():
    """The examples are a desk of markers, mugs and trays, so a program never copies a name (or a kind, such as
    "part") from them into a task."""
    import re

    from yam_arena import task_file

    from phd_cap.cap.perception import normalize, same_word
    from phd_cap.harness import experiments
    from phd_cap.harness.runs import REPO_ROOT
    from phd_cap.oracle.perception import kinds_of, names_of

    def words(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", normalize(text))

    prompted = words(prompt.build("x").system)
    for name, settings in experiments.load().tasks.items():
        task = task_file.load(REPO_ROOT / settings.file)
        for phrases in [*names_of(task).values(), *kinds_of(task).values()]:
            for phrase in phrases:
                known = words(phrase)
                found = any(
                    all(same_word(w, k) for w, k in zip(prompted[i : i + len(known)], known, strict=True))
                    for i in range(len(prompted) - len(known) + 1)
                )
                assert not found, f"{name}: {phrase!r} is in the prompt"


def test_every_example_starts_with_its_instruction_and_is_a_valid_program():
    from phd_cap.cap import sandbox

    for example in prompt.examples():
        assert example.startswith("# Instruction: ")
        sandbox.check(example)


def test_the_program_is_the_first_python_block_of_a_reply():
    reply = "Here it is:\n```python\nx = pick('a')\n```\nAnd another:\n```python\ny = 1\n```"
    assert prompt.extract_program(reply) == "x = pick('a')\n"
    with pytest.raises(ValueError, match="no ```python block"):
        prompt.extract_program("no code here")
    with pytest.raises(ValueError, match="empty"):
        prompt.extract_program("```python\n\n```")


def test_the_vision_prompt_is_the_oracles_with_what_seeing_through_cameras_changes():
    oracle, vision = prompt.build("Put the fuse in the bin."), prompt.build("Put the fuse in the bin.", "vision")
    assert vision.system.replace(f"\n{prompt.CAMERAS}", "", 1) == oracle.system
    assert vision.user == oracle.user and "cameras" in prompt.CAMERAS and "cameras" not in oracle.system
