"""The Claude call's cache and the rule that picks the program: the first answer that passes the checks."""

from __future__ import annotations

import pytest

from phd_cap.cap import codegen, llm

HELLO = llm.Request("system", (("user", "hello"),))


def fenced(code):
    return f"```python\n{code}\n```"


def test_a_request_is_asked_once_and_then_read_from_the_cache(ask, tmp_path, fake_client):
    claude_, client = ask("first", "second")
    request = HELLO
    assert claude_.complete(request).text == "first"
    again = claude_.complete(request)
    assert (again.text, again.cached, len(client.requests)) == ("first", True, 1)
    assert llm.Claude(tmp_path, fake_client()).complete(request).text == "first"  # another run, same folder


def test_the_request_names_the_model_effort_and_no_sampling_settings(ask):
    claude_, client = ask("x")
    claude_.complete(HELLO)
    sent = client.requests[0]
    assert sent["model"] == "claude-opus-5-5" and sent["output_config"] == {"effort": "high"}
    assert sent["thinking"] == {"type": "adaptive"} and "temperature" not in sent
    assert sent["messages"] == [{"role": "user", "content": "hello"}]


def test_a_different_request_has_a_different_cache_entry():
    assert HELLO.key != llm.Request("system", (("user", "hello!"),)).key  # one difference at a time
    assert HELLO.key != llm.Request("system", (("user", "hello"),), effort="max").key
    assert HELLO.key != llm.Request("another system", (("user", "hello"),)).key


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_an_answer_that_is_not_a_finished_reply_is_an_error_and_is_not_cached(ask, tmp_path, stop):
    claude_, _ = ask("partial", stop_reason=stop)
    with pytest.raises(llm.GenerationError, match=stop):
        claude_.complete(HELLO)
    assert not list(tmp_path.glob("*.json"))


def test_an_error_from_the_api_is_a_generation_error_and_is_not_cached(ask, tmp_path):
    import anthropic

    claude_, client = ask()
    client.messages.create = lambda **_: (_ for _ in ()).throw(anthropic.AnthropicError("no key"))
    with pytest.raises(llm.GenerationError, match="AnthropicError: no key"):
        claude_.complete(HELLO)
    assert not list(tmp_path.glob("*.json"))


def test_the_first_answer_that_passes_is_the_program_and_nothing_is_asked_after_it(ask):
    claude_, client = ask(fenced("pick('a')"), fenced("pick('b')"))
    made = codegen.generate("do it", claude_, lambda program: None)
    assert made.program == "pick('a')\n" and len(made.attempts) == 1 and len(client.requests) == 1


def test_a_failed_check_is_sent_back_as_the_error_text_and_nothing_else(ask):
    claude_, client = ask(fenced("pick('a')"), fenced("pick('b')"))

    def check(program):
        return "boom" if "'a'" in program else None

    made = codegen.generate("do it", claude_, check)
    assert made.program == "pick('b')\n" and [a.error for a in made.attempts] == ["boom", None]
    wrapped = (
        "That answer failed the checks:\n\nboom\n\nAnswer with the corrected program only, in one ```python block."
    )
    assert [(m["role"], m["content"]) for m in client.requests[1]["messages"]] == [
        ("user", "# Instruction: do it"),
        ("assistant", fenced("pick('a')")),
        ("user", wrapped),
    ]


def test_the_sandbox_refuses_before_the_dry_run_is_asked(ask):
    asked = []
    claude_, _ = ask(fenced("import os"), fenced("pick('b')"))
    made = codegen.generate("do it", claude_, lambda p: asked.append(p))
    assert asked == ["pick('b')\n"] and "import is not allowed" in made.attempts[0].error


def test_a_reply_without_code_is_repaired_too_and_too_many_failures_stop(ask):
    claude_, _ = ask("I cannot say", fenced("import os"), fenced("exec('x')"))
    with pytest.raises(codegen.Failed) as failed:
        codegen.generate("do it", claude_, lambda p: None, repairs=2)
    assert len(failed.value.attempts) == 3 and "no ```python block" in failed.value.attempts[0].error


def test_a_negative_number_of_repairs_is_refused(ask):
    claude_, _ = ask()
    with pytest.raises(ValueError, match="repairs"):
        codegen.generate("do it", claude_, lambda p: None, repairs=-1)
