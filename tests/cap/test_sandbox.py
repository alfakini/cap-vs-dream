"""The sandbox refuses what Code as Policies refuses, and runs the rest with only the primitives in scope."""

from __future__ import annotations

import contextlib

import pytest

from phd_cap.cap import sandbox


def run(source, **api):
    return sandbox.run(source, api)


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "from os import path",
        "x = __import__('os')",
        "x = ().__class__",
        "__builtins__",
        "exec('1')",
        "eval('1')",
        "open('/etc/passwd')",
        "getattr(np, 'load')",
        "f = eval\nf('1')",
        "np.load('/etc/passwd')",
        "np.save('/tmp/x', np.zeros(1))",
        "np.zeros(2).tofile('/tmp/x')",
        "np._core",
        "np.ctypeslib",
        "x = '{0.__class__}'.format(np)",  # a format string reads what the attribute check refuses
        "x = '{a.__class__}'.format_map({'a': np})",
        "try:\n    pass\nexcept:\n    pass",  # a bare except would also catch the end of the trial
        "try:\n    pass\nexcept BaseException:\n    pass",  # not in scope: looking it up would replace the end
        "try:\n    pass\nexcept (ValueError, Nope):\n    pass",
        "try:\n    pass\nexcept np.linalg.LinAlgError:\n    pass",
        "try:\n    pass\nfinally:\n    pass",  # what it raises or returns would replace the end of the trial
    ],
)
def test_a_program_that_imports_or_reaches_the_interpreter_is_rejected_before_it_runs(source):
    outcome = run(source + "\nprobe()", probe=lambda: pytest.fail("the program ran"))
    assert outcome.status == "rejected" and outcome.error


def test_a_syntax_error_is_rejected_too():
    assert run("def (").status == "rejected"


def test_the_program_gets_numpy_the_primitives_and_a_few_builtins():
    seen = []
    outcome = run("seen(np.add(1, 2), max([1, 5]), sorted([3, 1]))", seen=lambda *a: seen.append(a))
    assert outcome.status == "finished" and seen == [(3, 5, [1, 3])]


def test_functions_it_defines_see_each_other_and_the_primitives():
    seen = []
    run("def twice(x):\n    return helper(x) * 2\ndef helper(x):\n    return x + 1\nseen(twice(1))", seen=seen.append)
    assert seen == [4]


def test_what_it_prints_is_kept():
    assert run("print('a', 1)").output == ["a 1"]


def test_an_error_in_the_program_is_reported_and_not_raised():
    outcome = run("raise ValueError('no battery')")
    assert (outcome.status, outcome.error) == ("error", "ValueError: no battery")
    assert run("x = undefined_name").status == "error"


def test_the_program_can_catch_its_own_errors_but_not_the_end_of_the_trial():
    def aborted():
        raise sandbox.ProgramAborted

    assert run("try:\n    boom()\nexcept Exception:\n    pass", boom=lambda: 1 / 0).status == "finished"
    with pytest.raises(sandbox.ProgramAborted):
        run("try:\n    stop()\nexcept Exception:\n    pass", stop=aborted)


@pytest.mark.parametrize(
    "inner",
    [
        "try:\n        stop()\n    except BaseException:\n        pass",  # the lookup raises NameError in its place
        "try:\n        stop()\n    finally:\n        x = 1 / 0",  # so does what a finally raises
    ],
)
def test_a_program_that_would_replace_the_end_of_the_trial_with_an_error_it_catches_does_not_go_on(inner):
    def aborted():
        raise sandbox.ProgramAborted

    went_on = []
    source = f"try:\n    {inner}\nexcept Exception:\n    pass\non()"
    with contextlib.suppress(sandbox.ProgramAborted):
        run(source, stop=aborted, on=lambda: went_on.append(True))
    assert not went_on  # refused before it runs, or stopped where the trial ended: either way it does not go on


def test_an_except_may_name_each_exception_in_scope_alone_or_in_a_tuple():
    for name in sandbox.EXCEPTIONS:
        assert run(f"try:\n    raise {name}('x')\nexcept {name}:\n    pass").status == "finished"
    assert run("try:\n    x = 1 / 0\nexcept (ValueError, ZeroDivisionError) as e:\n    print(e)").status == "finished"


def test_an_f_string_is_still_fine_because_its_expressions_are_checked_like_any_other():
    assert run("print(f'{1 + 1} and {np.zeros(2).shape}')").output == ["2 and (2,)"]
    assert run("x = np\nprint(f'{x.__class__}')").status == "rejected"


def test_a_format_call_is_told_to_use_an_f_string_not_that_it_reaches_the_file_system():
    assert "f-string" in (run("x = '{}'.format(1)").error or "")
