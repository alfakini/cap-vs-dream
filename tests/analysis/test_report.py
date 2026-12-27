"""The report page: every task on one page, what it counts, what it says about failures, and that it stays a static,
escaped file."""

from __future__ import annotations

import csv
import re
from html import unescape

import pytest

pytest.importorskip("scipy")  # the analysis runs on the Mac: the instance's Arena venv may not have it
pytest.importorskip("pandas")  # the analysis runs on the Mac: the instance's Arena venv may not have it

from phd_cap.analysis import report
from phd_cap.analysis.trials import COLUMNS


def trials(condition, wins, n=10, tag="", seed="0", seconds=10.0, budget=180.0, **failed):
    """``n`` layouts of a condition: the first ``wins`` solved, the others out of time with ``failed``'s columns."""
    return [
        {
            "condition": condition,
            "tag": tag,
            "seed": seed,
            "epoch": str(i),
            "scored": "True",
            "success": str(i < wins),
            "task_score": "1.0" if i < wins else "0.0",
            "seconds": str(seconds if i < wins else budget),
            "termination": "success" if i < wins else "max_steps",
            "instruction": "Put the battery in the bin.",
            **({} if i < wins else failed),
        }
        for i in range(n)
    ]


def write_task(tasks, name, rows):
    folder = tasks / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS} | {"task": name})
    return folder


def page(tasks, **by_task):
    """The page of the tasks given as ``T1=rows``, written under ``tasks``."""
    for name, rows in by_task.items():
        write_task(tasks, name, rows)
    return report.write(tasks).read_text()


def words(html):
    """The page's words, each element's between bars, entities read."""
    return unescape(re.sub(r"<[^>]+>", "|", html))


def test_the_overview_gives_each_tasks_layouts_solved_and_the_totals(tmp_path):
    one = trials("dream", 4) + trials("cap", 10) + trials("cap_vision", 7)
    two = trials("dream", 0) + trials("cap", 9)
    found = words(page(tmp_path, T1=one, T2=two))
    assert "|T1||4/10||10/10||7/10|" in found and "|T2||0/10||9/10||not run|" in found
    assert "|All||4/20 (20%)||19/20 (95%)||7/10 (70%)|" in found


def test_the_median_time_is_of_the_layouts_solved(tmp_path):
    rows = trials("dream", 3, seconds=40.0) + trials("cap", 10, seconds=11.0) + trials("cap_vision", 0)
    found = words(page(tmp_path, T1=rows, T2=trials("cap", 10)))
    assert "|T1||40 s||11 s||none solved|" in found and "|T2||not run||10 s||not run|" in found


def test_tasks_come_in_their_numbers_order(tmp_path):
    html = page(tmp_path, T10=trials("cap", 10), T2=trials("cap", 10))
    assert html.index('id="T2"') < html.index('id="T10"')


def test_only_the_evaluated_layouts_count_and_a_retry_stands_for_an_errored_layout(tmp_path):
    dream = trials("dream", 1, n=3)
    dream[2].update(scored="False", success="False", termination="")  # errored: no scores
    retry = [row | {"tag": "retry"} for row in trials("dream", 3, n=3)][2:]  # its rerun solved it
    others = trials("cap", 0, seed="1") + trials("cap", 0, tag="dev") + trials("lidar", 0)
    task = report.load(write_task(tmp_path, "T1", dream + retry + others))
    assert {e: t.success for e, t in task.runs["dream"].items()} == {0: True, 1: False, 2: True}
    assert task.runs["cap"] == {} and set(task.runs) == {"dream", "cap", "cap_vision"}
    assert "Layout 2 ended on an error and ran again on the same layout" in report.task_notes(task)[0]


def test_the_grid_shows_each_layouts_score_coloured_by_how_it_ended(tmp_path):
    dream = trials("dream", 1, n=3)
    dream[1]["task_score"] = "0.375"
    table = report.grid(report.load(write_task(tmp_path, "T5", dream)))
    cells = re.findall(r'<td class="(\w+)" title="([^"]*)">([^<]*)</td>', table)
    assert [(kind, score) for kind, _, score in cells] == [("ok", "1"), ("part", "0.38"), ("bad", "0")]
    assert unescape(cells[1][1]) == "Layout 1, Dream-1: score 0.38, ran out of time at 180 s"


def test_each_task_compares_its_conditions_on_the_layouts_they_share(tmp_path):
    later = [row | {"epoch": str(int(row["epoch"]) + 8)} for row in trials("cap_vision", 3, n=3)]
    task = report.load(write_task(tmp_path, "T1", trials("dream", 2) + trials("cap", 10) + later))
    found = words(report.pairs(task))
    # the oracle solved 8 layouts Dream-1 did not, and never the reverse: p = 2 / 2**8
    assert "|Dream-1 vs CaP oracle||2||0||8||0||0.008|" in found
    assert "Dream-1 vs CaP vision|" in found and "CaP oracle vs CaP vision|" in found  # layouts 8 and 9 shared
    alone = report.load(write_task(tmp_path, "T2", trials("cap", 10)))
    assert report.pairs(alone) == '<p class="sub">No two conditions share two layouts yet.</p>'


def test_the_task_details_say_why_each_layout_failed(tmp_path):
    vision = trials("cap_vision", 6, cause="place", perception_error="none")
    vision[6] |= {"perception_error": "wrong_object", "perception_detail": "'battery 3' was the orange fuse"}
    vision[7] |= {"perception_error": "wrong_object", "perception_detail": "'battery 1' was the white fuse"}
    vision[8] |= {"cause": "grasp"}
    dream = trials("dream", 0, n=3, budget=480.0)
    dream[0]["task_score"] = "0.25"
    notes = report.task_notes(report.load(write_task(tmp_path, "T5", dream + trials("cap", 10) + vision)))
    assert notes[0] == "Dream-1 solved 0 of 3. Layouts 0, 1, 2: ran out of time at 480 s, partial credit 0.25."
    assert notes[1] == "CaP oracle solved 10 of 10 in 10 s."
    assert notes[2] == (
        "CaP vision solved 6 of 10 in 10 s. Layouts 6, 7: SAM took another object for a part, scoring 0 ('battery 3'"
        " was the orange fuse. 'battery 1' was the white fuse). Layout 8: a pick failed, perception right, scoring 0."
        " Layout 9: a part did not end in its box, perception right, scoring 0."
    )


def test_without_an_evaluated_vision_run_the_details_tell_its_latest_pilot(tmp_path):
    rows = (
        trials("cap", 10)
        + trials("cap_vision", 3, n=3, seed="1", tag="dev2")
        + trials("cap_vision", 1, n=3, seed="1", tag="dev10", cause="holding", perception_error="unrecorded")
    )
    notes = report.task_notes(report.load(write_task(tmp_path, "T1", rows)))
    assert notes[-1] == (
        "CaP vision has not run on the evaluated layouts yet. Its latest pilot (dev10, seed 1, on other layouts)"
        " solved 1 of 3 in 10 s. Layouts 1, 2: a pick found the hand still full, perception not checked, scoring 0."
    )


def test_the_details_give_the_reasons_over_all_tasks(tmp_path):
    vision = trials("cap_vision", 8, perception_error="missed", perception_detail="nothing found for 'relay'")
    html = page(
        tmp_path,
        T1=trials("dream", 4, seconds=33.0) + trials("cap", 10, seconds=11.0) + vision,
        T2=trials("dream", 0) + trials("cap", 10),
    )
    found = words(html[html.index("<h2>Details</h2>") :])
    assert "the layouts solved: Dream-1 4 of 20, CaP oracle 20 of 20, CaP vision 8 of 10." in found
    assert "Dream-1 failed 16 layouts. Every one ran out of time" in found
    assert "In T2 it solved no layout. It never solved a layout CaP oracle did not." in found
    assert "its median time to success was 3.0 to 3.0 times CaP oracle's." in found
    assert "CaP vision failed 2 of 10 layouts, 2 by perception: SAM found nothing for a part (2)." in found


def test_the_rule_is_the_docstring_of_the_task_files_score_read_without_importing_it(tmp_path):
    folder = write_task(tmp_path, "T1", trials("cap", 10))
    docstring = '    """0.5 when the battery is inside\n    but not at rest."""\n'  # on two lines, as in a task file
    (folder / "task.py").write_text("import not_installed\n\n\ndef score(objects):\n" + docstring)
    task = report.load(folder)
    assert task.rule == "0.5 when the battery is inside but not at rest."
    assert "How a layout scores: 0.5 when the battery is inside but not at rest." in report.task_notes(task)


def test_the_page_is_static_escaped_and_written_whole(tmp_path):
    rows = trials("cap_vision", 0, perception_error="off", perception_detail="<script>alert(1)</script>")
    rows[0]["instruction"] = '"><img src=x>'
    html = page(tmp_path, T1=rows + trials("dream", 2))
    assert "<script" not in html and "<img" not in html and "&lt;script&gt;" in html
    assert not re.search(r"<link|<iframe|https?://", html) and html.startswith("<!doctype html>")
    assert (tmp_path / "report.html").is_file() and not list(tmp_path.glob("*.tmp"))


def test_the_report_command_refuses_when_no_task_has_results(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        report.main(["--tasks", str(tmp_path)])
    assert stop.value.code == 2 and "scripts/analysis.sh <task>" in capsys.readouterr().err
