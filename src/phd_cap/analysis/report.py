"""All tasks' results as one page, ``tasks/report.html``, written from every ``tasks/<task>/results.csv``.

    uv run python -m phd_cap.analysis.report

``scripts/analysis.sh`` writes it after every analysis and opens it. The page is static HTML, so it needs no network,
no script and no library. The paired tests come from :mod:`phd_cap.analysis.stats`, as in the
summary in the terminal.

It compares three conditions on the evaluated layouts (``--seed 0``, no tag): Dream-1, and CaP with the oracle's
perception and with the cameras'. A run tagged ``retry`` (``scripts/run.sh --trials``) replayed trials of the untagged
run that errored, on their layouts, and its scored trials take their place. Other runs (development seeds, other tags,
other conditions) stay out of the tables, but while CaP with the cameras has not run on the evaluated layouts, a task's
notes say what its latest pilot did.

The page: the layouts each condition solved and its median time to success, a row per task. Then each task: every
layout's score for each condition, the paired tests, and notes on why layouts failed. Then the reasons over all tasks.
The notes are written from the data (how each trial ended, its score, and the cause and perception verdict
:mod:`phd_cap.analysis.failures` gave it), so they stay true as runs are added.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from dataclasses import dataclass
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import median

import pandas as pd

from phd_cap.analysis import stats
from phd_cap.harness.runs import TASKS

EVAL_SEED, RETRY = "0", "retry"
CONDITIONS = {"dream": "Dream-1", "cap": "CaP oracle", "cap_vision": "CaP vision"}  # in the page's order
VISION = "cap_vision"
# Why a layout failed, in words: perception's verdict on a CaP trial with the cameras when perception failed it
# (failures.judge), else the trial's cause (failures.classify), else how a trial with no cause ended (Dream-1's).
VERDICTS = {
    "missed": "SAM found nothing for a part",
    "wrong_object": "SAM took another object for a part",
    "off": "perception put a part more than 2 cm off",
    "unseen": "a part moved after it was let go, unseen by the cameras",
}
CAUSES = {
    "program": "the program stopped",
    "perception": "a name was not found",
    "holding": "a pick found the hand still full",
    "grasp": "a pick failed",
    "place": "a part did not end in its box",
    "settle": "a part was still moving at the end",
    "timeout": "the program was still running when time ran out",
}
CAVEATS = (
    "CaP oracle reads each object's exact position and size from the simulator. That is privileged, so its result "
    "is an upper bound for CaP.",
    "CaP vision sees only the cameras, at 1280x720, where Dream-1 gets 320x176, so the two are not compared on equal "
    "images. Its program (cap_vision.py) is not cap_oracle.py, so the gap between the two CaP conditions is not all "
    "perception.",
    "Why a CaP vision layout failed is read from its perception's answers, each checked against the simulator's "
    "exact state and never shown to the program. Perception failed it when, by the call that failed, its latest answer "
    "about an object the program asked for was wrong: nothing found, another object, more than 2 cm off, or a part "
    "that moved unseen. Otherwise perception was right, and the cause named failed it.",
    "Ten layouts per task: a layout can flip between identical reruns, so a gap of one or two layouts is not a "
    "finding.",
)


@dataclass(frozen=True)
class Trial:
    """One layout's trial, with the columns of the CSV the page uses."""

    success: bool
    score: float | None  # the task score at the end: 1 when solved, partial credit otherwise
    seconds: float | None  # simulated seconds the trial lasted
    ended: str
    cause: str
    perception: str
    detail: str

    @property
    def why(self) -> str:
        """Why it failed, in words."""
        if self.perception in VERDICTS:
            return VERDICTS[self.perception]
        if self.cause:
            why = CAUSES.get(self.cause, self.cause)
            return why + {"none": ", perception right", "unrecorded": ", perception not checked"}.get(
                self.perception, ""
            )
        if self.ended == "max_steps":
            return "ran out of time" + (f" at {self.seconds:.0f} s" if self.seconds else "")
        return f"ended by {self.ended or 'an error'}"


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    rule: str  # how a failed layout scores, in the task file's words
    runs: dict[str, dict[int, Trial]]  # condition -> layout -> trial, on the evaluated layouts
    retried: dict[str, list[int]]  # condition -> the layouts whose trial is a retry's
    pilot: tuple[str, dict[int, Trial]] | None  # CaP vision's latest run elsewhere: "<tag>, seed <seed>", its trials


def _number(row: dict[str, str], key: str) -> float | None:
    return float(row[key]) if row.get(key) else None


def _trial(row: dict[str, str]) -> Trial:
    return Trial(
        success=row["success"] == "True",
        score=_number(row, "task_score"),
        seconds=_number(row, "seconds"),
        ended=row.get("termination", ""),
        cause=row.get("cause", ""),
        perception=row.get("perception_error", ""),
        detail=row.get("perception_detail", ""),
    )


def _natural(text: str) -> list[tuple[int, int, str]]:
    """``text`` to sort by with its numbers as numbers: dev2 before dev10, T2 before T10."""
    return [(1, int(part), "") if part.isdigit() else (0, 0, part) for part in re.split(r"(\d+)", text) if part]


def score_rule(task_file: Path) -> str:
    """How the task scores a layout it did not solve, in its own words: the docstring of the task file's ``score``, on
    one line. Read with ``ast``, so the file is not imported. "" when there is no such file or function."""
    if not task_file.is_file():
        return ""
    for node in ast.parse(task_file.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == "score":
            return " ".join((ast.get_docstring(node) or "").split())
    return ""


def load(folder: Path) -> Task:
    """A task's trials from ``folder/results.csv``: the evaluated layouts of each condition, and CaP vision's latest
    other run."""
    rows = pd.read_csv(folder / "results.csv", dtype=str, keep_default_na=False)
    rows = rows[rows["condition"].isin(CONDITIONS) & (rows["scored"] == "True")]
    evaluated = rows["tag"].isin(["", RETRY]) & (rows["seed"] == EVAL_SEED)
    runs: dict[str, dict[int, Trial]] = {c: {} for c in CONDITIONS}
    retried: dict[str, list[int]] = {c: [] for c in CONDITIONS}
    # The untagged run's trials first: a retry's trial only fills a layout whose trial errored (it has no scored row).
    for row in sorted(rows[evaluated].to_dict("records"), key=lambda r: r["tag"] == RETRY):
        trials, layout = runs[row["condition"]], int(row["epoch"])
        if layout not in trials:
            trials[layout] = _trial(row)
            if row["tag"] == RETRY:
                retried[row["condition"]].append(layout)
    pilot = None
    if len(pilots := rows[~evaluated & (rows["condition"] == VISION)]):
        (tag, seed), last = max(pilots.groupby(["tag", "seed"]), key=lambda g: (_natural(g[0][0]), g[0][1]))
        pilot = (f"{tag}, seed {seed}", {int(r["epoch"]): _trial(r) for r in last.to_dict("records")})
    instruction = rows["instruction"].iloc[0] if len(rows) else ""
    return Task(folder.name, instruction, score_rule(folder / "task.py"), runs, retried, pilot)


# -- numbers -------------------------------------------------------------------------------------------------------


def _solved(trials: dict[int, Trial]) -> str:
    return f"{sum(t.success for t in trials.values())}/{len(trials)}" if trials else "not run"


def _median_time(trials: dict[int, Trial]) -> float | None:
    times = [t.seconds for t in trials.values() if t.success and t.seconds is not None]
    return median(times) if times else None


def _score(score: float | None) -> str:
    return "" if score is None else f"{score:.2f}".rstrip("0").rstrip(".")


def _spread(scores: list[float]) -> str:
    """The scores, highest first, a repeat as "0.25 x2"."""
    counts = Counter(scores)
    return ", ".join(_score(s) + (f" x{counts[s]}" if counts[s] > 1 else "") for s in sorted(counts, reverse=True))


def _layouts(layouts: list[int]) -> str:
    return f"Layout{'s' if len(layouts) > 1 else ''} {', '.join(map(str, layouts))}"


def _and(items: list[str]) -> str:
    """ "T5", "T5 and T6", "T4, T5 and T6"."""
    return " and ".join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


# -- the words -----------------------------------------------------------------------------------------------------


def account(label: str, trials: dict[int, Trial], retried: list[int] | None = None) -> str:
    """What a condition did on a task's layouts: how many it solved and how fast, and why the others failed."""
    times = sorted({round(t.seconds) for t in trials.values() if t.success and t.seconds is not None})
    text = f"{label} solved {sum(t.success for t in trials.values())} of {len(trials)}"
    if times:
        text += f" in {times[0]} s" if len(times) == 1 else f" in {times[0]} to {times[-1]} s"
    text += "."
    failed: dict[str, list[int]] = {}
    for layout, trial in sorted(trials.items()):
        if not trial.success:
            failed.setdefault(trial.why, []).append(layout)
    for why, layouts in failed.items():
        credit = [trials[e].score for e in layouts if trials[e].score]
        details = list(dict.fromkeys(trials[e].detail for e in layouts if trials[e].detail))
        text += f" {_layouts(layouts)}: {why}"
        text += (
            f", partial credit {_spread(credit)}" if credit else ", scoring 0" if trials[layouts[0]].score == 0 else ""
        )
        text += f" ({'. '.join(details)})." if details else "."
    if retried:
        text += f" {_layouts(sorted(retried))} ended on an error and ran again on the same layout: the rerun is shown."
    return text


def task_notes(task: Task) -> list[str]:
    notes = [account(label, task.runs[c], task.retried[c]) for c, label in CONDITIONS.items() if task.runs[c]]
    if not task.runs[VISION]:
        note = "CaP vision has not run on the evaluated layouts yet."
        if task.pilot:
            name, trials = task.pilot
            note += " " + account(f"Its latest pilot ({name}, on other layouts)", trials)
        notes.append(note)
    if task.rule:
        notes.append(f"How a layout scores: {task.rule}")
    return notes


def details(tasks: list[Task]) -> list[str]:
    """The reasons over all tasks, a paragraph each."""

    def every(condition: str) -> list[tuple[str, Trial]]:
        return [(task.name, trial) for task in tasks for trial in task.runs[condition].values()]

    solved = []
    for condition, label in CONDITIONS.items():
        trials = every(condition)
        solved.append(
            f"{label} {sum(t.success for _, t in trials)} of {len(trials)}" if trials else f"{label} not run yet"
        )
    out = [f"Over the {len(tasks)} tasks, the layouts solved: {', '.join(solved)}."]

    if failed := [(name, t) for name, t in every("dream") if not t.success]:
        ended = Counter(t.ended for _, t in failed)
        text = f"Dream-1 failed {len(failed)} layouts. "
        if set(ended) == {"max_steps"}:
            text += "Every one ran out of time, none in a state the task refuses: it was still at work at the end."
        else:
            text += "They ended by " + ", ".join(f"{end or 'an error'} ({n})" for end, n in ended.items()) + "."
        best: dict[str, float] = {}
        for name, trial in failed:
            if trial.score:
                best[name] = max(best.get(name, 0.0), trial.score)
        if best:
            text += f" It earned partial credit on failed layouts of {_and(list(best))}, where each part in its box"
            text += " counts: at best " + _and([f"{_score(s)} in {name}" for name, s in best.items()]) + "."
        if unsolved := [
            t.name for t in tasks if t.runs["dream"] and not any(x.success for x in t.runs["dream"].values())
        ]:
            text += f" In {_and(unsolved)} it solved no layout."
        paired = [
            stats.compare(*({e: x.success for e, x in t.runs[c].items()} for c in ("dream", "cap"))) for t in tasks
        ]
        if any(paired) and not any(found[1].only_a for found in paired if found):
            text += " It never solved a layout CaP oracle did not."
        ratios = [d / c for t in tasks if (d := _median_time(t.runs["dream"])) and (c := _median_time(t.runs["cap"]))]
        if ratios:
            text += (
                f" Where it did solve layouts, its median time to success was {min(ratios):.1f} to {max(ratios):.1f}"
                " times CaP oracle's."
            )
        out.append(text)

    for condition in ("cap", VISION):
        found, label = [t for _, t in every(condition)], CONDITIONS[condition]
        if not found and condition == VISION:  # the pilots say what there is to say until it runs
            found = [t for task in tasks if task.pilot for t in task.pilot[1].values()]
            label = "CaP vision has not run on the evaluated layouts yet. Its latest pilots, on other layouts,"
        if failed := [t for t in found if not t.success]:
            by = sum(t.perception in VERDICTS for t in failed)
            whys = ", ".join(f"{why} ({n})" for why, n in Counter(t.why for t in failed).most_common())
            out.append(
                f"{label} failed {len(failed)} of {len(found)} layouts{f', {by} by perception' if by else ''}: {whys}."
            )
    return out


# -- HTML ----------------------------------------------------------------------------------------------------------


def _table(head: list[str], rows: list[list[str]], empty: str = "") -> str:
    """Column titles and rows, every cell escaped, the columns after the first aligned to the right."""
    if not rows:
        return f'<p class="sub">{escape(empty)}</p>'

    def line(tag: str, cells: list[str]) -> str:
        return "<tr>" + "".join(f"<{tag}{' class="num"' if i else ''}>{escape(c)}</{tag}>" for i, c in enumerate(cells))

    body = "".join(line("td", r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead>{line("th", head)}</tr></thead><tbody>{body}</tbody></table></div>'


def overview(tasks: list[Task]) -> str:
    rows = [[t.name, *(_solved(t.runs[c]) for c in CONDITIONS)] for t in tasks]
    total = []
    for condition in CONDITIONS:
        trials = [trial for t in tasks for trial in t.runs[condition].values()]
        wins = sum(t.success for t in trials)
        total.append(f"{wins}/{len(trials)} ({wins / len(trials):.0%})" if trials else "not run")
    return _table(["Task", *CONDITIONS.values()], [*rows, ["All", *total]])


def times(tasks: list[Task]) -> str:
    def cell(trials: dict[int, Trial]) -> str:
        found = _median_time(trials)
        return "not run" if not trials else "none solved" if found is None else f"{found:.0f} s"

    return _table(["Task", *CONDITIONS.values()], [[t.name, *(cell(t.runs[c]) for c in CONDITIONS)] for t in tasks])


def pairs(task: Task) -> str:
    rows = []
    for (a, label_a), (b, label_b) in combinations(CONDITIONS.items(), 2):
        found = stats.compare(
            {e: t.success for e, t in task.runs[a].items()}, {e: t.success for e, t in task.runs[b].items()}
        )
        if found:
            p = found[1]
            row = [f"{label_a} vs {label_b}", *map(str, (p.both, p.only_a, p.only_b, p.neither)), f"{p.p:.3f}"]
            rows.append(row)
    head = ["Comparison", "Both solved", "Only the first", "Only the second", "Neither", "p"]
    return _table(head, rows, "No two conditions share two layouts yet.")


def grid(task: Task) -> str:
    """Each layout's score (column) for each condition that ran (row), coloured solved, partial credit or nothing."""
    shown = {label: task.runs[c] for c, label in CONDITIONS.items() if task.runs[c]}
    layouts = sorted({e for trials in shown.values() for e in trials})

    def cell(label: str, layout: int, trial: Trial | None) -> str:
        if trial is None:
            return "<td></td>"
        kind = "ok" if trial.success else "part" if trial.score else "bad"
        solved = "solved" + (f" in {trial.seconds:.0f} s" if trial.seconds else "")
        how = solved if trial.success else f"score {_score(trial.score)}, {trial.why}"
        return f'<td class="{kind}" title="{escape(f"Layout {layout}, {label}: {how}")}">{_score(trial.score)}</td>'

    head = "<th></th>" + "".join(f"<th>{e}</th>" for e in layouts)
    rows = "".join(
        f"<tr><th>{escape(label)}</th>{''.join(cell(label, e, trials.get(e)) for e in layouts)}</tr>"
        for label, trials in shown.items()
    )
    return f'<div class="scroll"><table class="grid"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def task_section(task: Task) -> str:
    notes = "".join(f"<li>{escape(n)}</li>" for n in task_notes(task))
    board = grid(task) if any(task.runs.values()) else '<p class="sub">No condition has run its layouts yet.</p>'
    return f"""
    <section id="{escape(task.name)}"><h3>{escape(task.name)}: {escape(task.instruction)}</h3>
      {board}
      <h4>Pairwise comparison on the same layouts</h4>
      {pairs(task)}
      <h4>Task details</h4>
      <ul>{notes}</ul></section>"""


STYLE = """
:root {
  --bg:#fbfbfa; --fg:#1c1d1f; --muted:#5f6368; --line:#dcdcd8; --panel:#f1f1ee;
  --ok:#2f7d4f; --part:#c08a1e; --bad:#b4483c;
}
@media (prefers-color-scheme: dark) {
  :root { --bg:#16181a; --fg:#e8e8e6; --muted:#a2a6aa; --line:#33373a; --panel:#1f2224;
    --ok:#58b07c; --part:#d9a441; --bad:#e0796d; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, -apple-system, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 32px 16px 56px; display: flex; flex-direction: column; gap: 32px; }
h1 { font-size: 1.9rem; font-weight: 500; margin: 0; }
h2 { font-size: 1.3rem; font-weight: 600; margin: 0; }
h3 { font-size: 1.05rem; font-weight: 600; margin: 12px 0 0; }
h4 { font-size: 0.95rem; font-weight: 600; margin: 8px 0 0; }
p, ul { margin: 0; max-width: 72ch; }
ul { padding-left: 1.1em; display: flex; flex-direction: column; gap: 6px; }
.sub { color: var(--muted); font-size: 0.88rem; }
section { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.ok { background: var(--ok); } .part { background: var(--part); } .bad { background: var(--bad); }
.key { display: flex; gap: 16px; font-size: 0.85rem; color: var(--muted); }
.key i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; }
table.grid { width: auto; border-collapse: separate; border-spacing: 4px; }
.grid th, .grid td { border: 0; padding: 0; text-align: center; }
.grid tbody th { color: var(--fg); font-size: 0.95rem; text-align: left; padding-right: 12px; }
.grid td { width: 44px; min-width: 44px; height: 44px; border-radius: 4px; color: var(--bg); font-weight: 700;
  font-size: 0.8rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 7px 14px 7px 0; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--muted); font-weight: 400; font-size: 0.85rem; }
.num { text-align: right; }
.note { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; }
footer { color: var(--muted); font-size: 0.82rem; }
"""


def build(tasks: list[Task]) -> str:
    """The whole page, from the tasks :func:`load` read."""
    sections = "".join(task_section(t) for t in tasks)
    paragraphs = "".join(f"<p>{escape(p)}</p>" for p in details(tasks))
    caveats = "".join(f"<li>{escape(c)}</li>" for c in CAVEATS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Results</title><style>{STYLE}</style></head>
<body><main>
  <header><h1>Results</h1>
    <p class="sub">Dream-1 and Code as Policies, with the oracle's exact positions and with the cameras, on the same
    evaluated layouts of each task on the YAM station, simulated in Isaac Lab-Arena.</p></header>
  <section><h2>Overall</h2>
    <p class="sub">Layouts solved of the layouts run, per task.</p>
    {overview(tasks)}
    <h3>Median time to success</h3>
    <p class="sub">Simulated seconds from the start to the success, on the layouts solved. Every success includes the
    task's hold.</p>
    {times(tasks)}</section>
  <section><h2>Tasks</h2>
    <p class="sub">Each layout's task score at the end of its trial, from 0 to 1. The same layout number is the same
    arrangement of objects for every condition, so a column is a fair comparison. The pairwise comparison is an exact
    McNemar test on the layouts only one of the two solved: it has little power with few layouts.</p>
    <div class="key"><span><i class="ok"></i>solved</span><span><i class="part"></i>partial credit</span>
    <span><i class="bad"></i>nothing</span></div>{sections}</section>
  <section><h2>Details</h2>{paragraphs}
    <div class="note"><h4>Read before quoting</h4><ul>{caveats}</ul></div></section>
  <footer>From tasks/*/results.csv: the evaluated layouts (--seed 0, no tag, or the retry tag in place of errored
  trials). Regenerated by scripts/analysis.sh.</footer>
</main></body></html>
"""


def write(tasks: Path = TASKS) -> Path:
    """``report.html`` in ``tasks``, from the ``results.csv`` of each task folder in it. Written whole, then swapped
    in."""
    folders = sorted((p for p in tasks.iterdir() if (p / "results.csv").is_file()), key=lambda p: _natural(p.name))
    out = tasks / "report.html"
    tmp = out.with_suffix(".html.tmp")
    tmp.write_text(build([load(folder) for folder in folders]), encoding="utf-8")
    tmp.replace(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=TASKS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not list(args.tasks.glob("*/results.csv")):
        parser.error(f"no results.csv under {args.tasks}: run scripts/analysis.sh <task> first")
    print(write(args.tasks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
