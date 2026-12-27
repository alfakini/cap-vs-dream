"""The class report's assets: tables (CSV) and figures from the evaluated runs, their logs, videos and captures.

    uv run --with matplotlib python scripts/report_assets.py --out <folder> [--only tables,station,...] [--dry-run]

Groups (--only, comma-separated, all by default): tables, programs, station, layouts, scenes, sam, results, times,
sheets, methodology (needs rsvg-convert).

What it reads, all on this Mac:
- tasks/<task>/results.csv. The evaluated trials are the untagged runs on seed 0, with a --tag retry trial in place
  of one that ended on an error, as the report page counts them.
- the evaluated runs' logs (tasks/<task>/logs/<condition>[-retry]/*.json): each trial's reset seed, Dream-1's
  requests, and CaP's call transcripts with the audit of each answer.
- the videos scripts/pull.sh copied (tasks/<task>/logs/<condition>/videos/), for the contact sheets (ffmpeg).
- the captures of scripts/capture.sh (captures/<task>/1280x720/seed1-e<k>/) with SAM 3.1's answers saved by
  scripts/vision_benchmark.py, for the scene and segmentation figures. These are development layouts (seed 1).

Matplotlib is not a dependency of the project: ``--with matplotlib`` brings it for this run only.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from functools import cache
from math import comb, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("T1", "T2", "T3", "T4", "T5", "T6")
CONDITIONS = {"dream": "Dream-1", "cap": "CaP oracle", "cap_vision": "CaP vision"}  # the report's order
COLORS = {"dream": "#2a78d6", "cap": "#eb6834", "cap_vision": "#1baf7a"}
FIGURE_ORDER = ("dream", "cap_vision")  # the two compared conditions; CaP oracle only checked the setup
FIGURE_LABEL = {**CONDITIONS, "cap": "CaP oracle (reference)"}  # categorical slots 1 to 3, validated
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BACKING = {"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85}  # behind a label a line crosses
AXIS = {  # what each task varies, from PLAN.md (phase 5)
    "T1": "baseline",
    "T2": "unseen object",
    "T3": "attribute (colour)",
    "T4": "spatial relation",
    "T5": "category, two containers",
    "T6": "long horizon (three parts)",
}
CHART_AXIS = {
    "T1": "baseline",
    "T2": "unseen object",
    "T3": "color",
    "T4": "spatial",
    "T5": "category",
    "T6": "long horizon",
}
SHORT = {
    "T1": "T1: 9 V battery, four blocks",
    "T2": "T2: multimeter",
    "T3": "T3: orange fuse",
    "T4": "T4: part closest to the bin",
    "T5": "T5: fuses to bin, batteries to box",
    "T6": "T6: multimeter, spark plug, orange fuse",
}
TARGETS = {  # the objects the instruction asks for, as the audit names them
    "T1": {"battery"},
    "T2": {"multimeter"},
    "T3": {"orange fuse"},
    "T4": {"relay"},
    "T5": {"orange fuse", "white fuse", "battery 1", "battery 2"},
    "T6": {"multimeter", "spark plug", "orange fuse"},
}
WILDCARDS = {"part", "object", "small object"}  # kind words that name any part
JITTER_M = 0.03
CAPTURES = ROOT / "captures"
GROUPS = ("tables", "programs", "station", "layouts", "scenes", "sam", "results", "times", "sheets", "methodology")


# -- the evaluated trials ----------------------------------------------------------------------------------------------


def results(task: str) -> list[dict[str, str]]:
    with open(ROOT / "tasks" / task / "results.csv", newline="") as f:
        return list(csv.DictReader(f))


def evaluated(task: str) -> dict[tuple[str, int], dict[str, str]]:
    """(condition, layout) -> results.csv row: the untagged run on seed 0, a retry in place of an errored trial."""
    rows = results(task)
    out = {}
    for r in rows:
        if r["seed"] == "0" and r["tag"] == "" and r["condition"] in CONDITIONS:
            out[(r["condition"], int(r["epoch"]))] = r
    for r in rows:
        key = (r["condition"], int(r["epoch"]))
        if r["seed"] == "0" and r["tag"] == "retry" and key in out and out[key]["task_score"] == "":
            out[key] = r
    return out


def run_dir(task: str, row: dict[str, str]) -> Path:
    name = row["condition"] + (f"-{row['tag']}" if row["tag"] else "")
    return ROOT / "tasks" / task / "logs" / name


@cache
def log(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)["samples"][0]


def reset_seeds(sample: dict) -> list[int]:
    return [next(e["data"]["seed"] for e in events if e["kind"] == "reset") for events in sample["events"]]


@cache
def layout_seeds(task: str) -> tuple[int, ...]:
    """Each evaluated layout's reset seed, from the oracle run (the same for every condition and task)."""
    (path,) = (ROOT / "tasks" / task / "logs" / "cap").glob("*.json")
    return tuple(reset_seeds(log(path)))


def trial_index(task: str, row: dict[str, str]) -> tuple[dict, int]:
    """The trial's sample in its log and its index there, found by the layout's reset seed."""
    sample = log(run_dir(task, row) / row["log"])
    return sample, reset_seeds(sample).index(layout_seeds(task)[int(row["epoch"])])


# -- statistics --------------------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_mean(values: list[float], reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    means = np.random.default_rng(seed).choice(data, size=(reps, len(data)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


# -- CaP's transcripts -------------------------------------------------------------------------------------------------


def words(name: str) -> list[str]:
    return [w for w in re.sub(r"\s*\d+$", "", name.replace("_", " ")).split() if not any(ch.isdigit() for ch in w)]


def named_wrong(name: str, true: str) -> bool:
    """A name of a kind ("fuse 3", "spark plug") given to an object of another kind ("battery 2")."""
    kind = " ".join(words(name))
    return kind not in WILDCARDS and not set(words(name)) <= set(words(true))


def classify(task: str, transcript: dict) -> tuple[str, str]:
    """A failed CaP trial's cause from its call transcript: name_swap, not_found, empty_grasp or other, with the
    evidence. The order is the order of precedence."""
    picks = [c for c in transcript["calls"] if c["call"] == "pick"]
    seen_all = [s for c in transcript["calls"] for s in c.get("seen", []) if isinstance(s, dict)]

    def resolved(call: dict) -> str | None:
        name = call["args"][0]
        return next((s.get("is") for s in call.get("seen", []) if s.get("locate") == name and s.get("is")), None)

    swaps = []
    for c in picks:
        true = resolved(c)
        if true and named_wrong(c["args"][0], true) and f"'{c['args'][0]}' was the {true}" not in swaps:
            swaps.append(f"'{c['args'][0]}' was the {true}")
    if swaps:
        return "name_swap", "; ".join(swaps)
    error = transcript.get("error") or ""
    if error.startswith("UnknownObject"):
        return "not_found", error.removeprefix("UnknownObject: ")
    taken = {resolved(c) for c in picks if c["result"] and c["result"].get("ok")} - {None}
    if taken and not taken & TARGETS[task]:
        found = {s.get("is") for s in seen_all} & TARGETS[task]
        what = ", ".join(sorted(TARGETS[task]))
        took = ", ".join(sorted(taken))
        return "not_found", f"the {what} was {'found but not taken' if found else 'never found'}; it took the {took}"
    empty = [c for c in picks if c["result"] and c["result"].get("reason") == "empty_grasp"]
    if empty:
        offs = [s["off"] for c in empty for s in c.get("seen", []) if isinstance(s.get("off"), (int, float))]
        name = empty[0]["args"][0]
        return "empty_grasp", (
            f"{len(empty)} empty grasps on the {name}, measured {100 * min(offs):.1f} to {100 * max(offs):.1f} cm off"
        )
    return "other", (transcript.get("error") or "; ".join(transcript.get("output", []))[:200])


# -- tables ------------------------------------------------------------------------------------------------------------


def write_csv(out: Path, name: str, header: list[str], rows: list[list]) -> None:
    path = out / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  {path.relative_to(out)}: {len(rows)} rows")


def fmt(x: float | None, nd: int = 3) -> str:
    return "" if x is None else f"{x:.{nd}f}"


def trial_rows() -> list[dict]:
    """Every evaluated trial, with the log's extras: Dream-1's requests, CaP's cause of failure."""
    out = []
    for task in TASKS:
        for (cond, layout), r in sorted(
            evaluated(task).items(), key=lambda kv: (list(CONDITIONS).index(kv[0][0]), kv[0][1])
        ):
            sample, i = trial_index(task, r)
            requests = latency = cls = evidence = status = error = ""
            if cond == "dream":
                lat = [
                    e["data"]["latency_s"]
                    for e in sample["events"][i]
                    if e["kind"] == "inference" and e["data"].get("latency_s") is not None
                ]
                requests, latency = len(lat), fmt(statistics.median(lat), 3)
            else:
                tr = sample["policy_transcripts"][i]
                status, error = tr.get("status", ""), tr.get("error") or ""
                if r["success"] != "True":
                    cls, evidence = classify(task, tr)
            out.append(
                {
                    "task": task,
                    "condition": cond,
                    "label": CONDITIONS[cond],
                    "layout": layout,
                    "reset_seed": layout_seeds(task)[layout],
                    "rerun": "yes" if r["tag"] == "retry" else "",
                    "task_score": float(r["task_score"]),
                    "success": r["success"] == "True",
                    "seconds": float(r["seconds"]),
                    "termination": r["termination"],
                    "dream_requests": requests,
                    "dream_median_latency_s": latency,
                    "program_status": status,
                    "program_error": error,
                    "audit_stage": r["stage"],
                    "audit_cause": r["cause"],
                    "audit_perception_error": r["perception_error"],
                    "audit_detail": r["perception_detail"],
                    "failure_class": cls,
                    "failure_evidence": evidence,
                }
            )
    return out


def tables(out: Path) -> None:
    trials = trial_rows()
    keys = list(trials[0])
    write_csv(out, "trials.csv", keys, [[t[k] for k in keys] for t in trials])

    by = defaultdict(list)
    for t in trials:
        by[(t["task"], t["condition"])].append(t)
        by[("All", t["condition"])].append(t)
    rows = []
    for task in (*TASKS, "All"):
        for cond in CONDITIONS:
            ts = by[(task, cond)]
            k, n = sum(t["success"] for t in ts), len(ts)
            lo, hi = wilson(k, n)
            scores = [t["task_score"] for t in ts]
            slo, shi = bootstrap_mean(scores)
            secs = [t["seconds"] for t in ts if t["success"]]
            rows.append(
                [
                    task,
                    cond,
                    CONDITIONS[cond],
                    k,
                    n,
                    fmt(k / n),
                    fmt(lo),
                    fmt(hi),
                    fmt(statistics.mean(scores)),
                    fmt(slo),
                    fmt(shi),
                    fmt(statistics.median(secs), 1) if secs else "",
                    fmt(min(secs), 1) if secs else "",
                    fmt(max(secs), 1) if secs else "",
                ]
            )
    write_csv(
        out,
        "summary.csv",
        [
            "task",
            "condition",
            "label",
            "solved",
            "layouts",
            "success_rate",
            "wilson_lo",
            "wilson_hi",
            "mean_score",
            "mean_score_boot_lo",
            "mean_score_boot_hi",
            "median_seconds_to_success",
            "min_seconds",
            "max_seconds",
        ],
        rows,
    )

    solved = {(t["task"], t["condition"], t["layout"]): t["success"] for t in trials}
    rows = []
    for a, b in (("dream", "cap"), ("dream", "cap_vision"), ("cap", "cap_vision")):
        for task in (*TASKS, "All"):
            pairs = [
                (solved[(tk, a, e)], solved[(tk, b, e)])
                for tk in (TASKS if task == "All" else (task,))
                for e in range(10)
            ]
            both, only_a = sum(x and y for x, y in pairs), sum(x and not y for x, y in pairs)
            only_b, neither = sum(y and not x for x, y in pairs), sum(not x and not y for x, y in pairs)
            p = mcnemar(only_a, only_b)
            rows.append(
                [
                    task,
                    f"{CONDITIONS[a]} vs {CONDITIONS[b]}",
                    both,
                    only_a,
                    only_b,
                    neither,
                    f"{p:.2g}" if p < 0.001 else f"{p:.4f}",
                    "yes" if task != "All" and p < 0.05 / 6 else "",
                ]
            )
    write_csv(
        out,
        "mcnemar.csv",
        ["task", "comparison", "both_solved", "only_first", "only_second", "neither", "p_exact", "bonferroni_6_tasks"],
        rows,
    )

    fails = [t for t in trials if t["condition"] == "cap_vision" and not t["success"]]
    write_csv(
        out,
        "cap_vision_failures.csv",
        [
            "task",
            "layout",
            "task_score",
            "failure_class",
            "failure_evidence",
            "program_status",
            "program_error",
            "audit_cause",
            "audit_perception_error",
            "audit_detail",
        ],
        [
            [
                t["task"],
                t["layout"],
                t["task_score"],
                t["failure_class"],
                t["failure_evidence"],
                t["program_status"],
                t["program_error"],
                t["audit_cause"],
                t["audit_perception_error"],
                t["audit_detail"],
            ]
            for t in fails
        ],
    )
    counts = Counter((t["task"], t["failure_class"]) for t in fails)
    classes = ("name_swap", "not_found", "empty_grasp", "other")
    write_csv(
        out,
        "cap_vision_failure_classes.csv",
        ["task", *classes, "failed", "layouts"],
        [[task, *(counts[(task, c)] for c in classes), sum(counts[(task, c)] for c in classes), 10] for task in TASKS]
        + [["All", *(sum(counts[(task, c)] for task in TASKS) for c in classes), len(fails), 60]],
    )

    dream = [t for t in trials if t["condition"] == "dream"]
    write_csv(
        out,
        "dream_requests.csv",
        [
            "task",
            "layouts",
            "requests_total",
            "requests_per_trial_min",
            "requests_per_trial_max",
            "median_latency_s",
            "max_steps",
            "rows_per_request",
        ],
        [
            [
                task,
                10,
                sum(t["dream_requests"] for t in dream if t["task"] == task),
                min(t["dream_requests"] for t in dream if t["task"] == task),
                max(t["dream_requests"] for t in dream if t["task"] == task),
                fmt(statistics.median(float(t["dream_median_latency_s"]) for t in dream if t["task"] == task), 3),
                experiments()["tasks"][task].get("max_steps", experiments()["defaults"]["max_steps"]),
                experiments()["conditions"]["dream"]["policy_args"]["rows_per_request"],
            ]
            for task in TASKS
        ],
    )

    task_table(out)
    condition_table(out)
    layouts_table(out)
    station_table(out)
    sam_table(out)
    pilots_table(out)
    round1_table(out)


@cache
def experiments() -> dict:
    with open(ROOT / "tasks" / "experiments.toml", "rb") as f:
        return tomllib.load(f)


@cache
def task_file(task: str):
    from yam_arena import task_file as tf

    return tf.load(ROOT / "tasks" / task / "task.py")


def task_table(out: Path) -> None:
    from phd_cap.harness import jitter

    exp = experiments()
    rows = []
    for task in TASKS:
        t, spec = task_file(task), exp["tasks"][task]
        turns = jitter.ranges(t)
        loose = [o.name for o in t.objects if o.free]
        steps = spec.get("max_steps", exp["defaults"]["max_steps"])
        rows.append(
            [
                task,
                AXIS[task],
                spec["instruction"],
                spec["title"],
                " ".join(sorted(TARGETS[task])),
                "; ".join(loose),
                "; ".join(o.name for o in t.objects if not o.free),
                steps,
                steps / exp["defaults"]["embodiment_args"]["control_hz"],
                100 * JITTER_M,
                "; ".join(f"{n} {math.degrees(turns[n]):.0f}" for n in loose),
            ]
        )
    write_csv(
        out,
        "tasks.csv",
        [
            "task",
            "axis",
            "instruction",
            "title",
            "targets",
            "loose_parts",
            "fixed_containers",
            "max_steps",
            "max_seconds",
            "shift_cm_each_way",
            "turn_deg_each_way",
        ],
        rows,
    )


def condition_table(out: Path) -> None:
    exp = experiments()
    d = exp["defaults"]["embodiment_args"]
    rows = []
    for cond, label in CONDITIONS.items():
        c = exp["conditions"][cond]
        pa, ea = c.get("policy_args", {}), c.get("embodiment_args", {})
        perception = {
            "dream": "camera images (top and both wrists)",
            "cap": "oracle: exact simulator state",
            "cap_vision": "SAM 3.1 masks of the top and wrist cameras",
        }[cond]
        frames = (
            f"{ea['frame_width']}x{ea['frame_height']}"
            if "frame_width" in ea
            else f"{d['cam_width']}x{d['cam_height']}"
        )
        rows.append(
            [
                cond,
                label,
                c["policy"],
                c.get("embodiment", exp["defaults"]["embodiment"]),
                perception,
                f"{d['cam_width']}x{d['cam_height']}",
                frames,
                pa.get("model", "claude-opus-5-5 (offline, phd-cap gen)" if cond != "dream" else ""),
                pa.get("program", ""),
                pa.get("rows_per_request", ""),
                pa.get("hold_s", ""),
                pa.get("think_s", ""),
            ]
        )
    write_csv(
        out,
        "conditions.csv",
        [
            "condition",
            "label",
            "policy",
            "embodiment",
            "perception",
            "observation_px",
            "perception_px",
            "model",
            "program",
            "rows_per_request",
            "hold_s",
            "think_s",
        ],
        rows,
    )


def layout_poses(task: str) -> list[dict]:
    """Each loose part's pose as a seeded reset places it, before the scene settles: yam_arena's shift
    (default_rng(seed), uniform within object_jitter, one x-y draw per loose object in the task file's order) and
    phd_cap.harness.jitter's turn."""
    from phd_cap.harness import jitter

    t = task_file(task)
    specs = {o.name: o for o in t.objects}
    out = []
    for layout, seed in enumerate(layout_seeds(task)):
        rng = np.random.default_rng(seed)
        turns = jitter.draws(t, seed)
        for name in t.free_objects:
            dx, dy = rng.uniform(-JITTER_M, JITTER_M, size=2)
            o = specs[name]
            out.append(
                {
                    "task": task,
                    "layout": layout,
                    "seed": seed,
                    "object": name,
                    "x0": o.pos[0],
                    "y0": o.pos[1],
                    "dx": dx,
                    "dy": dy,
                    "x": o.pos[0] + dx,
                    "y": o.pos[1] + dy,
                    "turn": turns[name],
                    "size_x": o.size[0],
                    "size_y": o.size[1],
                }
            )
    return out


def oracle_positions(task: str) -> dict[tuple[int, str], tuple[float, float]]:
    """Where the oracle first located each object in each evaluated layout (after the reset settled)."""
    out = {}
    for (cond, layout), r in evaluated(task).items():
        if cond != "cap":
            continue
        sample, i = trial_index(task, r)
        for c in sample["policy_transcripts"][i]["calls"]:
            if c["call"] == "locate" and isinstance(c.get("result"), dict) and "pos" in c["result"]:
                out.setdefault((layout, c["args"][0].replace(" ", "_")), tuple(c["result"]["pos"][:2]))
    return out


def layouts_table(out: Path) -> None:
    rows = []
    for task in TASKS:
        oracle = oracle_positions(task)
        for p in layout_poses(task):
            ox, oy = oracle.get((p["layout"], p["object"]), (None, None))
            rows.append(
                [
                    task,
                    p["layout"],
                    p["seed"],
                    p["object"],
                    fmt(p["x0"], 4),
                    fmt(p["y0"], 4),
                    fmt(100 * p["dx"], 2),
                    fmt(100 * p["dy"], 2),
                    fmt(math.degrees(p["turn"]), 1),
                    fmt(p["x"], 4),
                    fmt(p["y"], 4),
                    fmt(ox, 4),
                    fmt(oy, 4),
                    fmt(100 * math.hypot(ox - p["x"], oy - p["y"]), 2) if ox is not None else "",
                ]
            )
    write_csv(
        out,
        "layouts.csv",
        [
            "task",
            "layout",
            "reset_seed",
            "object",
            "x_default_m",
            "y_default_m",
            "shift_x_cm",
            "shift_y_cm",
            "turn_deg",
            "x_m",
            "y_m",
            "oracle_first_x_m",
            "oracle_first_y_m",
            "settle_offset_cm",
        ],
        rows,
    )


def quat_matrix(xyzw) -> np.ndarray:
    x, y, z, w = xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def top_camera():
    from yam_arena import station

    cam = station.top_camera()
    return cam, np.asarray(cam.pos), quat_matrix(cam.rot_xyzw)


def table_hit(u: float, v: float) -> np.ndarray:
    """Where the top camera's ray through pixel (u, v) of its 640x360 image meets the table (OpenGL camera frame)."""
    from yam_arena import station

    cam, p, r = top_camera()
    lens = cam.lens
    d = r @ np.array([(u - lens.cx) / lens.fx, -(v - lens.cy) / lens.fy, -1.0])
    return p + (station.TABLE_TOP - p[2]) / d[2] * d


def station_table(out: Path) -> None:
    from yam_arena import station

    cam, p, r = top_camera()
    forward = r @ np.array([0.0, 0.0, -1.0])
    lens = cam.lens
    t1, t5 = task_file("T1"), task_file("T5")
    bin_, box = (
        next(o for o in t1.objects if o.name == "picking_bin"),
        next(o for o in t5.objects if o.name == "small_box"),
    )
    centre = table_hit(lens.cx, lens.cy)
    rows = [
        ["table_top_z", fmt(station.TABLE_TOP, 4), "m", "yam_arena.station.TABLE_TOP"],
        ["table_size_x_y", f"{station.TABLE_SIZE[0]} x {station.TABLE_SIZE[1]}", "m", "yam_arena.station.TABLE_SIZE"],
        [
            "table_centre_x_y",
            f"{station.TABLE_CENTER[0]:.2f}, {station.TABLE_CENTER[1]:.2f}",
            "m",
            "yam_arena.station.TABLE_CENTER",
        ],
        ["left_arm_base_x_y_z", ", ".join(f"{v:.3f}" for v in station.BASES["left"]), "m", "yam_arena.station.BASES"],
        ["right_arm_base_x_y_z", ", ".join(f"{v:.3f}" for v in station.BASES["right"]), "m", "yam_arena.station.BASES"],
        ["top_camera", "Intel RealSense D435, calibrated pose", "", "yam_arena.station.top_camera"],
        ["top_camera_x_y_z", ", ".join(f"{v:.3f}" for v in p), "m", "yam_arena.station.top_camera"],
        ["top_camera_height_above_table", fmt(p[2] - station.TABLE_TOP, 3), "m", "computed"],
        ["top_camera_pitch_below_horizontal", fmt(math.degrees(math.asin(-forward[2])), 1), "deg", "computed"],
        ["top_camera_optical_axis_hits_table_x_y", f"{centre[0]:.3f}, {centre[1]:.3f}", "m", "computed"],
        [
            "top_camera_fov_h_v",
            f"{math.degrees(2 * math.atan(lens.width / 2 / lens.fx)):.1f}, "
            f"{math.degrees(2 * math.atan(lens.height / 2 / lens.fy)):.1f}",
            "deg",
            "640x360 intrinsics",
        ],
        ["wrist_cameras", "Intel RealSense D405, one in each gripper link", "", "yam_arena.station.wrist_camera"],
        ["render_px", "640x360, resized to 320x176 for every observation", "", "tasks/experiments.toml"],
        ["cap_vision_perception_px", "1280x720 (top and both wrists)", "", "tasks/experiments.toml"],
        ["control_hz", str(experiments()["defaults"]["embodiment_args"]["control_hz"]), "Hz", "tasks/experiments.toml"],
        ["picking_bin_centre_x_y", f"{bin_.pos[0]:.2f}, {bin_.pos[1]:.2f}", "m", "tasks/T1/task.py"],
        [
            "picking_bin_size_x_y_z",
            " x ".join(f"{v:.3f}" for v in bin_.size),
            "m",
            "tasks/T1/task.py (front wall 0.065)",
        ],
        ["small_box_centre_x_y", f"{box.pos[0]:.2f}, {box.pos[1]:.2f}", "m", "tasks/T5/task.py (T5 only)"],
        ["small_box_size_x_y_z", " x ".join(f"{v:.3f}" for v in box.size), "m", "tasks/T5/task.py"],
        [
            "object_shift",
            f"uniform within +-{100 * JITTER_M:.0f} cm in x and in y, each loose part",
            "",
            "yam_arena reset, default_rng(seed)",
        ],
        [
            "object_turn",
            "uniform within +-YAW_JITTER about the vertical, each loose part",
            "",
            "phd_cap.harness.jitter, default_rng([seed, 1])",
        ],
    ]
    write_csv(out, "station.csv", ["quantity", "value", "unit", "source"], rows)


def decode(item: dict) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """A saved detection's box and its mask over that box (as phd_cap.vision.sam3_service.decode)."""
    x0, y0, x1, y1 = (int(v) for v in item["box"])
    bits = np.unpackbits(np.frombuffer(base64.b64decode(item["mask"]), np.uint8))
    return (x0, y0, x1, y1), bits[: (y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0) > 0


def iou(a, b) -> float:
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union else 0.0


def sam_table(out: Path) -> None:
    rows = []
    for task in TASKS:
        for folder in sorted((CAPTURES / task / "1280x720").glob("seed*-e*")):
            path = folder / "sam3-top_cam.json"
            if not path.exists():
                continue
            d = json.loads(path.read_text())
            for phrase, dets in d["phrases"].items():
                if not dets:
                    rows.append([task, folder.name, phrase, 0, "", "", ""])
                    continue
                best = max(dets, key=lambda x: x["score"])
                name, box = max(d["truths"].items(), key=lambda kv: iou(best["box"], kv[1]))
                overlap = iou(best["box"], box)
                rows.append(
                    [
                        task,
                        folder.name,
                        phrase,
                        len(dets),
                        fmt(best["score"], 2),
                        name if overlap >= 0.3 else "(none)",
                        fmt(overlap, 2),
                    ]
                )
    write_csv(
        out,
        "sam_captures.csv",
        ["task", "capture", "phrase", "detections", "best_score", "best_match", "best_iou"],
        rows,
    )


def pilots_table(out: Path) -> None:
    rows = []
    for task in TASKS:
        g = defaultdict(list)
        for r in results(task):
            if r["condition"] == "cap_vision" and r["tag"].startswith("dev"):
                g[(r["tag"], r["seed"])].append(r["success"] == "True")
        rows += [[task, tag, seed, len(v), sum(v)] for (tag, seed), v in sorted(g.items())]
    write_csv(out, "cap_vision_pilots.csv", ["task", "tag", "seed", "trials", "solved"], rows)


def round1_table(out: Path) -> None:
    rows = []
    for task in TASKS:
        path = ROOT / "backup" / "v1" / "tasks" / task / "results.csv"
        if not path.exists():
            continue
        g = defaultdict(list)
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                g[(r["condition"], r["tag"], r["seed"])].append(r["success"] == "True")
        rows += [[task, c, t, s, len(v), sum(v)] for (c, t, s), v in sorted(g.items())]
    write_csv(out, "round1.csv", ["task", "condition", "tag", "seed", "trials", "solved"], rows)


# -- the CaP programs --------------------------------------------------------------------------------------------------


def request_of(program: Path) -> Path:
    """The code-generation record a committed program names in its header ("# Request <id> in tasks/...")."""
    match = re.search(r"# Request (\w+) in (\S+?)/?,", program.read_text())
    if not match:
        raise ValueError(f"{program}: no request named in its header")
    return ROOT / match.group(2) / f"{match.group(1)}.json"


def programs(out: Path) -> None:
    """Each task's two committed programs, the diff between them, the two system prompts, and the requests' tokens."""
    import difflib

    folder = out / "programs"
    rows, prompts = [], {}
    for task in TASKS:
        (folder / task).mkdir(parents=True, exist_ok=True)
        texts = {}
        for perception in ("oracle", "vision"):
            program = ROOT / "tasks" / task / f"cap_{perception}.py"
            texts[perception] = program.read_text()
            (folder / task / program.name).write_text(texts[perception])
            record = json.loads(request_of(program).read_text())
            request, response = record["request"], record["response"]
            prompts.setdefault(perception, request["system"])
            rows.append(
                [
                    task,
                    perception,
                    request_of(program).stem,
                    request["model"],
                    request.get("effort", ""),
                    response["usage"]["input_tokens"],
                    response["usage"]["output_tokens"],
                    response.get("stop_reason", ""),
                    len(texts[perception].splitlines()),
                ]
            )
        diff = difflib.unified_diff(
            texts["oracle"].splitlines(keepends=True),
            texts["vision"].splitlines(keepends=True),
            f"{task}/cap_oracle.py",
            f"{task}/cap_vision.py",
        )
        (folder / task / "oracle_to_vision.diff").write_text("".join(diff))
    for perception, text in prompts.items():
        (folder / f"system_prompt_{perception}.txt").write_text(text)
    print(f"  programs/: {2 * len(TASKS)} programs, {len(TASKS)} diffs, {len(prompts)} system prompts")
    write_csv(
        out,
        "codegen.csv",
        [
            "task",
            "perception",
            "request",
            "model",
            "effort",
            "input_tokens",
            "output_tokens",
            "stop_reason",
            "program_lines",
        ],
        rows,
    )


# -- figures -----------------------------------------------------------------------------------------------------------


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    pyplot.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )
    return pyplot


def save(fig, out: Path, name: str, pdf: bool = True) -> None:
    path = out / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    if pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"  figures/{name}{'.pdf, .png' if pdf else '.png'}")


def footprint(x: float, y: float, sx: float, sy: float, turn: float) -> np.ndarray:
    """The corners (x, y) of a part's footprint: its world-aligned size at spawn, turned ``turn`` about its centre."""
    c, s = math.cos(turn), math.sin(turn)
    corners = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
    return corners @ np.array([[c, s], [-s, c]]) + (x, y)


def arm_chain(side: str) -> tuple[np.ndarray, np.ndarray]:
    """The arm's link origins at the ready pose (base to the tool point), and its wrist camera's position, in the
    world: yam_arena's URDF forward kinematics, the READY joints and the calibrated wrist mount."""
    from yam_arena import analysis, demo, ik, station

    base = station.BASES[side]
    poses = analysis.fk_link_poses_world({f"joint{i}": q for i, q in enumerate(demo.READY, start=1)}, base)
    tcp, _ = ik.tcp_pose(np.asarray(demo.READY), base)
    chain = [poses[k][:3, 3] for k in ("base", "link1", "link2", "link3", "link4", "link5", "gripper")] + [tcp]
    camera = poses["gripper"] @ np.r_[station.wrist_camera(side).pos, 1.0]
    return np.array(chain), camera[:3]


def station_figure(out: Path) -> None:
    from matplotlib.patches import Polygon, Rectangle
    from yam_arena import station

    pyplot = plt()
    fig, (top, side) = pyplot.subplots(1, 2, figsize=(6.3, 3.5), gridspec_kw={"width_ratios": [1.0, 1.05]})
    tx0, tx1 = station.TABLE_CENTER[0] - station.TABLE_SIZE[0] / 2, station.TABLE_CENTER[0] + station.TABLE_SIZE[0] / 2
    ty0, ty1 = station.TABLE_CENTER[1] - station.TABLE_SIZE[1] / 2, station.TABLE_CENTER[1] + station.TABLE_SIZE[1] / 2
    top_z = station.TABLE_TOP
    cam, p, r = top_camera()
    lens = cam.lens
    pitch = math.degrees(math.asin(-(r @ np.array([0.0, 0.0, -1.0]))[2]))
    bin_ = next(o for o in task_file("T1").objects if o.name == "picking_bin")
    box = next(o for o in task_file("T5").objects if o.name == "small_box")
    arms = {s: arm_chain(s) for s in ("left", "right")}
    blue, wood, brown = "#2a78d6", "#efe6d2", "#7a5a3a"

    # top view: the page's horizontal is y, flipped so the robot's left is on the left; x runs up the page
    def poly(xy, **kw):
        top.add_patch(Polygon(np.c_[xy[:, 1], xy[:, 0]], closed=True, **kw))

    poly(np.array([[tx0, ty0], [tx1, ty0], [tx1, ty1], [tx0, ty1]]), facecolor=wood, edgecolor=MUTED, lw=0.8)
    near = table_hit(lens.cx, lens.height)[0]  # the top camera sees the table from this x on, to beyond its far edge
    top.axhspan(tx0, near, color="#bdbab3", alpha=0.6, zorder=1.5, lw=0)
    top.text(0.70, (tx0 + near) / 2, "out of the top camera's view", va="center", ha="left", fontsize=5.5, color=MUTED)
    for o, ls, label in ((bin_, "-", "picking\nbin"), (box, (0, (3, 2)), "small box\n(T5 only)")):
        poly(
            footprint(o.pos[0], o.pos[1], o.size[0], o.size[1], 0.0),
            facecolor="#c9a27a",
            alpha=0.6,
            edgecolor=brown,
            lw=0.8,
            ls=ls,
        )
        top.text(o.pos[1], o.pos[0], label, ha="center", va="center", fontsize=6)
    for o in task_file("T1").objects:
        if o.free:
            colour = getattr(o, "color", None) or (0.35, 0.35, 0.35)
            poly(footprint(o.pos[0], o.pos[1], o.size[0], o.size[1], 0.0), facecolor=colour, edgecolor=INK, lw=0.4)
    for name, (chain, camera) in arms.items():
        top.plot(
            [chain[0, 1], chain[-1, 1]], [chain[0, 0], chain[-1, 0]], color="#222", lw=0.8, ls=(0, (1, 1.5)), zorder=4
        )
        top.add_patch(Rectangle((chain[0, 1] - 0.04, chain[0, 0] - 0.04), 0.08, 0.08, facecolor="#222", zorder=4))
        top.plot([chain[-1, 1]], [chain[-1, 0]], marker="v", ms=5, color="#222", zorder=5)
        top.plot([camera[1]], [camera[0]], marker="o", ms=4.5, color=blue, mec="white", mew=0.6, zorder=5)
        outward = 1 if chain[0, 1] > 0 else -1  # label on the table's outer side of the base
        top.text(
            chain[0, 1] + outward * 0.055,
            chain[0, 0],
            f"{name} arm\ny = {chain[0, 1]:+.3f} m",
            ha="right" if outward > 0 else "left",
            va="center",
            fontsize=6,
        )
    top.plot([p[1]], [p[0]], marker="s", color=blue, ms=6, zorder=5)
    top.annotate(
        f"top camera (D435),\n{p[2] - top_z:.2f} m above the table",
        (p[1], p[0]),
        xytext=(0.03, -0.33),
        ha="center",
        va="top",
        fontsize=6,
        color=blue,
        arrowprops={"arrowstyle": "-", "color": blue, "lw": 0.6},
    )
    gx, gy = -0.42, -0.50  # the frame's glyph, in the free corner below the table
    top.annotate("", xy=(gy, gx + 0.1), xytext=(gy, gx), arrowprops={"arrowstyle": "->", "lw": 0.8})
    top.annotate("", xy=(gy + 0.1, gx), xytext=(gy, gx), arrowprops={"arrowstyle": "->", "lw": 0.8})
    top.text(gy + 0.012, gx + 0.11, "x", fontsize=6.5)
    top.text(gy + 0.11, gx - 0.012, "y", fontsize=6.5, ha="right", va="top")
    top.set_xlim(0.72, -0.72)
    top.set_ylim(-0.50, 1.0)
    top.set_aspect("equal")
    top.set_xlabel("y (m)")
    top.set_ylabel("x (m)")
    top.set_title("Top view, T1's parts at their default poses", fontsize=7.5)
    top.text(
        0.0,
        0.94,
        "triangles: tool points at the ready pose; dots: wrist cameras",
        ha="center",
        fontsize=5.5,
        color=MUTED,
    )

    # side view: x to the right, z up
    side.add_patch(Rectangle((tx0, top_z - 0.03), tx1 - tx0, 0.03, facecolor=wood, edgecolor=MUTED, lw=0.8))
    chain, camera = arms["left"]
    side.plot(chain[:, 0], chain[:, 2], color="#222", lw=2.2, solid_capstyle="round", zorder=4)
    side.add_patch(Rectangle((chain[0, 0] - 0.04, top_z), 0.08, chain[0, 2] - top_z + 0.01, facecolor="#222", zorder=4))
    side.plot([camera[0]], [camera[2]], marker="o", ms=4.5, color=blue, mec="white", mew=0.6, zorder=5)
    side.annotate(
        "wrist camera\n(D405)",
        (camera[0], camera[2]),
        xytext=(0.17, 1.19),
        fontsize=6,
        color=blue,
        bbox=BACKING,
        arrowprops={"arrowstyle": "-", "color": blue, "lw": 0.6},
    )
    side.text(
        -0.15, top_z + 0.03, "arm at the\nready pose", ha="right", va="bottom", fontsize=6, bbox=BACKING, zorder=6
    )
    bx0, bx1 = bin_.pos[0] - bin_.size[0] / 2, bin_.pos[0] + bin_.size[0] / 2
    side.plot([bx0, bx0, bx1, bx1], [top_z + 0.065, top_z, top_z, top_z + bin_.size[2]], color=brown, lw=1.2)
    side.text(
        bx1 + 0.03,
        top_z + 0.02,
        "picking bin:\nfront wall 6.5 cm,\nback wall 13.6 cm",
        ha="left",
        va="bottom",
        fontsize=6,
    )
    for v, ls in ((0, (0, (3, 2))), (lens.height, (0, (3, 2))), (lens.cy, "-")):
        hit = table_hit(lens.cx, v)
        side.plot([p[0], hit[0]], [p[2], hit[2]], color=blue, lw=0.8, ls=ls)
    side.plot([p[0]], [p[2]], marker="s", color=blue, ms=6, zorder=5)
    side.text(
        0.06,
        1.79,
        f"top camera (D435): optical axis\n{pitch:.0f} deg below horizontal,\nvertical field of view dashed",
        fontsize=6,
        color=blue,
        va="top",
    )
    side.annotate(
        "",
        xy=(p[0] - 0.07, top_z),
        xytext=(p[0] - 0.07, p[2]),
        arrowprops={"arrowstyle": "<->", "lw": 0.6, "color": MUTED},
    )
    side.text(
        p[0] - 0.09, (p[2] + top_z) / 2, f"{p[2] - top_z:.2f} m", rotation=90, ha="right", va="center", fontsize=6
    )
    side.set_xlim(-0.42, 1.02)
    side.set_ylim(0.66, 1.80)
    side.set_aspect("equal")
    side.set_xlabel("x (m)")
    side.set_ylabel("z (m)")
    side.set_title("Side view, left arm", fontsize=7.5)
    fig.text(
        0.5,
        -0.01,
        "World frame: x forward, y left, z up; origin midway between the arm bases.",
        ha="center",
        fontsize=6,
        color=MUTED,
    )
    fig.tight_layout()
    save(fig, out, "station_diagram")
    pyplot.close(fig)


LAYOUT_LABELS = {  # (task, part): (x, y, ha, va) where the default place below the part collides (y axis flipped)
    ("T3", "green_fuse"): (0.08, 0.20, "right", "center"),
    ("T4", "spark_plug"): (-0.06, 0.23, "right", "center"),
    ("T4", "battery"): (-0.05, -0.05, "left", "center"),
    ("T4", "multimeter"): (0.21, -0.40, "center", "bottom"),
    ("T5", "battery_1"): (0.02, -0.46, "center", "top"),
    ("T6", "spark_plug"): (0.12, 0.23, "right", "center"),
    ("T6", "multimeter"): (0.17, -0.12, "center", "bottom"),
}


def layouts_figure(out: Path) -> None:
    from matplotlib.patches import Polygon

    pyplot = plt()
    fig, axes = pyplot.subplots(2, 3, figsize=(6.3, 3.5), sharex=True, sharey=True)
    for ax, task in zip(axes.flat, TASKS, strict=True):
        t = task_file(task)
        for o in t.objects:
            if not o.free:
                xy = footprint(o.pos[0], o.pos[1], o.size[0], o.size[1], 0.0)
                ax.add_patch(
                    Polygon(
                        np.c_[xy[:, 1], xy[:, 0]],
                        closed=True,
                        facecolor="#c9a27a",
                        alpha=0.35,
                        edgecolor="#7a5a3a",
                        lw=0.6,
                    )
                )
        poses = layout_poses(task)
        colours = dict.fromkeys(t.free_objects, SLOTS[0])  # one colour: the figure shows spread, the labels say which
        for pose in poses:
            xy = footprint(pose["x"], pose["y"], pose["size_x"], pose["size_y"], pose["turn"])
            ax.add_patch(
                Polygon(
                    np.c_[xy[:, 1], xy[:, 0]],
                    closed=True,
                    facecolor="none",
                    edgecolor=colours[pose["object"]],
                    lw=0.5,
                    alpha=0.8,
                )
            )
        for o in t.objects:
            if o.free:
                xy = footprint(o.pos[0], o.pos[1], o.size[0], o.size[1], 0.0)
                ax.add_patch(
                    Polygon(
                        np.c_[xy[:, 1], xy[:, 0]],
                        closed=True,
                        facecolor="none",
                        edgecolor=INK,
                        lw=0.6,
                        ls=(0, (2, 1.5)),
                    )
                )
                x, y, ha, va = LAYOUT_LABELS.get(
                    (task, o.name), (o.pos[0] - max(o.size[:2]) / 2 - 0.04, o.pos[1], "center", "top")
                )
                ax.text(y, x, o.name.replace("_", " "), ha=ha, va=va, fontsize=5.5, color=INK)
        for by in (0.305, -0.305):
            ax.plot([-by], [0.0], marker="s", color="#222", ms=4)
        ax.set_title(SHORT[task], fontsize=7)
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.4)
    ax = axes.flat[0]
    ax.set_xlim(0.40, -0.56)
    ax.set_ylim(-0.12, 0.52)
    for ax in axes[:, 0]:
        ax.set_ylabel("x (m)")
    for ax in axes[1, :]:
        ax.set_xlabel("y (m)")
    fig.tight_layout()
    save(fig, out, "layouts")
    pyplot.close(fig)


def scenes_figure(out: Path) -> None:
    from PIL import Image

    pyplot = plt()
    fig, axes = pyplot.subplots(2, 3, figsize=(6.3, 2.9))
    for ax, task in zip(axes.flat, TASKS, strict=True):
        image = Image.open(CAPTURES / task / "1280x720" / "seed1-e0" / "top_cam.png").convert("RGB")
        w, h = image.size
        ax.imshow(image.crop((int(0.06 * w), int(0.12 * h), int(0.94 * w), h)))  # the background above the table out
        ax.set_title(SHORT[task], fontsize=6.5)
        ax.axis("off")
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=1.0)
    save(fig, out, "task_scenes", pdf=False)
    pyplot.close(fig)


SAM_PANELS = (  # task, capture, phrases (best answer each), truths to outline, title
    (
        "T3",
        "seed1-e0",
        ("orange fuse", "white fuse"),
        ("orange_fuse", "white_fuse", "green_fuse", "yellow_fuse"),
        '(a) T3: right for "orange fuse", wrong for "white fuse"',
    ),
    (
        "T5",
        "seed1-e0",
        ("battery",),
        ("battery_1", "battery_2", "orange_fuse", "white_fuse"),
        '(b) T5: "battery" lands on the orange fuse',
    ),
    (
        "T6",
        "seed1-e4",
        ("spark plug", "orange fuse"),
        ("spark_plug", "orange_fuse", "battery", "relay"),
        '(c) T6: "spark plug" and "orange fuse" land on the same part',
    ),
    ("T1", "seed1-e2", ("battery",), ("battery", "red_block", "blue_block"), '(d) T1: no answer for "battery"'),
)


def sam_figure(out: Path) -> None:
    from matplotlib.patches import Rectangle
    from PIL import Image

    pyplot = plt()
    fig, axes = pyplot.subplots(2, 2, figsize=(6.3, 4.3))
    for ax, (task, capture, phrases, truths, title) in zip(axes.flat, SAM_PANELS, strict=True):
        folder = CAPTURES / task / "1280x720" / capture
        image = np.asarray(Image.open(folder / "top_cam.png").convert("RGB"))
        d = json.loads((folder / "sam3-top_cam.json").read_text())
        boxes = [d["truths"][n] for n in truths if n in d["truths"]]
        drawn = []
        for i, phrase in enumerate(phrases):
            dets = d["phrases"].get(phrase, [])
            if not dets:
                continue
            best = max(dets, key=lambda x: x["score"])
            (x0, y0, x1, y1), mask = decode(best)
            drawn.append((phrase, best["score"], (x0, y0, x1, y1), mask, SLOTS[i]))
            boxes.append([x0, y0, x1, y1])
        bx = np.array(boxes, dtype=float)
        cx0, cy0, cx1, cy1 = bx[:, 0].min() - 70, bx[:, 1].min() - 70, bx[:, 2].max() + 70, bx[:, 3].max() + 70
        cw, ch = cx1 - cx0, cy1 - cy0  # widen the shorter side to a 3:2 crop
        if cw / ch < 1.5:
            cx0, cx1 = (cx0 + cx1) / 2 - 0.75 * ch, (cx0 + cx1) / 2 + 0.75 * ch
        else:
            cy0, cy1 = (cy0 + cy1) / 2 - cw / 3, (cy0 + cy1) / 2 + cw / 3
        ax.imshow(image)
        for name in truths:
            if name in d["truths"]:
                x0, y0, x1, y1 = d["truths"][name]
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.6))
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.7, ls=(0, (3, 2))))
                ax.text(
                    x0,
                    y1 + 4,
                    name.replace("_", " "),
                    va="top",
                    fontsize=5.5,
                    color=INK,
                    bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8},
                )
        placed = []  # boxes labelled so far: a phrase landing on the same part stacks its label and is outlined only
        for phrase, score, (x0, y0, x1, y1), mask, colour in drawn:
            full = np.zeros(image.shape[:2], bool)
            full[y0:y1, x0:x1] = mask
            stacked = sum(iou((x0, y0, x1, y1), b) > 0.3 for b in placed)
            if not stacked:
                rgba = np.zeros((*image.shape[:2], 4))
                rgba[full] = [*(int(colour[k : k + 2], 16) / 255 for k in (1, 3, 5)), 0.5]
                ax.imshow(rgba)
            ax.contour(full, levels=[0.5], colors=[colour], linewidths=1.0 + 0.8 * stacked)
            ax.annotate(
                f'"{phrase}" {score:.2f}',
                (x0, y0),
                xytext=(0, 3 + 11 * stacked),
                textcoords="offset points",
                va="bottom",
                fontsize=6,
                color="white",
                fontweight="bold",
                bbox={"boxstyle": "square,pad=0.15", "fc": colour, "ec": "none"},
            )
            placed.append((x0, y0, x1, y1))
        ax.set_xlim(max(0, cx0), min(image.shape[1], cx1))
        ax.set_ylim(min(image.shape[0], cy1), max(0, cy0))
        ax.set_title(title, fontsize=6.5, loc="left")
        ax.axis("off")
    fig.tight_layout()
    save(fig, out, "sam_segmentation", pdf=False)
    pyplot.close(fig)


def summary() -> dict[tuple[str, str], dict[str, str]]:
    trials = trial_rows()
    out = {}
    for task in (*TASKS, "All"):
        for cond in CONDITIONS:
            ts = [t for t in trials if t["condition"] == cond and (task == "All" or t["task"] == task)]
            k = sum(t["success"] for t in ts)
            out[(task, cond)] = {
                "k": k,
                "n": len(ts),
                "ci": wilson(k, len(ts)),
                "secs": [t["seconds"] for t in ts if t["success"]],
            }
    return out


def results_figure(out: Path, s: dict) -> None:
    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(6.3, 2.4))
    groups = (*TASKS, "All")
    width = 0.32
    for i, cond in enumerate(FIGURE_ORDER):
        xs = np.arange(len(groups)) + (i - (len(FIGURE_ORDER) - 1) / 2) * (width + 0.02)
        rates = [s[(g, cond)]["k"] / s[(g, cond)]["n"] for g in groups]
        lo = [max(0.0, r - s[(g, cond)]["ci"][0]) for g, r in zip(groups, rates, strict=True)]
        hi = [max(0.0, s[(g, cond)]["ci"][1] - r) for g, r in zip(groups, rates, strict=True)]
        ax.bar(xs, [100 * r for r in rates], width, color=COLORS[cond], label=FIGURE_LABEL[cond], zorder=2)
        ax.errorbar(
            xs,
            [100 * r for r in rates],
            yerr=[[100 * v for v in lo], [100 * v for v in hi]],
            fmt="none",
            ecolor=INK,
            elinewidth=0.7,
            capsize=1.8,
            capthick=0.7,
            zorder=3,
        )
    ax.set_xticks(
        np.arange(len(groups)),
        [f"{g}\n{CHART_AXIS[g]}" if g in CHART_AXIS else "All 60\nlayouts" for g in groups],
        fontsize=6.3,
    )
    ax.axvline(len(TASKS) - 0.5, color=GRID, lw=0.8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Layouts solved (%)")
    ax.yaxis.grid(color=GRID, lw=0.5, zorder=0)
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, out, "success_by_task")
    pyplot.close(fig)


def times_figure(out: Path, s: dict) -> None:
    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(6.3, 2.6))
    for row, task in enumerate(TASKS):
        for i, cond in enumerate(FIGURE_ORDER):
            secs = s[(task, cond)]["secs"]
            y = row + (i - (len(FIGURE_ORDER) - 1) / 2) * 0.25
            ax.scatter(
                secs,
                [y] * len(secs),
                s=16,
                color=COLORS[cond],
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
                label=FIGURE_LABEL[cond] if row == 0 else None,
            )
            if not secs:
                ax.text(8.6, y, f"{CONDITIONS[cond]}: none solved", fontsize=5.5, va="center", color=MUTED)
    ax.set_yticks(range(len(TASKS)), TASKS)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    ax.set_xlim(8, 260)
    ax.set_xlabel("Simulated seconds to success (log scale), solved layouts only")
    ax.xaxis.grid(color=GRID, lw=0.5, zorder=0)
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, out, "time_to_success")
    pyplot.close(fig)


# -- contact sheets ----------------------------------------------------------------------------------------------------

SHEETS = (  # task, condition, layout, seconds of the six frames (None: evenly spaced over the trial)
    ("T6", "cap_vision", 1, (0.0, 16.4, 40.9, 49.1, 65.5, 359.9)),  # the orange fuse picked as "spark plug"
    ("T5", "cap_vision", 0, (0.0, 27.2, 85.0, 117.8, 200.0, 479.9)),  # a battery binned as a fuse, a fuse boxed
    ("T4", "cap_vision", 4, (0.0, 5.5, 10.9, 21.8, 32.8, 179.9)),  # the battery binned, the relay never found
    ("T5", "dream", 0, (0.0, 43.6, 87.2, 174.6, 305.4, 479.9)),  # 3 of 4 parts placed, then out of time
    ("T3", "dream", 0, (0.0, 32.8, 49.1, 65.5, 98.2, 179.9)),  # the orange fuse pushed, never lifted
    ("T2", "dream", 4, None),  # its fastest success
    ("T1", "dream", 1, None),
    ("T5", "cap", 0, None),  # the oracle's reference: four parts in 51 s
)
FPS = 20


def video(task: str, cond: str, layout: int) -> Path:
    return ROOT / "tasks" / task / "logs" / cond / "videos" / f"{task}-{cond}-e{layout}-top.mp4"


def frame_count(mp4: Path) -> int:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return int(out)


def grab(mp4: Path, frame: int):
    from io import BytesIO

    from PIL import Image

    png = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(mp4),
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return Image.open(BytesIO(png)).convert("RGB")


def sheet(mp4: Path, seconds: list[float] | None, tile_w: int = 480, cols: int = 3, rows: int = 2):
    """Frames of a trial's top-camera video tiled cols x rows, each labelled with its simulated time. Frame 0 is the
    reset; frame k is after step k-1, at 20 Hz."""
    from PIL import Image, ImageDraw, ImageFont

    n = frame_count(mp4)
    count = cols * rows
    frames = [round(s * FPS) for s in seconds] if seconds else [int(i * (n - 1) / (count - 1)) for i in range(count)]
    frames = [min(max(f, 0), n - 1) for f in frames]
    tiles = [grab(mp4, f) for f in frames]
    tile_h = round(tiles[0].height * tile_w / tiles[0].width)
    out = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, (frame, tile) in enumerate(zip(frames, tiles, strict=True)):
        tile = tile.resize((tile_w, tile_h), Image.LANCZOS)
        draw = ImageDraw.Draw(tile)
        label = f"t = {frame / FPS:.1f} s"
        x0, y0, x1, y1 = draw.textbbox((8, 6), label, font=font)
        draw.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill="white")
        draw.text((8, 6), label, fill=INK, font=font)
        out.paste(tile, ((i % cols) * tile_w, (i // cols) * tile_h))
    return out, frames, n


def sheets(out: Path) -> None:
    folder = out / "figures" / "sheets"
    folder.mkdir(parents=True, exist_ok=True)
    for task, cond, layout, seconds in SHEETS:
        image, frames, n = sheet(video(task, cond, layout), list(seconds) if seconds else None)
        path = folder / f"sheet_{task}_{cond}_e{layout}.png"
        image.save(path)
        print(f"  {path.relative_to(out)}: frames {frames} of {n}")


# -- the methodology diagram (SVG, then PNG and PDF with rsvg-convert) -------------------------------------------------

DIAGRAM = {
    "ink": "#1f2933",
    "sub": "#52606d",
    "line": "#9aa5b1",
    "blue": "#2f6fb3",
    "blueL": "#e8f1fb",
    "blueM": "#c7dcf3",
    "green": "#2f8a4c",
    "greenL": "#e9f6ee",
    "greenM": "#c3e6cf",
    "gray": "#f3f4f6",
    "grayM": "#d9dde3",
    "purple": "#6b4fa8",
    "purpleL": "#f1ecfa",
}
SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "Menlo, DejaVu Sans Mono, monospace"
DIAGRAM_TASKS = (
    ("T1", ["9 V battery into the bin,", "four blocks around it"], "baseline"),
    ("T2", ["Multimeter into the bin"], "unseen object"),
    ("T3", ["Orange fuse into the bin,", "three other fuses"], "color"),
    ("T4", ["Part closest to the", "bin into the bin"], "spatial relation"),
    ("T5", ["Fuses into the bin,", "batteries into the box"], "category"),
    ("T6", ["Multimeter, spark plug and", "orange fuse into the bin"], "long horizon"),
)


class Svg:
    """A few drawing helpers that append SVG elements."""

    def __init__(self, width: int, height: int):
        import html

        self.esc = lambda t: html.escape(t, quote=False)
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        ]
        self.parts.append("<defs>")
        for mid, col in (("arr", "line"), ("arrB", "blue"), ("arrG", "green"), ("arrP", "purple")):
            self.parts.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{DIAGRAM[col]}"/></marker>'
            )
        self.parts.append("</defs>")
        self.parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')

    def rect(self, x, y, w, h, fill, stroke="none", r=10, sw=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>'
        )

    def text(self, x, y, lines, size=17, color=DIAGRAM["ink"], weight="normal", anchor="start", lh=1.3, family=SANS):
        for i, line in enumerate([lines] if isinstance(lines, str) else lines):
            self.parts.append(
                f'<text x="{x}" y="{y + i * size * lh}" font-family="{family}" font-size="{size}" fill="{color}" '
                f'font-weight="{weight}" text-anchor="{anchor}" xml:space="preserve">{self.esc(line)}</text>'
            )

    def bullets(self, x, y, items, size=15, color=DIAGRAM["ink"]):
        for item in items:
            lines = [item] if isinstance(item, str) else item
            self.parts.append(f'<circle cx="{x + 4}" cy="{y - size * 0.33}" r="2.6" fill="{color}"/>')
            self.text(x + 14, y, lines, size, color, lh=1.25)
            y += size * 1.35 + (len(lines) - 1) * size * 1.25
        return y

    def image(self, x, y, w, h, im):
        from io import BytesIO

        buf = BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=90)
        data = base64.b64encode(buf.getvalue()).decode()
        self.parts.append(
            f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" '
            f'href="data:image/jpeg;base64,{data}"/>'
        )
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{DIAGRAM["grayM"]}" stroke-width="1"/>'
        )

    def arrow(self, points, color="line", sw=2.5, dash=None, marker="arr"):
        d = " ".join(("M" if i == 0 else "L") + f"{x},{y}" for i, (x, y) in enumerate(points))
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{DIAGRAM[color]}" stroke-width="{sw}"{ds} marker-end="url(#{marker})"/>'
        )

    def svg(self) -> str:
        return "\n".join([*self.parts, "</svg>"])


def methodology(out: Path) -> None:
    """The methodology diagram: shared inputs, the two policies (CaP with two perceptions), the simulator, the
    evaluation, and the six tasks, drawn from the captures (development layouts) and one Dream-1 video."""
    from PIL import Image

    c = DIAGRAM
    capture = CAPTURES / "T5" / "1280x720" / "seed1-e0"
    top, left, right = (Image.open(capture / f"{cam}.png") for cam in ("top_cam", "left_cam", "right_cam"))
    scene = Image.open(CAPTURES / "T6" / "1280x720" / "seed1-e0" / "top_cam.png")
    dream = [grab(video("T2", "dream", 4), f) for f in (0, 108, 270)]  # start, grasp, success at 13.5 s
    g = Svg(1900, 1180)

    # column 1: shared inputs
    x1, w1 = 20, 330
    g.rect(x1, 20, w1, 840, c["gray"], c["grayM"])
    g.text(x1 + 18, 52, "Inputs (shared)", 21, weight="bold")
    g.text(x1 + 18, 92, "Natural-language instruction", 16, c["sub"], "bold")
    g.rect(x1 + 18, 104, w1 - 36, 74, "white", c["grayM"], 8)
    g.text(x1 + 32, 133, ['"Put the fuses in the bin and', 'the batteries in the small box."'], 16)
    g.text(x1 + 18, 214, "Three cameras (T5 shown)", 16, c["sub"], "bold")
    g.image(x1 + 18, 226, 294, 165, top)
    g.text(x1 + 165, 410, "Top camera (D435)", 14, c["sub"], anchor="middle")
    g.image(x1 + 18, 422, 144, 81, left)
    g.image(x1 + 168, 422, 144, 81, right)
    g.text(x1 + 90, 522, "Left wrist (D405)", 14, c["sub"], anchor="middle")
    g.text(x1 + 240, 522, "Right wrist (D405)", 14, c["sub"], anchor="middle")
    g.text(x1 + 18, 566, "Robot state (14 values)", 16, c["sub"], "bold")
    g.bullets(x1 + 22, 596, ["6 joint angles per arm", "1 gripper opening per arm"])
    g.text(x1 + 18, 676, "Task definition", 16, c["sub"], "bold")
    g.bullets(
        x1 + 22,
        706,
        [
            "Scene and instruction",
            ["Score from 0 to 1, with", "partial credit"],
            ["Success: the goal holds", "for 1 s"],
            ["Limit: 180 to 480 s", "(3,600 to 9,600 steps)"],
        ],
    )

    # column 2, lane A: Dream-1
    x2, w2 = 380, 900
    g.rect(x2, 20, w2, 330, c["blueL"], c["blueM"])
    g.text(x2 + 20, 52, "A. Dream-1: a World Action Model (VLA), zero-shot through its API", 21, c["blue"], "bold")
    g.rect(x2 + 20, 76, 230, 150, "white", c["blueM"], 8)
    g.text(x2 + 36, 102, "Each request sends", 15, c["sub"], "bold")
    g.bullets(x2 + 38, 128, ["3 images at 320x176", "Joint and gripper states", "The instruction"])
    g.rect(x2 + 300, 96, 200, 110, c["blue"], "none", 12)
    g.text(x2 + 400, 140, "Dream-1", 22, "white", "bold", "middle")
    g.text(x2 + 400, 166, ["dream-1-beta", "no fine-tuning"], 14, "white", anchor="middle")
    g.rect(x2 + 550, 76, 330, 150, "white", c["blueM"], 8)
    g.text(x2 + 566, 102, "Returns an action chunk", 15, c["sub"], "bold")
    g.bullets(
        x2 + 568,
        128,
        ["48 rows of 14 joint targets", ["plays the first 16 rows", "(0.8 s at 20 Hz)"], "then asks again"],
    )
    g.arrow([(x2 + 250, 151), (x2 + 296, 151)], "blue", marker="arrB")
    g.arrow([(x2 + 500, 151), (x2 + 546, 151)], "blue", marker="arrB")
    g.arrow([(x2 + 715, 226), (x2 + 715, 250), (x2 + 125, 250), (x2 + 125, 230)], "blue", 2, "6 4", "arrB")
    g.text(
        x2 + 420,
        270,
        "closed loop: 223 requests in a 180 s trial, median latency 0.40 s",
        14,
        c["blue"],
        anchor="middle",
    )
    g.text(x2 + 20, 312, "T2 run:", 14, c["sub"], "bold")
    for k, (im, label) in enumerate(zip(dream, ("start", "grasps the multimeter", "success at 13.5 s"), strict=True)):
        xx = x2 + 90 + k * 270
        g.image(xx, 282, 96, 53, im)
        g.text(xx + 104, 313, label, 13, c["sub"])

    # column 2, lane B: Code as Policies
    yb = 380
    g.rect(x2, yb, w2, 480, c["greenL"], c["greenM"])
    g.text(x2 + 20, yb + 32, "B. Code as Policies: an LLM writes one Python program per task", 21, c["green"], "bold")
    g.rect(x2 + 20, yb + 56, 230, 130, "white", c["greenM"], 8)
    g.text(x2 + 36, yb + 82, "Prompt", 15, c["sub"], "bold")
    g.bullets(
        x2 + 38, yb + 108, ["The instruction", "The API's docstrings", "Example programs", "No list of the objects"]
    )
    g.rect(x2 + 300, yb + 66, 200, 110, c["green"], "none", 12)
    g.text(x2 + 400, yb + 112, "Claude", 22, "white", "bold", "middle")
    g.text(x2 + 400, yb + 138, ["Opus 5.5, offline,", "frozen before the runs"], 14, "white", anchor="middle")
    g.rect(x2 + 550, yb + 56, 330, 130, "#fbfdfb", c["greenM"], 8)
    g.text(x2 + 566, yb + 82, "Generated program (T5, excerpt)", 15, c["sub"], "bold")
    code = [
        'jobs = [("fuse", bin_name),',
        '        ("battery", small_box)]',
        "for kind, container in jobs:",
        "    for item in objects(kind):",
        "        put_inside(item, container)",
    ]
    g.text(x2 + 566, yb + 106, code, 13, family=MONO, lh=1.35)
    g.arrow([(x2 + 250, yb + 121), (x2 + 296, yb + 121)], "green", marker="arrG")
    g.arrow([(x2 + 500, yb + 121), (x2 + 546, yb + 121)], "green", marker="arrG")
    g.text(
        x2 + 20,
        yb + 222,
        "The API, frozen: arm, grip and heights are chosen inside, by inverse kinematics",
        15,
        c["sub"],
        "bold",
    )
    api = ["locate(name)", "objects(kind)", "pick(name)", "place(target)", "move(name, dx, dy)", "is_inside(name, box)"]
    for k, call in enumerate(api):
        xx, yy = x2 + 20 + (k % 3) * 290, yb + 238 + (k // 3) * 48
        g.rect(xx, yy, 280, 38, "white", c["greenM"], 6)
        g.text(xx + 140, yy + 25, call, 13, anchor="middle", family=MONO)
    g.arrow([(x2 + 715, yb + 186), (x2 + 715, yb + 234)], "green", marker="arrG")
    g.text(x2 + 20, yb + 364, "Perception behind locate() and objects()", 15, c["sub"], "bold")
    g.rect(x2 + 20, yb + 376, 420, 84, "white", c["grayM"], 8, 2, "6 4")
    g.text(x2 + 36, yb + 402, "CaP oracle (setup check)", 16, c["sub"], "bold")
    g.text(
        x2 + 36,
        yb + 426,
        ["exact poses from the simulator: checks the", "tasks and the functions, not compared"],
        14,
        c["sub"],
    )
    g.rect(x2 + 460, yb + 376, 420, 84, "white", c["green"], 8, 2)
    g.text(x2 + 476, yb + 402, "CaP vision", 16, c["green"], "bold")
    g.text(
        x2 + 476, yb + 426, ["SAM 3.1 masks of the cameras at 1280x720,", "a wrist-camera look before each grasp"], 14
    )

    g.arrow([(x1 + w1, 300), (x2 - 4, 151)], "blue", marker="arrB")
    g.arrow([(x1 + w1, 300), (x2 - 4, yb + 121)], "green", marker="arrG")

    # column 3: the simulator
    x3, w3 = 1310, 300
    g.rect(x3, 20, w3, 840, c["gray"], c["grayM"])
    g.text(x3 + 18, 52, "Shared simulator", 21, weight="bold")
    g.image(x3 + 18, 70, 264, 149, scene)
    g.text(x3 + 150, 238, "Top camera: the YAM station (T6)", 13, c["sub"], anchor="middle")
    y = 290
    for title, items in (
        (
            "Stack",
            [
                "Isaac Lab-Arena",
                "on Isaac Lab and Isaac Sim",
                "NVIDIA Brev, L40 and L40S",
                ["PhysX at 240 Hz,", "control at 20 Hz"],
            ],
        ),
        ("Robot", [["Two 6-DoF YAM arms", "with parallel grippers"], "Bases 0.61 m apart"]),
        (
            "Scene",
            [
                ["NVIDIA SimReady parts:", "battery, multimeter, fuses,", "relay, spark plug"],
                ["A fixed picking bin", "(and a small box in T5)"],
            ],
        ),
        (
            "Layouts",
            [
                ["Each shifts the loose parts", "up to 3 cm and turns them"],
                ["Seed 0: 10 evaluated layouts,", "the same for every condition"],
                ["Seed 1: development only"],
            ],
        ),
    ):
        g.text(x3 + 18, y, title, 16, c["sub"], "bold")
        y = g.bullets(x3 + 22, y + 28, items) + 26
    g.arrow([(x2 + w2, 186), (x3 - 4, 300)], "blue", marker="arrB")
    g.arrow([(x2 + w2, yb + 121), (x3 - 4, 420)], "green", marker="arrG")

    # column 4: evaluation
    x4, w4 = 1640, 240
    g.rect(x4, 20, w4, 840, c["purpleL"], "#d8cdef")
    g.text(x4 + 18, 52, "Evaluation", 21, c["purple"], "bold")
    g.text(x4 + 18, 74, "inspect-robots, one scorer", 14, c["sub"])
    y = 116
    for title, items in (
        (
            "Protocol",
            [
                "6 tasks, 2 conditions",
                ["10 paired layouts a task", "(120 trials)"],
                ["One run per layout", "and condition"],
                ["Setup check with exact", "state (60 trials)"],
            ],
        ),
        (
            "Comparison",
            [
                ["Success rate", "(Wilson 95% CI)"],
                ["Mean score", "(bootstrap 95% CI)"],
                ["Exact McNemar test", "on paired layouts"],
                "Time to success",
            ],
        ),
        (
            "Failure analysis",
            [
                ["CaP: each answer of", "perception checked", "against the exact state"],
                ["Dream-1: partial credit", "at the step limit"],
                ["Contact sheets of", "the videos"],
            ],
        ),
    ):
        g.text(x4 + 18, y, title, 16, c["purple"], "bold")
        y = g.bullets(x4 + 22, y + 28, items) + 30
    g.arrow([(x3 + w3, 300), (x4 - 4, 300)], "purple", marker="arrP")

    # bottom: the tasks
    yt = 890
    g.rect(20, yt, 1860, 270, c["gray"], c["grayM"])
    g.text(38, yt + 34, "Tasks: six variants of one electronics bench, each changing one thing", 19, weight="bold")
    for k, (task, label, axis) in enumerate(DIAGRAM_TASKS):
        im = Image.open(CAPTURES / task / "1280x720" / "seed1-e0" / "top_cam.png")
        w, h = im.size
        xx = 38 + k * 307
        g.image(xx, yt + 52, 290, 136, im.crop((int(0.10 * w), int(0.16 * h), int(0.90 * w), h)))
        g.text(xx, yt + 210, f"{task}: {axis}", 14, c["green"], "bold")
        g.text(xx, yt + 229, label, 13.5, lh=1.25)
    g.arrow([(x3 + 150, yt), (x3 + 150, 864)], "line")

    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    svg = folder / "methodology.svg"
    svg.write_text(g.svg())
    for fmt, extra in (("png", ["-z", "2"]), ("pdf", [])):
        subprocess.run(["rsvg-convert", "-f", fmt, *extra, "-o", str(svg.with_suffix(f".{fmt}")), str(svg)], check=True)
    print("  figures/methodology.svg, .png, .pdf")


# -- command line ------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="folder for tables/ and figures/")
    parser.add_argument("--only", default=",".join(GROUPS), help=f"comma-separated groups of {', '.join(GROUPS)}")
    parser.add_argument(
        "--dry-run", action="store_true", help="say what would be written and from where, write nothing"
    )
    args = parser.parse_args(argv)
    groups = [g.strip() for g in args.only.split(",") if g.strip()]
    unknown = sorted(set(groups) - set(GROUPS))
    if unknown:
        parser.error(f"unknown groups {unknown}; choose from {', '.join(GROUPS)}")
    out = args.out.expanduser().resolve()
    if args.dry_run:
        print(f"would write into {out}:")
        for g in groups:
            print(f"  {g}")
        if "sheets" in groups:
            for task, cond, layout, _ in SHEETS:
                mp4 = video(task, cond, layout)
                print(f"    sheet from {mp4.relative_to(ROOT)}{'' if mp4.exists() else ' (missing: scripts/pull.sh)'}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    if "tables" in groups:
        tables(out)
    if "programs" in groups:
        programs(out)
    if "station" in groups:
        station_figure(out)
    if "layouts" in groups:
        layouts_figure(out)
    if "scenes" in groups:
        scenes_figure(out)
    if "sam" in groups:
        sam_figure(out)
    if {"results", "times"} & set(groups):
        s = summary()
        if "results" in groups:
            results_figure(out, s)
        if "times" in groups:
            times_figure(out, s)
    if "sheets" in groups:
        sheets(out)
    if "methodology" in groups:
        methodology(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
