"""The paper's web page: its videos, images, trial data and the generated parts of index.html, from the evaluated runs.

    uv run --with matplotlib python paper/build_page.py [--only text,images,videos,teaser,paper]

Write the page's prose in index.html, at the repository's root. This script replaces only what is between its ``<!--
build:NAME -->`` and ``<!-- /build:NAME -->`` comments: the system prompt, the programs, the grid of trials and the two
charts. It reuses the readers of scripts/report_assets.py and paper/figures/make_figures.py, so the page counts the
same trials as the paper. It needs the runs' logs and videos (tasks/<task>/logs/), the captures (captures/) and ffmpeg.

The page is public and names the authors. ``paper`` builds its PDF from a copy of paper/main.tex with the names and the
thanks added. main.tex stays anonymous.
"""

from __future__ import annotations

import argparse
import html
import itertools
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # the page's own folder: GitHub Pages serves index.html and static/ from it
STATIC = ROOT / "static"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "scripts"), str(HERE / "figures")]

import make_figures as F  # noqa: E402
import report_assets as R  # noqa: E402

METHODS = {"dream": "Dream-1", "cap_vision": "CaP"}
KEY = {"dream": "d", "cap_vision": "c"}  # short names, in the page's classes, data and file names
CAUSE = {"name_swap": "Wrong name", "not_found": "Missing part", "empty_grasp": "Empty grasp"}
LIMIT = {"T1": 180, "T2": 180, "T3": 180, "T4": 180, "T5": 480, "T6": 360}
API = ("locate", "objects", "pick", "place", "move", "is_inside")
NEAR = 0.05  # m: a position farther than this from every part is no part, as in the paper's table of names
FPS, SPEED = 20, 8  # the teaser: frames a second, and how much faster than the trial


# -- the trials --------------------------------------------------------------------------------------------------------


def answer(call: dict, name: str) -> tuple[str, bool]:
    """What really was where the perception put ``name``, by the audit, and whether that is another part."""
    seen = [s for s in call.get("seen", []) if s.get("locate") == name and not s.get("container")]
    if not seen:
        return "", False
    last = seen[-1]
    if last.get("found") is False:
        return "nothing found", True
    if float(last["away"]) > NEAR:
        return "no part there", True
    return last["is"], R.named_wrong(name, last["is"])


def video(task: str, condition: str, layout: int) -> Path:
    """The top camera's video of the trial that counts: the rerun's, where the first run stopped on a client error."""
    folder = R.run_dir(task, R.evaluated(task)[(condition, layout)])
    return folder / "videos" / f"{task}-{folder.name}-e{layout}-top.mp4"


def outcome(call: dict, solved: bool) -> str:
    if "error" in call:
        return "error"
    if "result" not in call:  # the last call, when the trial ended before the program did
        return "goal met, trial ended" if solved else "cut off by the time limit"
    result = call["result"]
    if isinstance(result, dict) and "reason" in result:
        return result["reason"]
    if isinstance(result, dict):
        x, y = result["pos"][:2]
        return f"({x:.2f}, {y:.2f})"
    if isinstance(result, list):
        numbers = [int(n.rsplit(" ", 1)[1]) for n in result]
        run = len(result) > 2 and numbers == list(range(numbers[0], numbers[-1] + 1))
        return f"{result[0]} to {result[-1]}" if run else ", ".join(result) or "no name"
    return str(result)


def shown(value) -> str:
    """A number, or a position, to the centimetre."""
    return f"({', '.join(f'{v:.2f}' for v in value)})" if isinstance(value, list | tuple) else f"{value:.2f}"


def calls(transcript: dict, solved: bool) -> list[list]:
    """A CaP trial's calls: [function, arguments, result, what was really there, whether that was wrong]."""
    out = []
    for c in transcript["calls"]:
        there, wrong = answer(c, c["args"][0]) if c["call"] in ("is_inside", "pick", "locate") else ("", False)
        out.append(
            [
                c["call"],
                ", ".join(json.dumps(a) if isinstance(a, str) else shown(a) for a in c["args"]),
                outcome(c, solved),
                there,
                int(wrong),
            ]
        )
    return out


def trials() -> dict[str, dict]:
    """ "T1-0" -> {"d": Dream-1's trial, "c": CaP's}, over the 60 layouts."""
    out: dict[str, dict] = {}
    for r in R.trial_rows():
        if r["condition"] not in METHODS:
            continue
        trial = {"ok": int(r["success"]), "s": round(r["seconds"], 1), "score": round(r["task_score"], 2)}
        if r["condition"] == "dream":
            trial["requests"] = r["dream_requests"]
        else:
            row = R.evaluated(r["task"])[("cap_vision", r["layout"])]
            sample, i = R.trial_index(r["task"], row)
            transcript = sample["policy_transcripts"][i]
            trial["calls"] = calls(transcript, r["success"])
            trial["end"] = "error" if transcript["error"] else transcript["status"]
            if not r["success"]:
                trial["cause"] = CAUSE[r["failure_class"]]
        out.setdefault(f"{r['task']}-{r['layout']}", {})[KEY[r["condition"]]] = trial
    return out


# -- the generated parts of index.html ---------------------------------------------------------------------------------


def code(source: str) -> str:
    """Python as HTML, with comments, strings, keywords and the six functions marked."""
    from pygments.lexers import PythonLexer
    from pygments.token import Token

    styles = ((Token.Comment, "tc"), (Token.String, "ts"), (Token.Keyword, "tk"), (Token.Operator.Word, "tk"))
    out = []
    for token, text in PythonLexer(stripnl=False, ensurenl=False).get_tokens(source):
        cls = next((c for t, c in styles if token in t), "")
        if token in Token.Name and text in API:
            cls = "tf"
        text = html.escape(text, quote=False)
        out.append(f'<span class="{cls}">{text}</span>' if cls else text)
    return "".join(out)


def request(task: str) -> dict:
    """The logged request and answer behind the task's evaluated program, which its header names."""
    program = ROOT / "tasks" / task / "cap_vision.py"
    logged = json.loads(R.request_of(program).read_text())
    header, body = program.read_text().split("# Instruction:", 1)
    assert header.count("\n") == 3 and "# Instruction:" + body.rstrip() in logged["response"]["text"], task
    logged["program"] = "# Instruction:" + body.rstrip()
    return logged


def instruction(logged: dict) -> str:
    return logged["request"]["messages"][0][1].removeprefix("# Instruction: ")


def prompt_html(requests: dict[str, dict]) -> str:
    texts = {r["request"]["system"] for r in requests.values()}
    assert len(texts) == 1, "the six system prompts differ"
    (text,) = texts
    cuts = [0, *(text.index(m) for m in ("- The robot sees the table", "In scope:", "Examples:\n")), len(text)]
    parts = [text[a:b] for a, b in itertools.pairwise(cuts)]
    assert "".join(parts) == text
    titles = (
        ("Rules", "What a program may do, and which way the axes point."),
        ("Cameras", "What changes when positions are measured instead of known."),
        ("Functions", "The signature and description of each function, taken from the code."),
        ("Examples", "Three programs for a desk scene that shares no object with the tasks."),
    )
    out = [f"<!-- {len(text.split())} words -->"]
    for (title, note), part in zip(titles, parts, strict=True):
        body = (
            code(part.strip("\n")) if title in ("Functions", "Examples") else html.escape(part.strip("\n"), quote=False)
        )
        out.append(
            f'<section class="prompt-part"><h3>{title}</h3><p>{note}</p>\n'
            f'<pre tabindex="0"><code>{body}</code></pre></section>'
        )
    return "\n".join(out)


def programs_html(requests: dict[str, dict], results: dict[str, dict]) -> str:
    tabs, panels = [], []
    for i, (task, r) in enumerate(requests.items()):
        on = i == 0
        solved = sum(results[f"{task}-{k}"]["c"]["ok"] for k in range(10))
        said = instruction(r)
        lines, usage = r["program"].count("\n") + 1, r["response"]["usage"]
        tabs.append(
            f'<button role="tab" id="tab-{task}" aria-controls="program-{task}" aria-selected="{str(on).lower()}"'
            f"{'' if on else ' tabindex=-1'}>{task}</button>"
        )
        panels.append(
            f'<div role="tabpanel" id="program-{task}" aria-labelledby="tab-{task}" class="program">\n'
            f'<p class="program-head"><strong>{html.escape(said)}</strong> <span>{lines} lines, '
            f"{usage['output_tokens']} output tokens, solved {solved} of 10 layouts</span></p>\n"
            f'<pre tabindex="0"><code>{code(r["program"])}</code></pre></div>'
        )
    return '<div role="tablist" aria-label="Task">' + "".join(tabs) + "</div>\n" + "\n".join(panels)


def grid_html(results: dict[str, dict]) -> str:
    head = "".join(f'<th scope="col">{k}</th>' for k in range(10))
    rows = [
        f'<thead><tr><th scope="col"><span class="sr">Task</span></th>{head}<th scope="col">Solved</th></tr></thead>'
    ]
    rows.append("<tbody>")
    for task in R.TASKS:
        cells = []
        for k in range(10):
            t = results[f"{task}-{k}"]
            said = ", ".join(
                f"{label} {'solved' if t[KEY[m]]['ok'] else 'did not solve'} it" for m, label in METHODS.items()
            )
            marks = "".join(f'<i class="{KEY[m]}{" on" if t[KEY[m]]["ok"] else ""}"></i>' for m in METHODS)
            cells.append(
                f'<td><button data-trial="{task}-{k}" aria-label="{task}, layout {k}: {said}">{marks}</button></td>'
            )
        n = [sum(results[f"{task}-{k}"][KEY[m]]["ok"] for k in range(10)) for m in METHODS]
        total = f'<td class="total"><span class="d">{n[0]}</span><span class="c">{n[1]}</span></td>'
        rows.append(f'<tr><th scope="row">{task}</th>{"".join(cells)}{total}</tr>')
    return "<table>" + "\n".join(rows) + "</tbody></table>"


def success_html(results: dict[str, dict]) -> str:
    rows = []
    for group in (*R.TASKS, "All"):
        keys = [k for k in results if group in ("All", k.split("-")[0])]
        tracks = []
        for m, label in METHODS.items():
            k, n = sum(results[key][KEY[m]]["ok"] for key in keys), len(keys)
            lo, hi = (100 * v for v in R.wilson(k, n))
            tip = f"{label}, {group}: {k} of {n} solved ({100 * k / n:.0f}%), 95% interval {lo:.0f}% to {hi:.0f}%"
            tracks.append(
                f'<div class="track {KEY[m]}" data-tip="{tip}"><span class="lane"><b style="left:{lo:.1f}%;'
                f'width:{hi - lo:.1f}%"></b><i style="left:{100 * k / n:.1f}%"></i></span><span class="value">{k}/{n}'
                "</span></div>"
            )
        cls = ' class="row all"' if group == "All" else ' class="row"'
        rows.append(f'<div{cls}><span class="name">{group}</span><div>{"".join(tracks)}</div></div>')
    return "\n".join(rows)


def times_html(results: dict[str, dict]) -> str:
    def x(seconds: float) -> float:
        return 100 * math.log(seconds / 10) / math.log(20)  # 10 to 200 s, on a log scale

    rows = []
    for task in R.TASKS:
        tracks = []
        for m, label in METHODS.items():
            times = {k: results[f"{task}-{k}"][KEY[m]] for k in range(10)}
            solved = {k: t["s"] for k, t in times.items() if t["ok"]}
            dots = "".join(
                f'<i style="left:{x(s):.1f}%" data-tip="{label}, {task} layout {k}: solved in {s:.1f} s"></i>'
                for k, s in solved.items()
            )
            value = f"{statistics.median(solved.values()):.0f} s" if solved else "none"
            tracks.append(
                f'<div class="track {KEY[m]}"><span class="lane">{dots}</span><span class="value">{value}</span></div>'
            )
        rows.append(f'<div class="row"><span class="name">{task}</span><div>{"".join(tracks)}</div></div>')
    return "\n".join(rows)


def text() -> None:
    results = trials()
    requests = {task: request(task) for task in R.TASKS}
    data = json.dumps(
        {"limit": LIMIT, "say": {t: instruction(r) for t, r in requests.items()}, "trials": results},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    (STATIC / "js" / "trials.js").write_text(f"window.RUNS = {data};\n")
    page = (ROOT / "index.html").read_text()
    for name, part in {
        "prompt": prompt_html(requests),
        "programs": programs_html(requests, results),
        "grid": grid_html(results),
        "success": success_html(results),
        "times": times_html(results),
    }.items():
        start, end = f"<!-- build:{name} -->", f"<!-- /build:{name} -->"
        assert page.count(start) == page.count(end) == 1, name
        before, rest = page.split(start)
        page = before + start + "\n" + part + "\n" + end + rest.split(end)[1]
    (ROOT / "index.html").write_text(page)
    print("  index.html, static/js/trials.js")


# -- images ------------------------------------------------------------------------------------------------------------


def webp(image, name: str, width: int | None = None, quality: int = 82) -> None:
    from PIL import Image

    if width and width != image.width:
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    image.convert("RGB").save(STATIC / "images" / f"{name}.webp", quality=quality, method=6)
    print(f"  static/images/{name}.webp {image.size}")


def capture(task: str, folder: str, camera: str = "top_cam"):
    from PIL import Image

    return Image.open(R.CAPTURES / task / "1280x720" / folder / f"{camera}.png").convert("RGB")


def canvas(image, box: tuple[float, float, float, float], width: int):
    """An axes that shows ``box`` of ``image`` and nothing else, ``width`` pixels wide."""
    pyplot = R.plt()
    pyplot.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "savefig.dpi": 200})
    x0, y0, x1, y1 = box
    fig = pyplot.figure(figsize=(width / 200, width / 200 * (y1 - y0) / (x1 - x0)), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(image), interpolation="lanczos")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    return fig, ax


def finish(fig, name: str) -> None:
    from PIL import Image

    fig.canvas.draw()
    webp(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())), name)
    R.plt().close(fig)


def tag(ax, x: float, y: float, say: str, colour: str, va: str = "bottom", ha: str = "center", size: float = 9) -> None:
    box = {"boxstyle": "round,pad=0.25,rounding_size=0.2", "fc": colour, "ec": "none"}
    ax.text(x, y, say, color="white", fontsize=size, fontweight="bold", ha=ha, va=va, bbox=box, zorder=6)


def outline(ax, detection: dict, shape: tuple[int, int], colour: str, lw: float = 1.8, ls: str = "-") -> tuple:
    (x0, y0, x1, y1), mask = R.decode(detection)
    full = np.zeros(shape, bool)
    full[y0:y1, x0:x1] = mask
    ax.contour(full, levels=[0.5], colors=[colour], linewidths=lw, linestyles=ls)
    return x0, y0, x1, y1


def answers(task: str, folder: str) -> dict:
    return json.loads((R.CAPTURES / task / "1280x720" / folder / "sam3-top_cam.json").read_text())


def perception_images() -> None:
    from matplotlib.patches import Rectangle

    image, found = capture("T2", "seed1-e0"), answers("T2", "seed1-e0")["phrases"]
    fig, ax = canvas(image, (0, 0, 1280, 720), 960)
    for k in range(1, 4):
        ax.axvline(k * 320, color="white", lw=0.8, alpha=0.9)
        ax.axhline(k * 180, color="white", lw=0.8, alpha=0.9)
    x, y = 299, 336  # the tile of the second column and the third row, where sam3_service.crops puts it
    ax.add_patch(Rectangle((x, y), 384, 216, fill=False, ec=R.COLORS["cap_vision"], lw=2.2))
    tag(ax, x + 8, y - 12, "one tile, 384 by 216", "#0b7a52", ha="left", size=14)
    finish(fig, "perception-1-tiles")

    shape = (720, 1280)
    fig, ax = canvas(image, (360, 283, 984, 634), 960)
    box = outline(ax, max(found["cardboard box"], key=lambda d: d["score"]), shape, "#1f5fae")
    tag(
        ax,
        (box[0] + box[2]) / 2,
        box[1] + 95,
        f"“cardboard box” {found['cardboard box'][0]['score']:.2f}",
        "#1f5fae",
        size=14,
    )
    first, *_, other = found["multimeter"]
    box = outline(ax, first, shape, "#0b7a52", 2.4)
    tag(ax, (box[0] + box[2]) / 2 - 20, box[3] + 5, f"“multimeter” {first['score']:.2f}", "#0b7a52", va="top", size=14)
    box = outline(ax, other, shape, "#c2410c", 2.4)
    tag(ax, (box[0] + box[2]) / 2 + 14, box[3] + 5, f"“multimeter” {other['score']:.2f}", "#c2410c", va="top", size=14)
    finish(fig, "perception-2-answers")

    webp(capture("T2", "look-multimeter-e0", "left_cam"), "perception-3-look", 960)


def failure_images() -> None:
    """The panels of the paper's figure of SAM 3.1's answers, one image each."""
    from matplotlib.patches import Rectangle

    for task, folder, phrases, truths, _ in F.PANELS:
        image, d = capture(task, folder), answers(task, folder)
        best = {p: max(d["phrases"][p], key=lambda x: x["score"]) for p in phrases if d["phrases"].get(p)}
        spots = np.array([d["truths"][n] for n in truths], float)
        cx, cy = (spots[:, 0].min() + spots[:, 2].max()) / 2, (spots[:, 1].min() + spots[:, 3].max()) / 2
        w = max(560, spots[:, 2].max() - spots[:, 0].min() + 170)
        h = w * 0.72
        y0 = min(max(0, cy - h / 2), 720 - h)
        fig, ax = canvas(image, (cx - w / 2, y0, cx + w / 2, y0 + h), 900)
        for name in truths:
            x0, t0, x1, t1 = d["truths"][name]
            for colour, lw, ls in (("white", 2.6, "-"), (R.INK, 1.2, (0, (3, 2)))):
                ax.add_patch(Rectangle((x0, t0), x1 - x0, t1 - t0, fill=False, ec=colour, lw=lw, ls=ls))
            ax.text(
                (x0 + x1) / 2,
                t1 + 7,
                name.replace("_", " "),
                ha="center",
                va="top",
                fontsize=9,
                bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.88},
            )
        placed: list[tuple] = []
        for k, (phrase, detection) in enumerate(best.items()):
            box = outline(ax, detection, image.size[::-1], ("#1f5fae", "#c2410c")[k], 2.4 if k == 0 else 1.6)
            up = sum(R.iou(box, b) > 0.3 for b in placed)
            tag(
                ax,
                (box[0] + box[2]) / 2,
                box[1] - 10 - 34 * up,
                f"“{phrase}” {detection['score']:.2f}",
                ("#1f5fae", "#c2410c")[k],
            )
            placed.append(box)
        finish(fig, f"answers-{task}")


def station_figure(out: Path) -> None:
    """The report's station figure, with its two notes in the page's wording."""
    top = "Triangles: tool points at the ready pose. Dots: wrist cameras."
    below = (
        "World frame: x forward, y left, z up. x and y start midway between the arm bases, and z at about the floor."
    )
    save = R.save

    def reworded(fig, *args) -> None:
        next(t for t in fig.axes[0].texts if t.get_text().startswith("triangles:")).set_text(top)
        next(t for t in fig.texts if t.get_text().startswith("World frame:")).set_text(below)
        save(fig, *args)

    R.save = reworded
    try:
        R.station_figure(out)
    finally:
        R.save = save


def images() -> None:
    from PIL import Image

    for task in R.TASKS:
        webp(capture(task, "seed1-e0").crop((255, 172, 1055, 719)), f"task-{task}", 640)
    with tempfile.TemporaryDirectory() as tmp:
        station_figure(Path(tmp))
        R.layouts_figure(Path(tmp))
        for name, figure in (("station", "station_diagram"), ("layouts", "layouts")):
            webp(Image.open(Path(tmp) / "figures" / f"{figure}.png"), name, 1800, 88)
    perception_images()
    failure_images()
    for condition, _, seconds in F.STRIPS:
        mp4 = video("T5", condition, 0)
        last = R.frame_count(mp4) - 1
        for t in seconds:
            frame = F.grab(mp4, min(round(t * R.FPS), last) / R.FPS).crop((116, 46, 277, 156))
            webp(frame, f"t5-0-{KEY[condition]}-{t:.0f}s", 400)


# -- videos ------------------------------------------------------------------------------------------------------------


def x264(crf: int) -> list[str]:
    return [
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]


def videos() -> None:
    """The top camera of the 120 evaluated trials, at the logged size (320 by 176) and 10 frames a second."""
    folder = STATIC / "videos" / "trials"
    folder.mkdir(parents=True, exist_ok=True)

    def encode(job: tuple[str, str, int]) -> None:
        task, condition, layout = job
        source, target = video(task, condition, layout), folder / f"{task}-{layout}-{KEY[condition]}.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-vf",
            "fps=10",
            *x264(30),
            "-g",
            "50",
            "-threads",
            "1",
            str(target),
        ]
        subprocess.run(cmd, check=True)

    jobs = [(t, c, k) for t in R.TASKS for c in METHODS for k in range(10)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(encode, jobs))
    size = sum(f.stat().st_size for f in folder.glob("*.mp4"))
    print(f"  static/videos/trials/: {len(jobs)} videos, {size / 1e6:.0f} MB")


def teaser() -> None:
    """Layout 0 of the six tasks, both methods, SPEED times faster. Each view stops when its trial ends."""
    from PIL import Image, ImageDraw, ImageFont

    results = json.loads((STATIC / "js" / "trials.js").read_text().removeprefix("window.RUNS = ").rstrip(";\n"))[
        "trials"
    ]
    w, h, head, gap, between = 320, 176, 34, 24, 4
    size = (2 * (2 * w + between) + gap, 3 * (h + head))
    font = "/System/Library/Fonts/HelveticaNeue.ttc"
    bold, plain = ImageFont.truetype(font, 17, index=1), ImageFont.truetype(font, 17, index=0)
    base = Image.new("RGB", size, "white")
    pen = ImageDraw.Draw(base)
    views = []
    for i, task in enumerate(R.TASKS):
        x0, y0 = (i % 2) * (2 * w + between + gap), (i // 2) * (h + head)
        pen.text((x0, y0 + 9), task, fill="#1e293b", font=bold)
        say = instruction(request(task))
        pen.text((x0 + 30, y0 + 9), say, fill="#475569", font=plain)
        for j, condition in enumerate(METHODS):
            source = video(task, condition, 0)
            cmd = ["ffmpeg", "-v", "error", "-i", str(source), "-vf", f"fps={FPS / SPEED}", "-f", "rawvideo"]
            pipe = subprocess.Popen([*cmd, "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
            views.append(((x0 + j * (w + between), y0 + head), pipe, results[f"{task}-0"][KEY[condition]], condition))

    def chip(draw, x: int, y: int, say: str, colour: str) -> None:
        width = draw.textlength(say, font=bold)
        draw.rounded_rectangle((x, y, x + width + 14, y + 25), 6, fill=colour)
        draw.text((x + 7, y + 2), say, fill="white", font=bold)

    out = STATIC / "videos" / "teaser.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}"]
    sink = subprocess.Popen([*cmd, "-r", str(FPS), "-i", "-", *x264(27), str(out)], stdin=subprocess.PIPE)
    frames = round(max(LIMIT.values()) / SPEED * FPS) + 2 * FPS  # the last state holds for two seconds
    for n in range(frames):
        for (x, y), pipe, trial, condition in views:
            raw = pipe.stdout.read(w * h * 3)
            done = n / FPS * SPEED >= trial["s"]
            if len(raw) == w * h * 3:
                base.paste(Image.frombytes("RGB", (w, h), raw), (x, y))
                chip(pen, x + 6, y + 6, METHODS[condition], {"dream": "#1f5fae", "cap_vision": "#0b7a52"}[condition])
            if done:
                chip(pen, x + 6, y + h - 31, f"Solved, {trial['s']:.0f} s" if trial["ok"] else "Not solved", "#1e293b")
        sink.stdin.write(base.tobytes())
        if n == 0:
            webp(base, "teaser")
    sink.stdin.close()
    assert sink.wait() == 0
    print(f"  static/videos/teaser.mp4 {out.stat().st_size / 1e6:.1f} MB")


THANKS = (
    "This work was supported by the PROMOP graduate scholarship program of UDESC and by FAPESC, through a "
    r"scholarship in the Atlas da Rob\'otica project. We thank the Parallel and Distributed Processing Laboratory "
    "(LabP2D) at UDESC for the computational resources."
)
AUTHORS = r"Alan R. Fachini$^{1,2}$, Jo\~ao Pedro Girardi$^{1}$ and Douglas Wildgrube Bertol$^{1}$"
# one line, because a second one pushes the paper to seven pages
PLACE = r"$^{1}$Santa Catarina State University (UDESC), Joinville, Brazil\quad $^{2}$Zion Robotics"
NAMED = {  # what main.tex says, and what the public PDF says in its place
    "/Author ()": r"/Author (Alan R. Fachini, Jo\string\343o Pedro Girardi, Douglas Wildgrube Bertol)",
    r"\author{\IEEEauthorblockN{Anonymous Authors}": rf"\author{{\IEEEauthorblockN{{{AUTHORS}}}",
    r"\IEEEauthorblockA{Submitted for double-blind review}": rf"\IEEEauthorblockA{{{PLACE}}}",
    # small type, so that the thanks fit in the six pages
    "\\section*{Acknowledgment}\n": "\\section*{Acknowledgment}\n{\\footnotesize\n" + THANKS + "\n",
    "\\bibliographystyle{IEEEtran}": "\\par}\n\\bibliographystyle{IEEEtran}",
}


def paper() -> None:
    source = (HERE / "main.tex").read_text()
    for old, new in NAMED.items():
        assert source.count(old) == 1, f"main.tex changed: {old[:60]}"
        source = source.replace(old, new)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(HERE / "figures", Path(tmp) / "figures")
        shutil.copy(HERE / "references.bib", tmp)
        (Path(tmp) / "paper.tex").write_text(source)
        latexmk = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"]
        subprocess.run(latexmk, cwd=tmp, check=True, capture_output=True)
        shutil.copyfile(Path(tmp) / "paper.pdf", STATIC / "pdfs" / "paper.pdf")
    print("  static/pdfs/paper.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="text,images,videos,teaser,paper")
    for name in parser.parse_args().only.split(","):
        globals()[name]()


if __name__ == "__main__":
    main()
