"""The paper's data figures, at their printed size (IEEE column 3.5 in, text width 7.16 in).

    uv run --with matplotlib python paper/figures/make_figures.py    # from the repository root

It reuses the readers of the repository's scripts/report_assets.py, so the numbers come from the same evaluated trials
as the report. Labels are Times New Roman at 7 to 8 pt, as the IEEE template asks. Reads only, writes the PDFs here.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

COL, TEXT = 3.5, 7.16  # in
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUE, GREEN, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    pyplot.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 450,
        }
    )
    return pyplot


def save(fig, out: Path, name: str) -> None:
    meta = {"Creator": None, "Producer": None, "CreationDate": None}
    fig.savefig(out / f"{name}.pdf", facecolor="white", metadata=meta)
    print(f"  {name}.pdf")


def tasks(R, out: Path) -> None:
    from PIL import Image

    plt = setup()
    titles = {
        "T1": "T1: 9-volt battery",
        "T2": "T2: multimeter",
        "T3": "T3: orange fuse",
        "T4": "T4: closest part (relay)",
        "T5": "T5: fuses, batteries",
        "T6": "T6: three named parts",
    }
    fig = plt.figure(figsize=(COL, 1.92))
    w, gap, title = 1 / 3, 0.012, 0.085
    for i, task in enumerate(R.TASKS):
        im = Image.open(R.CAPTURES / task / "1280x720" / "seed1-e0" / "top_cam.png").convert("RGB")
        ax = fig.add_axes([(i % 3) * w + gap / 2, 0.5 * (1 - i // 3) + 0.005, w - gap, 0.5 - title - 0.005])
        ax.imshow(im.crop((255, 172, 1055, 719)), aspect="auto", interpolation="lanczos")
        ax.set_title(titles[task], fontsize=8, pad=2)
        ax.axis("off")
    save(fig, out, "tasks")
    plt.close(fig)


PANELS = (  # task, capture, phrases, parts to outline, label side of each part, title
    ("T3", "seed1-e0", ("orange fuse", "white fuse"), ("orange_fuse", "white_fuse", "green_fuse"), "(a) T3"),
    ("T5", "seed1-e0", ("battery",), ("battery_1", "battery_2", "orange_fuse", "white_fuse"), "(b) T5"),
    ("T6", "seed1-e4", ("spark plug", "orange fuse"), ("spark_plug", "orange_fuse"), "(c) T6"),
    ("T1", "seed1-e2", ("battery",), ("battery", "red_block", "blue_block"), "(d) T1"),
)
SAY = {
    "(a) T3": "(a) T3: one of two names is right",
    "(b) T5": "(b) T5: a fuse matches “battery”",
    "(c) T6": "(c) T6: two names, one part",
    "(d) T1": "(d) T1: “battery” matches nothing",
}


def sam(R, out: Path) -> None:
    from matplotlib.patches import Rectangle
    from PIL import Image

    plt = setup()
    fig = plt.figure(figsize=(COL, 3.1))
    head = 0.053
    for k, (task, capture, phrases, truths, key) in enumerate(PANELS):
        folder = R.CAPTURES / task / "1280x720" / capture
        image = np.asarray(Image.open(folder / "top_cam.png").convert("RGB"))
        d = json.loads((folder / "sam3-top_cam.json").read_text())
        ax = fig.add_axes([(k % 2) * 0.5 + 0.004, 0.5 * (1 - k // 2) + 0.004, 0.492, 0.5 - head - 0.004])
        ax.imshow(image, aspect="auto", interpolation="lanczos")
        boxes = [d["truths"][n] for n in truths if n in d["truths"]]
        found = []
        for i, phrase in enumerate(phrases):
            dets = d["phrases"].get(phrase, [])
            if dets:
                best = max(dets, key=lambda x: x["score"])
                box, mask = R.decode(best)
                found.append((phrase, best["score"], box, mask, ("#1f5fae", "#c2410c")[i]))
                boxes.append(list(box))
        for name in truths:
            if name in d["truths"]:
                x0, y0, x1, y1 = d["truths"][name]
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.3))
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2))))
                low = y1 > 660  # no room below it in the frame
                ax.text(
                    (x0 + x1) / 2,
                    y0 - 5 if low else y1 + 5,
                    name.replace("_", " "),
                    va="bottom" if low else "top",
                    ha="center",
                    fontsize=8,
                    bbox={"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.8},
                )
        placed = []
        for phrase, score, (x0, y0, x1, y1), mask, colour in found:
            full = np.zeros(image.shape[:2], bool)
            full[y0:y1, x0:x1] = mask
            up = sum(R.iou((x0, y0, x1, y1), b) > 0.3 for b in placed)
            ax.contour(full, levels=[0.5], colors=[colour], linewidths=2.4 if key == "(c) T6" and not up else 1.0)
            below = (key, phrase) == ("(a) T3", "white fuse")  # above, it would cover the orange fuse
            ax.annotate(
                f"“{phrase}” {score:.2f}",
                ((x0 + x1) / 2, y1 if below else y0),
                xytext=(-16 if (key, phrase) == ("(a) T3", "orange fuse") else 0, -13 if below else 4 + 11 * up),
                textcoords="offset points",
                va="top" if below else "bottom",
                ha="center",
                fontsize=8,
                color="white",
                fontweight="bold",
                bbox={"boxstyle": "square,pad=0.12", "fc": colour, "ec": "none"},
            )
            placed.append((x0, y0, x1, y1))
        b = np.array(boxes, float)
        texts = list(ax.texts)
        x0, y0, x1, y1 = (
            b[:, 0].min() - 70,
            b[:, 1].min() - 75,
            b[:, 2].max() + 70,
            b[:, 3].max() + (75 if key == "(a) T3" else 65),
        )
        ratio = (0.492 * COL) / ((0.5 - head - 0.004) * 3.1)
        if (x1 - x0) / (y1 - y0) < ratio:
            m, h = (x0 + x1) / 2, ratio * (y1 - y0) / 2
            x0, x1 = m - h, m + h
        else:
            m, h = (y0 + y1) / 2, (x1 - x0) / ratio / 2
            y0, y1 = m - h, m + h
        dy = min(0, 719 - y1)  # keep the crop inside the frame
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1 + dy, y0 + dy)
        ax.set_title(SAY[key], fontsize=8, pad=2, loc="left")
        ax.axis("off")
        fig.canvas.draw()
        frame = ax.get_window_extent()
        for text in texts:  # push a label that crosses the panel's side back inside it
            box = (
                text.get_window_extent() if text.get_bbox_patch() is None else text.get_bbox_patch().get_window_extent()
            )
            push = max(0, frame.x0 + 3 - box.x0) - max(0, box.x1 - frame.x1 + 3)
            if push and hasattr(text, "xyann"):
                text.xyann = (text.xyann[0] + push * 72 / fig.dpi, text.xyann[1])
            elif push:
                x = text.get_position()[0]
                text.set_x(x + push / frame.width * (x1 - x0))
    save(fig, out, "sam_answers")
    plt.close(fig)


def success(R, out: Path) -> None:
    plt = setup()
    s = R.summary()
    groups = (*R.TASKS, "All")
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    width = 0.36
    for i, (cond, label, colour) in enumerate((("dream", "Dream-1", BLUE), ("cap_vision", "CaP vision", GREEN))):
        xs = np.arange(len(groups)) + (i - 0.5) * (width + 0.03)
        rate = np.array([s[(g, cond)]["k"] / s[(g, cond)]["n"] for g in groups])
        lo = np.maximum(0, rate - [s[(g, cond)]["ci"][0] for g in groups])
        hi = np.maximum(0, np.array([s[(g, cond)]["ci"][1] for g in groups]) - rate)
        ax.bar(xs, 100 * rate, width, color=colour, label=label, zorder=2, hatch=(None, "////")[i], ec="white", lw=0)
        ax.errorbar(
            xs,
            100 * rate,
            yerr=[100 * lo, 100 * hi],
            fmt="none",
            ecolor=INK,
            elinewidth=0.7,
            capsize=1.6,
            capthick=0.7,
            zorder=3,
        )
        for x, r in zip(xs, rate, strict=True):
            if r == 0:
                ax.text(x - 0.06, 2, "0", ha="right", va="bottom", fontsize=8)
    ax.axvline(len(R.TASKS) - 0.5, color=GRID, lw=0.8)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Layouts solved (%)")
    ax.yaxis.grid(color=GRID, lw=0.5, zorder=0)
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.5, 0.98), frameon=False, borderpad=0.1, handlelength=1.4)
    fig.subplots_adjust(left=0.125, right=0.995, top=0.88, bottom=0.115)
    save(fig, out, "success")
    plt.close(fig)


STRIPS = (
    ("dream", "Dream-1", (0.0, 43.6, 87.2, 174.6, 305.4, 479.9)),
    ("cap_vision", "CaP vision", (0.0, 27.2, 85.0, 117.8, 200.0, 479.9)),
)


def grab(mp4: Path, seconds: float):
    """One frame of a video, found by seeking (the repository's own grab decodes from the start)."""
    import io
    import subprocess

    from PIL import Image

    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{max(0, seconds - 0.02):.3f}", "-i", str(mp4)]
    cmd += ["-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
    return Image.open(io.BytesIO(subprocess.run(cmd, capture_output=True, check=True).stdout)).convert("RGB")


def strips(R, out: Path) -> None:
    from PIL import Image

    plt = setup()
    fig = plt.figure(figsize=(TEXT, 1.62))
    side, n = 0.022, 6
    w = (1 - side) / n
    for r, (cond, label, seconds) in enumerate(STRIPS):
        mp4 = R.video("T5", cond, 0)
        last = R.frame_count(mp4) - 1
        for k, t in enumerate(seconds):
            im = grab(mp4, min(round(t * R.FPS), last) / R.FPS)
            im = im.crop((116, 46, 277, 156)).resize((161 * 5, 110 * 5), Image.LANCZOS)  # the containers and the parts
            ax = fig.add_axes([side + k * w + 0.001, 0.5 * (1 - r) + 0.006, w - 0.002, 0.488])
            ax.imshow(im, aspect="auto")
            ax.text(
                0.02,
                0.97,
                f"{t:.0f} s",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none"},
            )
            ax.axis("off")
        fig.text(side / 2, 0.75 - 0.5 * r, label, rotation=90, ha="center", va="center", fontsize=8)
    save(fig, out, "t5_layout0")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--only", default="tasks,sam,success,strips")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo.resolve() / "scripts"))
    import report_assets as R

    for name in args.only.split(","):
        globals()[name](R, args.out)


if __name__ == "__main__":
    main()
