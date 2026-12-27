"""How well SAM 3.1 finds each part in the captures, against where the part truly is. Runs where the service runs.

    python scripts/vision_benchmark.py captures [--tasks T1,T2] [--camera top_cam] [--url http://127.0.0.1:8310]
    python scripts/vision_benchmark.py captures --report      the table again, from the saved detections, anywhere
    python scripts/vision_benchmark.py captures --looks       the wrist cameras' looks (look-<part>-e<epoch>) instead

For each development layout that scripts/capture.sh saved (seed<S>-e<epoch>, not the probes), it asks the SAM 3.1
service (scripts/sam3.sh) for each object by a phrase a program would use, and for each kind word, and compares the
answers with the object's true box: its exact bounds (meta.json) projected into the image (phd_cap.vision.camera). A
detection is the object when their boxes overlap by 0.3 or more (intersection over union). The answers are saved
next to the frame (<layout>/sam3-<camera>.json, masks inside), so the geometry that comes next is built on them
offline. The table gives, per phrase: how often SAM's best answer is the object, how often any answer is, the score of
the object's answer, and how often another object outscores it.

    python scripts/vision_benchmark.py captures --geometry    from the saved detections, anywhere

fits each found object's box to its mask (phd_cap.vision.fit, the top camera alone) and compares it with the exact
pose the oracle gives (phd_cap.oracle): the error of its centre on the table, its height, its footprint's sides and its
turn, per object, as the median and the worst over the layouts.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from phd_cap.vision.camera import View
from phd_cap.vision.sam3_service import box_iou, encode
from phd_cap.vision.segment import Sam3Client

MATCH = 0.3  # box overlap (intersection over union) for a detection to be the object
CONTAINER_WORDS = ("bin", "box")
KINDS = {"T2": (), "T3": ("fuse",), "T4": ("part",), "T5": ("fuse", "battery"), "T6": ()}


def phrase(name: str) -> str:
    """The phrase a program would use for an object: its name in words, without a number, a container a box."""
    words = [w for w in name.split("_") if not w.isdigit()]
    if any(w in CONTAINER_WORDS for w in words):
        return "small box" if "small" in words else "cardboard box"
    return " ".join(words)


def truth_box(view: View, state: dict) -> tuple[int, int, int, int] | None:
    """An object's exact bounds projected into the image, as a pixel box, or None when it is behind the camera."""
    corners = np.array(list(product(*zip(state["low"], state["high"], strict=True))))
    uv, depth = view.project(corners)
    if (depth <= 0).any():
        return None
    (x0, y0), (x1, y1) = np.floor(uv.min(0)), np.ceil(uv.max(0))
    return int(x0), int(y0), int(x1), int(y1)


def detect(folder: Path, camera: str, client: Sam3Client) -> dict:
    """Ask the service for each phrase in one layout's frame, and save the answers with the true boxes."""
    meta = json.loads((folder / "meta.json").read_text())
    cam = meta["cameras"][camera]
    rgb = np.asarray(Image.open(folder / f"{camera}.png").convert("RGB"))
    view = View.from_pose(rgb, cam["pos"], cam["rot_xyzw_ros"], cam["k"])
    truths = {name: truth_box(view, state) for name, state in meta["objects"].items()}
    names = [n for n in meta["objects"] if not n.endswith("_block")]  # T1's blocks are no program's target
    phrases = sorted({phrase(n) for n in names} | set(KINDS.get(meta["task"], ())))
    found = {}
    for p in phrases:
        found[p] = [encode(_detection(m)) for m in client.find(rgb, p)]
    record = {
        "task": meta["task"],
        "layout": folder.name,
        "camera": camera,
        "truths": truths,
        "phrases": found,
        "names": names,
    }
    (folder / f"sam3-{camera}.json").write_text(json.dumps(record) + "\n")
    return record


def _detection(mask):
    """A segment.Mask as the service's Detection, its mask cut to its box, to save it small."""
    from phd_cap.vision.sam3_service import Detection

    x0, y0, x1, y1 = mask.box
    return Detection(mask.score, mask.box, mask.mask[y0:y1, x0:x1])


def score(records: list[dict]) -> list[tuple]:
    """Per (task, phrase, object): layouts, best answer is it, any answer is it, its score, outscored by another."""
    rows: dict[tuple[str, str, str], list] = {}
    for record in records:
        truths = record["truths"]
        looked_at = record.get("layout", "").startswith("look-") and record["layout"][5:].rsplit("-e", 1)[0]
        for p, answers in record["phrases"].items():
            targets = [n for n in record["names"] if phrase(n) == p or p in KINDS.get(record["task"], ())]
            if looked_at:  # a look: only the part it was aimed at, as the others are seldom in its view
                targets = [n for n in targets if n == looked_at]
            for name in targets:
                if p in KINDS.get(record["task"], ()) and (phrase(name) in ("cardboard box", "small box")):
                    continue  # a kind word names parts, not the containers
                truth = truths.get(name)
                if truth is None:
                    continue
                hits = [a for a in answers if box_iou(tuple(a["box"]), tuple(truth)) >= MATCH]
                best = hits[0]["score"] if hits else None
                top = bool(answers) and box_iou(tuple(answers[0]["box"]), tuple(truth)) >= MATCH
                outscored = bool(hits) and any(
                    a["score"] > best and box_iou(tuple(a["box"]), tuple(truth)) < MATCH for a in answers
                )
                row = rows.setdefault((record["task"], p, name), [0, 0, 0, [], 0])
                row[0] += 1
                row[1] += top
                row[2] += bool(hits)
                if best is not None:
                    row[3].append(best)
                row[4] += outscored
    return [(*key, *values) for key, values in sorted(rows.items())]


def geometry(records: list[dict], captures: Path, size: str) -> str:
    """Each found object's fitted box against the oracle's, per object: median and worst errors over the layouts."""
    from yam_arena import task_file
    from yam_arena.station import TABLE_TOP

    from phd_cap.oracle.perception import OraclePerception, names_of, shapes_of
    from phd_cap.vision.fit import fit_box
    from phd_cap.vision.sam3_service import decode

    errors: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}
    for record in records:
        folder = captures / record["task"] / size / record["layout"]
        meta = json.loads((folder / "meta.json").read_text())
        cam = meta["cameras"][record["camera"]]
        rgb = np.asarray(Image.open(folder / f"{record['camera']}.png").convert("RGB"))
        view = View.from_pose(rgb, cam["pos"], cam["rot_xyzw_ros"], cam["k"])
        task = task_file.load(Path(__file__).resolve().parents[1] / "tasks" / record["task"] / "task.py")
        states = {
            n: task_file.ObjectState(
                *(np.array(o[k]) for k in ("pos", "quat_xyzw")),
                np.zeros(3),
                np.zeros(3),
                np.array(o["low"]),
                np.array(o["high"]),
            )
            for n, o in meta["objects"].items()
        }
        oracle = OraclePerception(names_of(task), lambda states=states: states, shapes=shapes_of(task))
        for name in record["names"]:
            truth = record["truths"].get(name)
            answers = record["phrases"].get(phrase(name), [])
            hits = [a for a in answers if truth and box_iou(tuple(a["box"]), tuple(truth)) >= MATCH]
            if not hits:
                continue
            d = decode(hits[0])
            mask = np.zeros(rgb.shape[:2], bool)
            x0, y0, x1, y1 = d.box
            mask[y0:y1, x0:x1] = d.mask
            box = fit_box([(view, mask)], TABLE_TOP)
            if box is None:
                continue
            located, footprint = oracle.locate(name), oracle.footprint(name)
            xy = float(np.linalg.norm(box.xy - located.pos[:2])) * 1000
            height = abs(float(box.sides[2] - located.size[2])) * 1000
            sides = (
                float(np.abs(np.sort(box.sides[:2]) - np.sort(footprint.size)).max()) * 1000 if footprint else np.nan
            )
            long_yaw = footprint.yaw + (np.pi / 2 if footprint.size[1] > footprint.size[0] else 0.0) if footprint else 0
            turn = np.degrees(abs((box.yaw - long_yaw + np.pi / 2) % np.pi - np.pi / 2)) if footprint else np.nan
            errors.setdefault((record["task"], name), []).append((xy, height, sides, turn))
    heads = ("centre mm", "height mm", "sides mm", "turn deg")
    lines = [f"{'task':5s} {'object':13s} {'n':>2s}   " + "  ".join(f"{h:>13s}" for h in heads)]
    for (task, name), values in sorted(errors.items()):
        v = np.array(values)
        cells = [f"{np.nanmedian(v[:, i]):5.1f} / {np.nanmax(v[:, i]):5.1f}" for i in range(4)]
        lines.append(f"{task:5s} {name:13s} {len(v):>2d}   " + "  ".join(f"{c:>13s}" for c in cells))
    return "\n".join(lines) + "\n(median / worst over the layouts where SAM found the object)"


def report(rows: list[tuple]) -> str:
    lines = [f"{'task':5s} {'phrase':15s} {'object':13s} {'top':>5s} {'any':>5s} {'score':>6s} {'beaten':>7s}"]
    for task, p, name, n, top, hit, scores, beaten in rows:
        mean = f"{np.mean(scores):.2f}" if scores else "-"
        lines.append(f"{task:5s} {p:15s} {name:13s} {top:>2d}/{n:<2d} {hit:>2d}/{n:<2d} {mean:>6s} {beaten:>4d}/{n}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--tasks", default="T1,T2,T3,T4,T5,T6")
    parser.add_argument("--camera", default="top_cam")
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--url", default=None, help="the service (default: Sam3Client's)")
    parser.add_argument("--report", action="store_true", help="only the table, from the saved detections")
    parser.add_argument("--geometry", action="store_true", help="the fitted boxes against the oracle's, from the saved")
    parser.add_argument(
        "--looks", action="store_true", help="the looks' frames, each with the camera of the arm that looked"
    )
    args = parser.parse_args(argv)
    pattern = "look-*-e*" if args.looks else "seed*-e*"
    folders = [
        f
        for t in args.tasks.split(",")
        for f in sorted((args.captures / t / args.size).glob(pattern))
        if (f / "meta.json").is_file()
    ]

    def camera_of(folder: Path) -> str:
        return f"{json.loads((folder / 'meta.json').read_text())['look']['arm']}_cam" if args.looks else args.camera

    if not folders:
        parser.error(f"no captured layouts under {args.captures}")
    records = []
    if args.report or args.geometry:
        for f in folders:
            saved = f / f"sam3-{camera_of(f)}.json"
            if saved.is_file():
                records.append({"layout": f.name, **json.loads(saved.read_text())})
        if args.geometry:
            print(geometry(records, args.captures, args.size))
            return 0
    else:
        client = Sam3Client(args.url) if args.url else Sam3Client()
        if not client.healthy():
            parser.error(f"no SAM 3.1 service at {client.url}: scripts/sam3.sh start")
        for f in folders:
            records.append(detect(f, camera_of(f), client))
            print(f"{f}: done", file=sys.stderr, flush=True)
    print(report(score(records)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
