"""Draw each object's exact box on a capture's camera image: a check of the camera model, and a look at what a camera
sees. Runs on this Mac, on a folder that scripts/capture.sh copied (Pillow comes with the mujoco group).

    uv run python scripts/overlay.py captures/T1/1280x720/seed1-e0 [--camera top_cam|left_cam|right_cam]

It projects the corners of each object's world-aligned box (meta.json, the simulator's exact state) through the
camera's pose and intrinsics (phd_cap.vision.camera) and draws the box around them, red for a loose part and blue for a
container, with a dot at its centre. When the camera model is right, every box sits on its object. It writes
<camera>-overlay.png next to the image and prints each part's box in pixels.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from inspect_robots_yam.config import DEFAULT_CAMERAS
from PIL import Image, ImageDraw

from phd_cap.vision.camera import View

PART, CONTAINER = (255, 40, 40), (40, 160, 255)


def overlay(folder: Path, camera: str) -> Path:
    meta = json.loads((folder / "meta.json").read_text())
    cam = meta["cameras"][camera]
    image = Image.open(folder / f"{camera}.png").convert("RGB")
    view = View.from_pose(np.asarray(image), cam["pos"], cam["rot_xyzw_ros"], cam["k"])
    draw = ImageDraw.Draw(image)
    for name, state in meta["objects"].items():
        corners = np.array(list(product(*zip(state["low"], state["high"], strict=True))))
        uv, depth = view.project(np.vstack([corners, state["pos"]]))  # the box's corners, then its centre
        (u, v), uv, depth = uv[-1], uv[:-1], depth[:-1]
        if (depth <= 0).any():
            continue  # behind the camera
        (x0, y0), (x1, y1) = uv.min(0), uv.max(0)
        if x1 < 0 or y1 < 0 or x0 > view.size[0] or y0 > view.size[1]:
            continue  # out of the picture
        colour = PART if name in meta["free"] else CONTAINER
        draw.rectangle([x0, y0, x1, y1], outline=colour, width=2)
        draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=colour)
        draw.text((x0, max(0.0, y0 - 12)), name, fill=colour)
        if name in meta["free"]:
            print(f"{name:14s} {x1 - x0:6.1f} x {y1 - y0:6.1f} px, {np.mean(depth):.2f} m away")
    out = folder / f"{camera}-overlay.png"
    image.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+", help="capture folders, each with meta.json")
    parser.add_argument("--camera", default="top_cam", choices=DEFAULT_CAMERAS)
    args = parser.parse_args(argv)
    for folder in args.folders:
        print(overlay(folder, args.camera))
    return 0


if __name__ == "__main__":
    sys.exit(main())
