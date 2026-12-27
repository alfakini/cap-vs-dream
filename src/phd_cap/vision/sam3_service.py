"""SAM 3.1 as a local HTTP service: masks of the objects a phrase names, in an image. Run with SAM's own Python.

    ~/sam3-venv/bin/python ~/phd-cap/src/phd_cap/vision/sam3_service.py --checkpoint ~/sam3.1/sam3.1_multiplex.pt
        [--port 8310] [--device cuda|mps|cpu]

``scripts/sam3.sh`` builds that environment (Meta's ``sam3`` code, its PyTorch, the gated checkpoint) and starts this,
on the instance or on this Mac. ``phd_cap.vision.segment`` is its client. This file imports nothing of phd_cap, and
NumPy and the standard library at the top only, so it runs in SAM's environment and its helpers are tested in ours.

    GET  /health   {"ok": true, "device": "cuda"}
    POST /segment  {"rgb": base64 of the (H, W, 3) uint8 bytes, "height": H, "width": W, "phrases": ["fuse", ...],
                    "threshold": 0.2}
               ->  {"phrases": {"fuse": [{"score": 0.84, "box": [x0, y0, x1, y1], "mask": base64 of the packed bits
                    of the mask inside the box}, ...]}}

SAM resizes every image to 1008 pixels on its long side, so a part 30 pixels across in a 1280x720 frame is lost: the
9-volt battery scores nothing on the whole frame, 0.15 on quarters of it and 0.68 on a 4x4 grid of tiles. Each image is
therefore segmented whole and as a grid of overlapping tiles (:func:`crops`), each enlarged by SAM, and the detections
are put back in the frame's pixels and merged (:func:`merge`): of two that overlap, the higher score stays.
The last image's encodings are kept, so asking for more phrases in the same frame encodes nothing again.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

PORT = 8310
GRID = 4  # tiles a side: a 1280x720 frame's tiles are 384x216, which SAM enlarges about 2.6 times
OVERLAP = 0.2  # each tile is this much wider than a grid cell, so a part on a seam is whole in one
SAME = 0.5  # two detections whose boxes overlap this much (intersection over union) are the same object
PIECE = 0.8  # a detection with this share of its box inside another's is a piece of it (the bin's inside, a tile's cut)
CLOSE = 0.1  # a whole object scoring within this of a piece of it is kept over the piece


@dataclass(frozen=True)
class Detection:
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the frame's pixels, x1 and y1 exclusive
    mask: np.ndarray  # bool, the box's size: (y1 - y0, x1 - x0)


def crops(width: int, height: int, grid: int = GRID, overlap: float = OVERLAP) -> list[tuple[int, int, int, int]]:
    """The regions segmented: the whole frame, then a ``grid`` x ``grid`` of tiles, each ``1 + overlap`` times a cell's
    size, spread evenly from edge to edge."""
    w, h = round(width / grid * (1 + overlap)), round(height / grid * (1 + overlap))
    xs = np.linspace(0, width - w, grid).round().astype(int)
    ys = np.linspace(0, height - h, grid).round().astype(int)
    return [(0, 0, width, height), *((int(x), int(y), int(x) + w, int(y) + h) for y in ys for x in xs)]


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def inside(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """The share of box ``a`` inside box ``b``."""
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area else 0.0


def merge(found: list[Detection], same: float = SAME) -> list[Detection]:
    """Detections from all the crops, one per object, by score: one that overlaps a kept one is the same object, and
    so is a piece of one (mostly inside it). A whole object scoring about as well as a kept piece of it replaces it:
    SAM gives the bin's inside at 0.94 and the whole bin at 0.93."""
    kept: list[Detection] = []
    for d in sorted(found, key=lambda d: -d.score):
        for i, k in enumerate(kept):
            if box_iou(d.box, k.box) >= same or inside(d.box, k.box) >= PIECE:
                break  # the same object, or a piece of it
            if inside(k.box, d.box) >= PIECE and d.score >= k.score - CLOSE:
                kept[i] = d  # the whole of what was kept as a piece
                break
        else:
            kept.append(d)
    return kept


def encode(d: Detection) -> dict[str, Any]:
    return {"score": d.score, "box": list(d.box), "mask": base64.b64encode(np.packbits(d.mask)).decode()}


def decode(item: dict[str, Any]) -> Detection:
    x0, y0, x1, y1 = (int(v) for v in item["box"])
    bits = np.unpackbits(np.frombuffer(base64.b64decode(item["mask"]), np.uint8))
    return Detection(
        float(item["score"]), (x0, y0, x1, y1), bits[: (y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0) > 0
    )


class Segmenter:
    """SAM 3.1's image model on one device, with the last image's crops encoded."""

    def __init__(self, checkpoint: str, device: str) -> None:
        import torch

        self.torch, self.device = torch, device
        self.model = _build(checkpoint, device)
        from sam3.model.sam3_image_processor import Sam3Processor

        self.processor = Sam3Processor(self.model, device=device)
        self.lock = threading.Lock()  # one image at a time on the GPU
        self.key: str | None = None
        self.states: list[tuple[tuple[int, int, int, int], Any]] = []

    def segment(self, rgb: np.ndarray, phrases: list[str], threshold: float) -> dict[str, list[Detection]]:
        from PIL import Image

        torch = self.torch
        with self.lock, torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            key = hashlib.sha1(rgb.tobytes()).hexdigest()
            if key != self.key:
                height, width = rgb.shape[:2]
                image = Image.fromarray(rgb)
                self.states = [(c, self.processor.set_image(image.crop(c))) for c in crops(width, height)]
                self.key = key
            self.processor.confidence_threshold = threshold  # SAM decodes masks only for the queries above it
            out = {}
            for phrase in phrases:
                found = []
                for (x0, y0, _, _), state in self.states:
                    self.processor.reset_all_prompts(state)
                    result = self.processor.set_text_prompt(prompt=phrase, state=state)
                    scores = result["scores"].float().cpu().numpy()
                    masks = result["masks"].float().cpu().numpy() > 0.5
                    for score, mask in zip(scores, masks, strict=True):
                        mask = mask.reshape(mask.shape[-2:])
                        ys, xs = np.nonzero(mask)
                        if not len(xs):
                            continue
                        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                        box = (int(x0 + bx0), int(y0 + by0), int(x0 + bx1), int(y0 + by1))
                        found.append(Detection(float(score), box, mask[by0:by1, bx0:bx1].copy()))
                out[phrase] = merge(found)
            return out


def _build(checkpoint: str, device: str) -> Any:
    """The image model on ``device``. On a machine without Triton (macOS) sam3's video tracker cannot be imported,
    and the image path never runs its one Triton module, so a stand-in replaces it. Without CUDA, the two caches sam3
    builds on "cuda" (position encodings, decoder coordinates) are built on ``device``."""
    import importlib.util
    import types

    import torch

    if importlib.util.find_spec("triton") is None:
        edt = types.ModuleType("sam3.model.edt")

        def edt_triton(*_: Any, **__: Any) -> Any:
            raise RuntimeError("edt_triton needs Triton, which this machine lacks (video tracking only)")

        edt.edt_triton = edt_triton  # type: ignore[attr-defined]
        sys.modules["sam3.model.edt"] = edt
    from sam3.model_builder import build_sam3_image_model

    if device == "cuda":
        return build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device="cuda")
    names = ("zeros", "ones", "empty", "full", "arange", "linspace", "tensor")
    real = {n: getattr(torch, n) for n in names}

    def redirected(fn: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            if str(kwargs.get("device", "")).startswith("cuda"):
                kwargs["device"] = device
            return fn(*args, **kwargs)

        return call

    for n in names:
        setattr(torch, n, redirected(real[n]))
    try:
        model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device="cpu")
    finally:
        for n in names:
            setattr(torch, n, real[n])
    return model.to(device)


def handler(segmenter: Segmenter) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, {"ok": True, "device": segmenter.device})
            else:
                self._reply(404, {"error": f"no {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/segment":
                self._reply(404, {"error": f"no {self.path}"})
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                shape = (int(request["height"]), int(request["width"]), 3)
                rgb = np.frombuffer(base64.b64decode(request["rgb"]), np.uint8).reshape(shape)
                found = segmenter.segment(rgb, list(request["phrases"]), float(request.get("threshold", 0.2)))
            except Exception as error:  # the client gets the reason, and the service keeps serving
                self._reply(400, {"error": f"{type(error).__name__}: {error}"})
                return
            self._reply(200, {"phrases": {p: [encode(d) for d in ds] for p, ds in found.items()}})

        def log_message(self, format: str, *args: Any) -> None:
            pass  # one line per request would bury the job's log

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: cuda if it is there, else mps)")
    args = parser.parse_args(argv)
    import torch

    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    segmenter = Segmenter(args.checkpoint, device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(segmenter))
    print(f"SAM 3.1 on {device}, serving on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
