"""Masks of the objects a phrase names, in a camera image: the client of the SAM 3.1 service (``sam3_service``).

A :class:`Mask` is one object SAM found: its score, its box and its mask, in the image's pixels. :class:`Sam3Client`
asks the service, which runs where the GPU is (``scripts/sam3.sh``), and keeps the last image's answers, so the
perception may ask for a phrase twice in a frame for free. Standard library and NumPy only.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from phd_cap.vision.sam3_service import PORT, decode

THRESHOLD = 0.2  # SAM's score for a detection to count: the battery scores 0.27 to 0.33 on the tiles that see it


@dataclass(frozen=True, eq=False)
class Mask:
    """One object a phrase matched: ``mask`` is the whole image's size, true on the object."""

    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels, x1 and y1 exclusive
    mask: np.ndarray  # (height, width) bool

    @property
    def pixels(self) -> int:
        return int(self.mask.sum())


class Segmenter(Protocol):
    def find(self, rgb: np.ndarray, phrase: str) -> list[Mask]:
        """The objects ``phrase`` names in the image, best score first. Empty when there is none."""
        ...


class SegmenterUnavailable(RuntimeError):
    """The SAM 3.1 service did not answer: start it with scripts/sam3.sh."""


class Sam3Client:
    """The SAM 3.1 service at ``url``, with each phrase's answer kept for the last image."""

    def __init__(self, url: str = f"http://127.0.0.1:{PORT}", threshold: float = THRESHOLD, timeout: float = 600.0):
        self.url, self.threshold, self.timeout = url.rstrip("/"), threshold, timeout
        self._image: bytes | None = None
        self._found: dict[str, list[Mask]] = {}

    def find(self, rgb: np.ndarray, phrase: str) -> list[Mask]:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        data = rgb.tobytes()
        if data != self._image:
            self._image, self._found = data, {}
        if phrase not in self._found:
            self._found[phrase] = self._ask(rgb, data, phrase)
        return self._found[phrase]

    def _ask(self, rgb: np.ndarray, data: bytes, phrase: str) -> list[Mask]:
        height, width = rgb.shape[:2]
        body = {
            "rgb": base64.b64encode(data).decode(),
            "height": height,
            "width": width,
            "phrases": [phrase],
            "threshold": self.threshold,
        }
        request = urllib.request.Request(
            f"{self.url}/segment", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                answer = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"SAM 3.1 refused {phrase!r}: {error.read().decode()}") from None
        except (urllib.error.URLError, OSError) as error:
            raise SegmenterUnavailable(
                f"no SAM 3.1 service at {self.url} ({error}): start it with scripts/sam3.sh"
            ) from None
        masks = []
        for item in answer["phrases"][phrase]:
            d = decode(item)
            full = np.zeros((height, width), bool)
            x0, y0, x1, y1 = d.box
            full[y0:y1, x0:x1] = d.mask
            masks.append(Mask(d.score, d.box, full))
        return masks

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=5) as response:
                return bool(json.loads(response.read()).get("ok"))
        except (urllib.error.URLError, OSError):
            return False
