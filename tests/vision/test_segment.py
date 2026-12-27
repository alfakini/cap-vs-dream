"""The SAM 3.1 service's tiling and merging, its wire format, and the client against the service's own request
handler, with a stand-in for the model behind it."""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from phd_cap.vision import sam3_service as service
from phd_cap.vision.segment import Sam3Client, SegmenterUnavailable


def test_an_image_is_segmented_whole_and_as_a_grid_of_overlapping_tiles_inside_it():
    regions = service.crops(1280, 720)
    assert regions[0] == (0, 0, 1280, 720) and len(regions) == 1 + 16
    for x0, y0, x1, y1 in regions[1:]:
        assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720
        assert (x1 - x0, y1 - y0) == (384, 216)  # a fifth more than a cell: a part on a seam is whole in one
    covered = np.zeros((720, 1280), bool)
    for x0, y0, x1, y1 in regions[1:]:
        covered[y0:y1, x0:x1] = True
    assert covered.all()


def detection(score, box):
    x0, y0, x1, y1 = box
    return service.Detection(score, box, np.ones((y1 - y0, x1 - x0), bool))


def test_the_same_object_seen_in_two_crops_is_kept_once_with_its_best_score():
    whole = detection(0.33, (600, 488, 630, 525))
    tile = detection(0.27, (602, 489, 631, 526))  # the same battery, from a quarter
    other = detection(0.9, (100, 100, 140, 140))
    kept = service.merge([whole, tile, other])
    assert [d.score for d in kept] == [0.9, 0.33]


def test_a_piece_of_an_object_is_merged_into_the_whole_and_the_whole_kept():
    whole_bin = detection(0.93, (514, 255, 743, 456))
    inside_of_it = detection(0.94, (597, 256, 743, 384))  # SAM's bin interior, scoring a little higher
    small_box = detection(0.95, (785, 248, 956, 384))
    kept = service.merge([whole_bin, inside_of_it, small_box])
    assert sorted(d.box for d in kept) == [(514, 255, 743, 456), (785, 248, 956, 384)]


def test_a_mask_crosses_the_wire_bit_for_bit():
    rng = np.random.default_rng(0)
    d = service.Detection(0.5, (10, 20, 47, 31), rng.random((11, 37)) > 0.5)
    back = service.decode(json.loads(json.dumps(service.encode(d))))
    assert (back.score, back.box) == (0.5, (10, 20, 47, 31)) and (back.mask == d.mask).all()


class Model:
    """Stands in for SAM 3.1 behind the service's handler: every phrase finds one 5x4 object at (8, 6), except
    "refuse me", which it refuses. It keeps what it was asked."""

    device = "stand-in"

    def __init__(self):
        self.asked = []  # (the image, the phrases, the threshold) of each request

    def segment(self, rgb, phrases, threshold):
        self.asked.append((rgb.copy(), phrases, threshold))
        if phrases == ["refuse me"]:
            raise ValueError("no")
        return {phrase: [detection(0.7, (8, 6, 13, 10))] for phrase in phrases}


@pytest.fixture
def served():
    """``(client, model)``: the service's own request handler on a local port, with the stand-in for its model, and
    a client of it."""
    model = Model()
    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler(model))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()  # stops fast
    yield Sam3Client(f"http://127.0.0.1:{server.server_address[1]}"), model
    server.shutdown()
    server.server_close()  # the listening socket too, which shutdown() leaves open


def nowhere() -> str:
    """The address of a local port nothing listens on: one the system just gave out and got back."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{free.getsockname()[1]}"


def test_the_client_sends_the_image_and_puts_each_mask_back_in_it(served):
    client, model = served
    rgb = np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    (mask,) = client.find(rgb, "fuse")
    assert mask.mask.shape == (20, 30) and mask.pixels == 20 and mask.mask[6:10, 8:13].all()
    assert (mask.score, mask.box) == (0.7, (8, 6, 13, 10))
    ((image, phrases, threshold),) = model.asked
    assert np.array_equal(image, rgb) and phrases == ["fuse"] and threshold == client.threshold


def test_the_client_asks_once_per_image_and_phrase(served):
    client, model = served
    rgb = np.zeros((20, 30, 3), np.uint8)
    client.find(rgb, "fuse")
    client.find(rgb, "fuse")
    assert len(model.asked) == 1  # the same image and phrase: answered from what it kept
    client.find(rgb, "battery")
    assert [phrases for _, phrases, _ in model.asked] == [["fuse"], ["battery"]]  # another phrase asks
    client.find(rgb + 1, "fuse")
    assert len(model.asked) == 3  # and so does a new image


def test_a_refusal_says_why_and_the_service_goes_on_serving(served):
    client, _ = served
    rgb = np.zeros((20, 30, 3), np.uint8)
    with pytest.raises(RuntimeError, match=r"SAM 3\.1 refused 'refuse me'.*ValueError: no"):
        client.find(rgb, "refuse me")
    assert len(client.find(rgb, "fuse")) == 1


def test_the_service_says_it_is_up_and_knows_no_other_path(served):
    client, _ = served
    assert client.healthy()
    with urllib.request.urlopen(f"{client.url}/health", timeout=5) as response:
        assert json.loads(response.read()) == {"ok": True, "device": "stand-in"}
    for request in (f"{client.url}/elsewhere", urllib.request.Request(f"{client.url}/elsewhere", b"{}")):
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=5)
        assert refused.value.code == 404 and json.loads(refused.value.read()) == {"error": "no /elsewhere"}


def test_a_missing_service_says_how_to_start_it_and_is_not_healthy():
    url = nowhere()
    with pytest.raises(SegmenterUnavailable, match=rf"no SAM 3.1 service at {url} .*scripts/sam3\.sh"):
        Sam3Client(url, timeout=2).find(np.zeros((4, 4, 3), np.uint8), "fuse")
    assert not Sam3Client(url).healthy()
