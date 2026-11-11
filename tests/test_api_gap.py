"""POST /api/gap with a synthetic image and video (no ML models are loaded)."""

import io

import cv2
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from pipespacing.synth import SynthSpec, render_pipe_pair

client = TestClient(app)


def png_bytes(**spec) -> bytes:
    img, _ = render_pipe_pair(SynthSpec(**spec))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def test_gap_image():
    r = client.post("/api/gap", files={"file": ("p.png", png_bytes(gap_px=40.0), "image/png")},
                    data={"mm_per_px": "0.25", "min_gap_mm": "12"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["kind"] == "image" and d["ok"]
    assert d["gap_mm"] == pytest.approx(10.0, abs=0.3)
    assert d["flagged"] is True
    assert d["annotated_image_base64"]


def test_gap_video(tmp_path):
    path = tmp_path / "c.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 400))
    for s in range(6):
        w.write(cv2.cvtColor(render_pipe_pair(SynthSpec(gap_px=40.0, seed=s))[0], cv2.COLOR_GRAY2BGR))
    w.release()
    r = client.post("/api/gap", files={"file": ("c.avi", path.read_bytes(), "video/x-msvideo")},
                    data={"mm_per_px": "0.25", "gap": "dark", "top_k": "3"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["kind"] == "video" and d["n_frames"] == 6 and len(d["frames"]) == 6
    assert d["gap_mm"] == pytest.approx(10.0, abs=0.4)


@pytest.mark.parametrize("data", [{"mode": "nonsense"}, {"gap": "sideways"}])
def test_gap_rejects_bad_options(data):
    r = client.post("/api/gap", files={"file": ("p.png", png_bytes(gap_px=40.0), "image/png")}, data=data)
    assert r.status_code == 400


def test_gap_rejects_non_image():
    r = client.post("/api/gap", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_gap_page_is_served():
    r = client.get("/gap.html")
    assert r.status_code == 200 and "/api/gap" in r.text
