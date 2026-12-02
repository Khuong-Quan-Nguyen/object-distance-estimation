"""The API without PyTorch (the free gap-only deploy): health works, rack analysis says why it can't run."""

import io

from fastapi.testclient import TestClient
from PIL import Image

import backend.main as main

client = TestClient(main.app)


def jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "gray").save(buf, format="JPEG")
    return buf.getvalue()


def test_health_without_torch(monkeypatch):
    monkeypatch.setattr(main, "HAS_TORCH", False)
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["status"] == "ok"
    assert d["features"] == {"gap": True, "rack": False}
    assert d["detector"] is None


def test_analyze_without_torch_is_503(monkeypatch):
    monkeypatch.setattr(main, "HAS_TORCH", False)
    r = client.post("/api/analyze", files={"file": ("a.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 503
    assert "rack inspection" in r.json()["detail"]
