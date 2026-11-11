"""End-to-end CLI run on a synthetic photo and video."""

import json

import cv2
import pytest
from PIL import Image

import scan_gap
from pipespacing.synth import SynthSpec, render_pipe_pair


def test_cli_image_and_video(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    img, _ = render_pipe_pair(SynthSpec(gap_px=40.0, noise_sigma=2))
    Image.fromarray(img).save(inp / "photo.png")

    writer = cv2.VideoWriter(str(inp / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 400))
    for s in range(8):
        frame, _ = render_pipe_pair(SynthSpec(gap_px=40.0, seed=s, blur_sigma=1.0 + (s % 3)))
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()

    out = tmp_path / "out"
    summary = scan_gap.main([str(inp), "--out", str(out), "--mm-per-px", "0.25",
                             "--min-gap-mm", "12", "--gap", "dark", "--top-k", "3"])

    by_name = {s["input"]: s for s in summary}
    assert by_name["photo.png"]["gap_mm"] == pytest.approx(10.0, abs=0.3)
    assert by_name["photo.png"]["flagged"] is True
    assert by_name["clip.avi"]["n_frames"] == 8
    assert by_name["clip.avi"]["gap_mm"] == pytest.approx(10.0, abs=0.4)

    assert (out / "annotated" / "photo.jpg").exists()
    assert (out / "annotated" / "clip.jpg").exists()
    assert len((out / "frames" / "clip.csv").read_text().strip().splitlines()) == 9
    assert len(json.loads((out / "summary.json").read_text())) == 2
    assert (out / "results.csv").read_text().count("\n") == 3
