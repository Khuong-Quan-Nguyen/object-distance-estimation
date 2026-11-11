"""Image/video gap analysis: scale selection, flags, overlay."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_scale import CAM, tangent_edges_px  # noqa: E402

from pipespacing.gap_report import GapOptions, analyze_gap_frames, analyze_gap_image  # noqa: E402
from pipespacing.synth import SynthSpec, render_pipe_pair  # noqa: E402


def rgb(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(gray).convert("RGB")


def test_fixed_scale_and_overlay():
    img, truth = render_pipe_pair(SynthSpec(gap_px=40.0, noise_sigma=2))
    rep = analyze_gap_image(rgb(img), GapOptions(mm_per_px=0.2))
    assert rep.ok
    assert rep.method == "fixed"
    assert rep.gap_mm == pytest.approx(truth.gap_px * 0.2, abs=0.3)
    assert rep.annotated.size == (640, 400)
    assert rep.to_dict()["gap_mm"] == pytest.approx(rep.gap_mm, abs=1e-3)


def test_no_scale_reports_pixels_only():
    img, _ = render_pipe_pair(SynthSpec(gap_px=40.0))
    rep = analyze_gap_image(img, GapOptions())
    assert rep.ok and rep.gap_mm is None and rep.method == "px"


def test_auto_prefers_cylinder_when_od_and_all_edges_visible():
    img, _ = render_pipe_pair(SynthSpec(gap_px=40.0, noise_sigma=2))
    rep = analyze_gap_image(img, GapOptions(od_mm=60.0, focal_px=900.0))
    assert rep.method == "cylinder"
    assert rep.left_depth_mm and rep.right_depth_mm


def test_auto_falls_back_to_distance_when_outer_edges_hidden():
    # Wide pipes: outer edges fall outside the frame.
    img, _ = render_pipe_pair(SynthSpec(gap_px=40.0, pipe_width_px=(400.0, 400.0)))
    rep = analyze_gap_image(img, GapOptions(od_mm=60.0, distance_mm=250.0, focal_px=1000.0))
    assert rep.method == "distance"
    assert rep.gap_mm == pytest.approx(rep.gap_px * 0.25, rel=1e-6)


def test_cylinder_gap_tolerates_a_guessed_focal_length():
    """
    A focal error scales depth and ray angles together, so it mostly cancels
    in the gap (second-order error) while depth scales with it directly.
    Within +/-15 % (a typical phone HFOV guess) cylinder still beats pipe_od.
    """
    from pipespacing.geometry import Camera
    from pipespacing.scale import cylinder_gap, gap_to_mm, scale_from_pipe_od
    from test_scale import fake_result

    r, gap, z = 30.0, 20.0, 250.0
    lo, li = tangent_edges_px(-gap / 2 - r, z, r, CAM)
    ri, ro = tangent_edges_px(gap / 2 + r, z, r, CAM)
    res = fake_result(lo, li, ri, ro)
    naive_err = abs(gap_to_mm(res, scale_from_pipe_od(res, 2 * r)).gap_mm - gap)
    for k in (0.7, 0.85, 1.15, 1.3):
        wrong = Camera(CAM.fx * k, CAM.fy * k, CAM.cx, CAM.cy)
        out = cylinder_gap(res, wrong, od_mm=2 * r)
        assert out.gap_mm == pytest.approx(gap, rel=0.025)
        assert abs(out.left_depth_mm / math.hypot(-gap / 2 - r, z) - k) < 0.05
        if 0.85 <= k <= 1.15:
            assert abs(out.gap_mm - gap) < naive_err


def test_flag_below_minimum_gap():
    img, _ = render_pipe_pair(SynthSpec(gap_px=40.0))
    assert analyze_gap_image(img, GapOptions(mm_per_px=0.2, min_gap_mm=10.0)).flagged
    assert not analyze_gap_image(img, GapOptions(mm_per_px=0.2, min_gap_mm=5.0)).flagged


def test_failed_image_still_annotated():
    blank = np.full((300, 400), 90, np.uint8)
    rep = analyze_gap_image(blank, GapOptions(mm_per_px=0.2))
    assert not rep.ok and rep.reason
    assert rep.annotated.size == (400, 300)


def test_video_report_uses_best_frames():
    frames = [render_pipe_pair(SynthSpec(gap_px=36.0, seed=s, blur_sigma=b))[0]
              for s, b in enumerate([1.0, 4.0, 1.0, 1.0, 3.5])]
    rep = analyze_gap_frames(frames, GapOptions(mm_per_px=0.25, gap_darker=True), top_k=3)
    assert rep.ok
    assert rep.gap_mm == pytest.approx(36.0 * 0.25, abs=0.3)
    assert rep.best_index in {0, 2, 3}
    assert len(rep.frames) == 5
    d = rep.to_dict()
    assert d["n_frames"] == 5 and len(d["best_frames"]) == 3
