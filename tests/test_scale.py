"""Pixel -> mm conversion for the close-range gap."""

import math

import pytest

from pipespacing.gap import GapResult, measure_gap
from pipespacing.geometry import Camera
from pipespacing.scale import cylinder_gap, gap_to_mm, scale_from_distance, scale_from_pipe_od, scale_fixed
from pipespacing.synth import SynthSpec, render_pipe_pair


def tangent_edges_px(axis_x_mm: float, axis_z_mm: float, radius_mm: float, cam: Camera):
    """Image x of a vertical cylinder's two silhouette edges (exact pinhole projection)."""
    d = math.hypot(axis_x_mm, axis_z_mm)
    mid, half = math.atan2(axis_x_mm, axis_z_mm), math.asin(radius_mm / d)
    return tuple(cam.cx + cam.fx * math.tan(a) for a in (mid - half, mid + half))


def fake_result(left_outer, left_inner, right_inner, right_outer, tilt_deg=0.0) -> GapResult:
    return GapResult(
        ok=True, gap_px=right_inner - left_inner, tilt_deg=tilt_deg,
        left_edge_x=left_inner, right_edge_x=right_inner,
        left_outer_x=left_outer, right_outer_x=right_outer,
        left_pipe_px=left_inner - left_outer, right_pipe_px=right_outer - right_inner,
    )


CAM = Camera(fx=1400.0, fy=1400.0, cx=960.0, cy=540.0)


def test_fixed_scale():
    res = GapResult(ok=True, gap_px=40.0)
    assert gap_to_mm(res, scale_fixed(0.25)).gap_mm == pytest.approx(10.0)


def test_distance_scale():
    s = scale_from_distance(distance_mm=280.0, focal_px=1400.0)
    assert s.mm_per_px == pytest.approx(0.2)
    assert gap_to_mm(GapResult(ok=True, gap_px=50.0), s).gap_mm == pytest.approx(10.0)


def test_pipe_od_scale_on_synthetic_image():
    img, truth = render_pipe_pair(SynthSpec(gap_px=40.0, pipe_width_px=(110.0, 110.0), noise_sigma=3))
    res = measure_gap(img)
    od_mm = 48.3  # 1-1/2" NPS
    expected_mm = truth.gap_px * od_mm / truth.left_pipe_px
    out = gap_to_mm(res, scale_from_pipe_od(res, od_mm))
    assert out.gap_mm == pytest.approx(expected_mm, rel=0.02)


def test_pipe_od_scale_needs_a_visible_pipe_width():
    with pytest.raises(ValueError):
        scale_from_pipe_od(GapResult(ok=True, gap_px=40.0), 48.3)


@pytest.mark.parametrize("offset_mm", [0.0, 35.0])
def test_cylinder_model_is_exact_at_close_range(offset_mm):
    r, gap, z = 30.0, 20.0, 250.0           # 60 mm pipes, 20 mm apart, 25 cm away
    lx = offset_mm - gap / 2 - r
    rx = offset_mm + gap / 2 + r
    lo, li = tangent_edges_px(lx, z, r, CAM)
    ri, ro = tangent_edges_px(rx, z, r, CAM)
    res = fake_result(lo, li, ri, ro)

    exact = cylinder_gap(res, CAM, od_mm=2 * r)
    assert exact.gap_mm == pytest.approx(gap, abs=0.05)
    assert exact.left_depth_mm == pytest.approx(math.hypot(lx, z), abs=0.5)

    # The flat similar-triangles shortcut is noticeably off this close.
    naive = gap_to_mm(res, scale_from_pipe_od(res, 2 * r)).gap_mm
    assert abs(naive - gap) > 3 * abs(exact.gap_mm - gap)


def test_cylinder_model_pipes_at_different_depths():
    r = 25.0
    left, right = (-40.0, 240.0), (30.0, 290.0)        # (x, z) of each axis, mm
    lo, li = tangent_edges_px(*left, r, CAM)
    ri, ro = tangent_edges_px(*right, r, CAM)
    out = cylinder_gap(fake_result(lo, li, ri, ro), CAM, od_mm=2 * r)
    true_gap = math.dist(left, right) - 2 * r
    assert out.gap_mm == pytest.approx(true_gap, abs=0.1)
    assert out.right_depth_mm > out.left_depth_mm


def test_cylinder_model_handles_in_plane_tilt():
    """Rolling the camera rotates the pipes in the image; rows cut them at 1/cos(t)."""
    r, gap, z, t = 30.0, 20.0, 250.0, math.radians(8.0)
    lo, li = tangent_edges_px(-gap / 2 - r, z, r, CAM)
    ri, ro = tangent_edges_px(gap / 2 + r, z, r, CAM)
    # A horizontal row through the principal point crosses each edge at (x - cx) / cos(t).
    stretch = lambda x: CAM.cx + (x - CAM.cx) / math.cos(t)
    res = fake_result(*(stretch(x) for x in (lo, li, ri, ro)), tilt_deg=8.0)
    assert cylinder_gap(res, CAM, od_mm=2 * r).gap_mm == pytest.approx(gap, abs=0.1)


def test_cylinder_model_needs_at_least_one_whole_pipe():
    with pytest.raises(ValueError):
        cylinder_gap(GapResult(ok=True, gap_px=40.0, left_edge_x=900, right_edge_x=940), CAM, od_mm=60)


@pytest.mark.parametrize("hidden", ["left_outer_x", "right_outer_x"])
def test_cylinder_model_with_one_whole_pipe(hidden):
    """One pipe fully in view + same-depth assumption is still exact."""
    r, gap, z, off = 30.0, 20.0, 250.0, 25.0
    lo, li = tangent_edges_px(off - gap / 2 - r, z, r, CAM)
    ri, ro = tangent_edges_px(off + gap / 2 + r, z, r, CAM)
    res = fake_result(lo, li, ri, ro)
    setattr(res, hidden, None)
    out = cylinder_gap(res, CAM, od_mm=2 * r)
    assert out.method == "cylinder_1"
    assert out.gap_mm == pytest.approx(gap, abs=0.05)
