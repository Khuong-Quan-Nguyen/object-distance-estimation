"""mm accuracy on perspective-correct renders (ray-cast 3D cylinders)."""

import numpy as np
import pytest

from pipespacing.gap_report import GapOptions, analyze_gap_image
from pipespacing.synth import PerspectiveSpec, render_perspective


def measure(spec: PerspectiveSpec, mode: str = "cylinder"):
    img, truth = render_perspective(spec)
    rep = analyze_gap_image(img, GapOptions(mode=mode, od_mm=spec.od_mm[0], right_od_mm=spec.od_mm[1],
                                            focal_px=spec.focal_px, gap_darker=True))
    return rep, truth


def test_truth_edges_match_the_image():
    img, truth = render_perspective(PerspectiveSpec(noise_sigma=0))
    from pipespacing.gap import measure_gap
    res = measure_gap(img)
    assert res.left_edge_x == pytest.approx(truth.edges_px[1], abs=1.0)
    assert res.right_edge_x == pytest.approx(truth.edges_px[2], abs=1.0)


@pytest.mark.parametrize("gap_mm", [8.0, 20.0, 35.0])
def test_cylinder_mm_centred(gap_mm):
    rep, truth = measure(PerspectiveSpec(gap_mm=gap_mm))
    assert rep.ok, rep.reason
    assert rep.gap_mm == pytest.approx(truth.gap_mm, abs=0.4)


def test_cylinder_mm_is_stable_while_panning():
    """The orthographic renderer drifted ~3 mm across a pan; real perspective must not."""
    errs, naive = [], []
    for pan in np.linspace(-45, 45, 7):
        rep, truth = measure(PerspectiveSpec(gap_mm=20.0, pan_mm=float(pan), seed=int(pan) % 7))
        assert rep.ok, rep.reason
        errs.append(rep.gap_mm - truth.gap_mm)
        naive.append(measure(PerspectiveSpec(gap_mm=20.0, pan_mm=float(pan)), mode="pipe_od")[0].gap_mm
                     - truth.gap_mm)
    assert max(map(abs, errs)) < 0.5
    assert max(errs) - min(errs) < 0.5
    assert max(map(abs, errs)) < max(map(abs, naive))


def test_pan_with_far_pipe_cut_off_uses_one_pipe_model():
    """At 20 cm a 35 mm pan pushes the right pipe's outer edge out of frame."""
    rep, truth = measure(PerspectiveSpec(gap_mm=20.0, axis_depth_mm=200.0, pan_mm=35.0))
    assert rep.method == "cylinder_1"
    assert rep.gap_mm == pytest.approx(truth.gap_mm, abs=0.3)


def test_pipes_at_different_depths():
    rep, truth = measure(PerspectiveSpec(gap_mm=20.0, depth_step_mm=40.0))
    assert rep.gap_mm == pytest.approx(truth.gap_mm, abs=0.6)
    assert rep.right_depth_mm - rep.left_depth_mm == pytest.approx(40.0, abs=5.0)


def test_rolled_camera():
    rep, truth = measure(PerspectiveSpec(gap_mm=20.0, roll_deg=6.0))
    assert rep.tilt_deg == pytest.approx(6.0, abs=0.5)
    assert rep.gap_mm == pytest.approx(truth.gap_mm, abs=0.5)


def test_mixed_pipe_sizes():
    rep, truth = measure(PerspectiveSpec(gap_mm=15.0, od_mm=(48.3, 60.3)))
    assert rep.gap_mm == pytest.approx(truth.gap_mm, abs=0.5)
