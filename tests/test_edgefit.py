"""Edge-model fit removes the shading bias of gradient-peak edges."""

import pytest

from pipespacing.gap import GapConfig, measure_gap
from pipespacing.synth import PerspectiveSpec, SynthSpec, render_perspective, render_pipe_pair


@pytest.mark.parametrize("blur", [0.8, 1.5, 2.0, 3.0])
def test_fit_removes_shading_bias(blur):
    img, truth = render_pipe_pair(SynthSpec(gap_px=40.0, blur_sigma=blur, noise_sigma=0))
    peak = measure_gap(img, GapConfig(edge_model="peak")).gap_px - truth.gap_px
    fit = measure_gap(img).gap_px - truth.gap_px
    assert abs(fit) < 0.2
    assert abs(fit) < abs(peak)


def test_flat_shaded_edges_not_moved():
    img, truth = render_pipe_pair(SynthSpec(gap_px=40.0, pipe_level=(120, 120), noise_sigma=0, blur_sigma=1.5))
    assert measure_gap(img).gap_px == pytest.approx(truth.gap_px, abs=0.1)


def test_all_four_edges_unbiased_under_perspective():
    img, truth = render_perspective(PerspectiveSpec(noise_sigma=3, blur_sigma=1.2))
    res = measure_gap(img)
    measured = (res.left_outer_x, res.left_edge_x, res.right_edge_x, res.right_outer_x)
    for got, want in zip(measured, truth.edges_px):
        assert got == pytest.approx(want, abs=0.2)
