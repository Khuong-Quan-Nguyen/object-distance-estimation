"""Gap measurement on synthetic two-pipe images with a known ground truth."""

import numpy as np
import pytest

from pipespacing.gap import GapConfig, measure_gap
from pipespacing.synth import SynthSpec, render_pipe_pair


@pytest.mark.parametrize("gap_px", [15.0, 40.0, 90.0])
def test_clean_gap_within_one_pixel(gap_px):
    img, truth = render_pipe_pair(SynthSpec(gap_px=gap_px, noise_sigma=0, blur_sigma=0.8))
    res = measure_gap(img)
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("gap_px", [20.0, 55.3])
def test_noisy_blurry_uneven_light(gap_px, seed):
    spec = SynthSpec(gap_px=gap_px, noise_sigma=8, blur_sigma=2.0, light_gradient=0.5, seed=seed)
    img, truth = render_pipe_pair(spec)
    res = measure_gap(img)
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=2.0)


@pytest.mark.parametrize("tilt_deg", [-6.0, 4.0])
def test_tilted_pipes_report_perpendicular_gap(tilt_deg):
    img, truth = render_pipe_pair(SynthSpec(gap_px=45.0, tilt_deg=tilt_deg, noise_sigma=4, seed=3))
    res = measure_gap(img)
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=2.0)
    assert res.tilt_deg == pytest.approx(tilt_deg, abs=1.0)


def test_pipe_widths_when_both_outer_edges_visible():
    img, truth = render_pipe_pair(SynthSpec(gap_px=30.0, pipe_width_px=(120.0, 160.0), noise_sigma=3))
    res = measure_gap(img)
    assert res.ok, res.reason
    assert res.left_pipe_px == pytest.approx(truth.left_pipe_px, abs=2.0)
    assert res.right_pipe_px == pytest.approx(truth.right_pipe_px, abs=2.0)


def test_light_pipes_on_bright_background():
    """Polarity flips (pipe darker than background) must not matter."""
    img, truth = render_pipe_pair(SynthSpec(gap_px=35.0, background=210, pipe_level=(60, 120), noise_sigma=5))
    res = measure_gap(img)
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=2.0)


def test_low_contrast_heavy_blur_still_detected():
    """Regression: a fixed Canny floor used to miss soft, low-contrast edges."""
    img, truth = render_pipe_pair(SynthSpec(gap_px=40.0, blur_sigma=3.0, noise_sigma=0, pipe_level=(100, 100)))
    res = measure_gap(img)
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=1.0)


def test_off_centre_gap_found_with_darkness_hint():
    """When a pipe (not the gap) sits at the centre, the hint picks the real gap."""
    img, truth = render_pipe_pair(SynthSpec(gap_px=30.0, gap_offset_px=-100.0, noise_sigma=3))
    res = measure_gap(img, GapConfig(gap_darker=True))
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=1.5)
    assert (res.left_edge_x + res.right_edge_x) / 2 == pytest.approx(319.5 - 100.0, abs=1.5)

    # Without the hint, the nearest-edges rule measures the right pipe instead.
    naive = measure_gap(img)
    assert naive.gap_px == pytest.approx(110.0, abs=2.0)


def test_darkness_hint_on_bright_gap():
    img, truth = render_pipe_pair(
        SynthSpec(gap_px=30.0, gap_offset_px=90.0, background=210, pipe_level=(60, 120), noise_sigma=3))
    res = measure_gap(img, GapConfig(gap_darker=False))
    assert res.ok, res.reason
    assert res.gap_px == pytest.approx(truth.gap_px, abs=1.5)


def test_no_pipes_is_not_ok():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(100, 6, (400, 640)), 0, 255).astype(np.uint8)
    res = measure_gap(img)
    assert not res.ok
    assert res.gap_px is None


def test_scanline_spread_is_small_on_clean_image():
    img, _ = render_pipe_pair(SynthSpec(gap_px=40.0, noise_sigma=2))
    res = measure_gap(img, GapConfig(n_scanlines=60))
    assert res.ok
    assert res.n_scanlines >= 40
    assert res.gap_std_px < 1.0
