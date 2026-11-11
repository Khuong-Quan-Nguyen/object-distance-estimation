"""
Synthetic close-up images of two parallel pipes with a known gap.

Used as ground truth for testing the gap measurement: every edge position
is known to sub-pixel precision, so a test can assert the measured gap is
within a pixel or two of the truth.

Geometry
--------
Pipes run roughly top-to-bottom. ``tilt_deg`` is the angle of the pipe axis
from vertical, with ``dx/dy = tan(tilt)`` in image coordinates (y down).
``u`` is the signed distance perpendicular to the pipe axis, measured from
the gap centre. Gap and pipe widths are all measured along ``u``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

SUPERSAMPLE = 4


@dataclass
class SynthSpec:
    width: int = 640
    height: int = 400
    gap_px: float = 40.0
    pipe_width_px: Tuple[float, float] = (110.0, 110.0)
    tilt_deg: float = 0.0
    gap_offset_px: float = 0.0          # gap centre relative to image centre, along x
    background: float = 45.0
    pipe_level: Tuple[float, float] = (140.0, 215.0)  # (at the rim, at the crown)
    light_gradient: float = 0.0         # +/- fraction of brightness change left to right
    blur_sigma: float = 1.0
    noise_sigma: float = 3.0
    seed: int = 0


@dataclass
class SynthTruth:
    gap_px: float
    left_pipe_px: float
    right_pipe_px: float
    tilt_deg: float
    left_edge_x: float    # gap edges along x, at the centre row
    right_edge_x: float


def _pipe_profile(u: np.ndarray, lo: float, hi: float, rim: float, crown: float) -> np.ndarray:
    """Cylinder shading: brightest along the axis, darker toward the rims."""
    c, r = (lo + hi) / 2, (hi - lo) / 2
    t = np.clip((u - c) / r, -1.0, 1.0)
    return rim + (crown - rim) * np.sqrt(1.0 - t * t)


def render_pipe_pair(spec: SynthSpec) -> Tuple[np.ndarray, SynthTruth]:
    """Render a grayscale uint8 image of two pipes and return it with the ground truth."""
    s = SUPERSAMPLE
    th = math.radians(spec.tilt_deg)
    cx = (spec.width - 1) / 2 + spec.gap_offset_px
    cy = (spec.height - 1) / 2

    # Sub-sample positions in original pixel coordinates (pixel centres at integers).
    xs = (np.arange(spec.width * s) + 0.5) / s - 0.5
    ys = (np.arange(spec.height * s) + 0.5) / s - 0.5
    X, Y = np.meshgrid(xs, ys)
    u = (X - cx) * math.cos(th) - (Y - cy) * math.sin(th)

    g2 = spec.gap_px / 2
    wl, wr = spec.pipe_width_px
    rim, crown = spec.pipe_level
    img = np.full(u.shape, spec.background, dtype=np.float64)

    left = (u >= -g2 - wl) & (u < -g2)
    right = (u > g2) & (u <= g2 + wr)
    img[left] = _pipe_profile(u[left], -g2 - wl, -g2, rim, crown)
    img[right] = _pipe_profile(u[right], g2, g2 + wr, rim, crown)

    img *= 1.0 + spec.light_gradient * (X / spec.width - 0.5)

    # Area-average down to the output resolution (antialiased edges).
    img = img.reshape(spec.height, s, spec.width, s).mean(axis=(1, 3))

    if spec.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), spec.blur_sigma)
    if spec.noise_sigma > 0:
        img = img + np.random.default_rng(spec.seed).normal(0, spec.noise_sigma, img.shape)

    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    half_x = g2 / math.cos(th)
    truth = SynthTruth(
        gap_px=spec.gap_px,
        left_pipe_px=wl,
        right_pipe_px=wr,
        tilt_deg=spec.tilt_deg,
        left_edge_x=cx - half_x,
        right_edge_x=cx + half_x,
    )
    return out, truth
