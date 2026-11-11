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


# --- Perspective-correct renderer ---------------------------------------------
#
# Two vertical cylinders in front of a pinhole camera (X right, Y down, Z
# forward, mm). Each sub-pixel ray is intersected with the cylinders in the
# XZ plane (vertical cylinders make that a 2D circle test) and shaded with a
# flash at the camera: ambient + diffuse * (normal . view). Rims therefore fade
# toward the ambient level, as real flash-lit pipes do.


@dataclass
class PerspectiveSpec:
    width: int = 640
    height: int = 480
    focal_px: float = 700.0
    od_mm: Tuple[float, float] = (60.3, 60.3)   # left, right
    gap_mm: float = 20.0                        # surface to surface
    axis_depth_mm: float = 260.0                # camera to the left pipe's axis
    depth_step_mm: float = 0.0                  # right axis is this much deeper
    pan_mm: float = 0.0                         # gap centre sits this far right of the optical axis
    roll_deg: float = 0.0                       # camera roll -> pipes tilt in the image
    background: float = 30.0
    ambient: float = 75.0
    diffuse: float = 150.0
    blur_sigma: float = 0.8
    noise_sigma: float = 2.5
    seed: int = 0


@dataclass
class PerspectiveTruth:
    gap_mm: float
    axes_mm: Tuple[Tuple[float, float], Tuple[float, float]]   # (X, Z) of left, right axis
    edges_px: Tuple[float, float, float, float]                # outer L, inner L, inner R, outer R (unrolled, middle row)
    focal_px: float


def tangent_edges_px(axis_x: float, axis_z: float, radius: float, focal_px: float, cx: float):
    """Image x of a vertical cylinder's two silhouette edges (exact pinhole projection)."""
    d = math.hypot(axis_x, axis_z)
    mid, half = math.atan2(axis_x, axis_z), math.asin(radius / d)
    return tuple(cx + focal_px * math.tan(a) for a in (mid - half, mid + half))


def _axes(spec: PerspectiveSpec):
    r1, r2 = spec.od_mm[0] / 2, spec.od_mm[1] / 2
    sep = spec.gap_mm + r1 + r2                          # axis-to-axis distance
    dz = spec.depth_step_mm
    if abs(dz) >= sep:
        raise ValueError("depth step larger than the axis separation")
    dx = math.sqrt(sep ** 2 - dz ** 2)
    # The gap's midpoint lies r1 + gap/2 along the axis-to-axis line; put it at X = pan_mm.
    ax = spec.pan_mm - (r1 + spec.gap_mm / 2) * dx / sep
    left = (ax, spec.axis_depth_mm)
    right = (ax + dx, spec.axis_depth_mm + dz)
    return left, right, (r1, r2)


def render_perspective(spec: PerspectiveSpec) -> Tuple[np.ndarray, PerspectiveTruth]:
    """Render a grayscale uint8 image of two 3D pipes and return it with the ground truth."""
    s = SUPERSAMPLE
    cx, cy = (spec.width - 1) / 2, (spec.height - 1) / 2
    xs = (np.arange(spec.width * s) + 0.5) / s - 0.5
    ys = (np.arange(spec.height * s) + 0.5) / s - 0.5
    X, Y = np.meshgrid(xs, ys)
    r = math.radians(spec.roll_deg)
    # Un-roll: sample the upright scene. A vertical scene line then appears with dx/dy = tan(roll).
    xu = cx + (X - cx) * math.cos(r) - (Y - cy) * math.sin(r)

    # Ray direction in the XZ plane, normalised.
    sx = (xu - cx) / spec.focal_px
    norm = np.sqrt(sx * sx + 1.0)
    dx, dz = sx / norm, 1.0 / norm

    left, right, radii = _axes(spec)
    img = np.full(X.shape, spec.background, dtype=np.float64)
    best_t = np.full(X.shape, np.inf)
    for (ax, az), rad in zip((left, right), radii):
        b = dx * ax + dz * az                 # projection of the axis on the ray
        disc = b * b - (ax * ax + az * az - rad * rad)
        hit = disc >= 0
        t = np.where(hit, b - np.sqrt(np.where(hit, disc, 0)), np.inf)
        closer = hit & (t < best_t)
        # Surface normal at the hit, and its cosine with the direction back to the camera.
        nx = (t * dx - ax) / rad
        nz = (t * dz - az) / rad
        cos_v = np.clip(-(nx * dx + nz * dz), 0, 1)
        img = np.where(closer, spec.ambient + spec.diffuse * cos_v, img)
        best_t = np.where(closer, t, best_t)

    img = img.reshape(spec.height, s, spec.width, s).mean(axis=(1, 3))
    if spec.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), spec.blur_sigma)
    if spec.noise_sigma > 0:
        img = img + np.random.default_rng(spec.seed).normal(0, spec.noise_sigma, img.shape)
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)

    lo, li = tangent_edges_px(*left, radii[0], spec.focal_px, cx)
    ri, ro = tangent_edges_px(*right, radii[1], spec.focal_px, cx)
    truth = PerspectiveTruth(
        gap_mm=math.dist(left, right) - radii[0] - radii[1],
        axes_mm=(left, right),
        edges_px=(lo, li, ri, ro),
        focal_px=spec.focal_px,
    )
    return out, truth
