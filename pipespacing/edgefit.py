"""
Sub-pixel edge position by fitting a physical edge model.

Why: the gradient peak is only at the true edge when the edge is
symmetric. A round pipe isn't. Brightness jumps at the rim and then keeps
rising steeply, roughly like sqrt(distance) for a flash-lit cylinder
(Lambert's cosine near grazing). Blur pulls the gradient peak toward that
rise, so every edge reads ~0.3-0.5 px inside its pipe.

Model, across the edge (d = distance into the pipe, edge at d = x0):

    I(d) = blur_sigma( bg * [d < x0] + (rim + k * sqrt(d - x0)) * [d >= x0] )

With x0 and sigma fixed, I is linear in (bg, rim, k), so each candidate
needs only a 3x3 least-squares solve. A coarse (sigma, x0) grid, then a
golden-section search on sigma with x0 re-optimised, gives the edge. k = 0 is a flat step, so
flat-shaded edges are fitted correctly too.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import numpy as np

_STEP = 0.05                          # fine grid for the blurred basis tables, px (curves are smooth)
_HALF = 16.0                          # table half-width, px
_SIGMAS = (0.6, 1.0, 1.6, 2.5, 3.5)  # coarse basin only; refined continuously below
_X0_RANGE = 2.5                       # search the edge within +/- this of the start line, px
_COARSE = 0.15                        # coarse x0 step, px (then a 0.005 px fine pass)


@lru_cache(maxsize=1024)
def _tables(sigma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blurred basis functions (outside, inside, sqrt ramp) on a fine grid of u = d - x0."""
    u = np.arange(-_HALF, _HALF + _STEP / 2, _STEP)
    inside = (u >= 0).astype(np.float64)
    ramp = np.sqrt(np.clip(u, 0, None))
    # Optical blur (Gaussian) followed by pixel-area integration (1 px box).
    g = np.arange(-4 * sigma, 4 * sigma + _STEP / 2, _STEP)
    kern = np.exp(-0.5 * (g / sigma) ** 2)
    kern = np.convolve(kern, np.ones(int(round(1 / _STEP))), mode="full")
    kern /= kern.sum()
    blur = lambda f: np.convolve(np.pad(f, len(kern), mode="edge"), kern, mode="same")[len(kern):-len(kern)]
    b_in, b_ramp = blur(inside), blur(ramp)
    return u, 1.0 - b_in, b_in, b_ramp


def _fit_at(d: np.ndarray, I: np.ndarray, sigma: float, x0s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Residual sum of squares for each candidate x0, at one sigma. Returns (rss, coeffs)."""
    u, _, b_in, b_ramp = _tables(sigma)
    U = d[None, :] - x0s[:, None]                                  # (n_x0, N)
    p_in = np.interp(U, u, b_in)
    A = np.stack([1.0 - p_in, p_in, np.interp(U, u, b_ramp)], axis=-1)  # (n_x0, N, 3)
    At = A.transpose(0, 2, 1)
    AtA = At @ A + 1e-9 * np.eye(3)
    Atb = At @ I                                                   # (n_x0, 3)
    coef = np.linalg.solve(AtA, Atb[..., None])[..., 0]
    # ||I - A c||^2 = I.I - c.Atb at the least-squares optimum
    rss = I @ I - np.sum(coef * Atb, axis=1)
    return rss, coef


def fit_edge(d: np.ndarray, I: np.ndarray) -> Optional[Tuple[float, float]]:
    """
    Fit the edge model to samples (distance into the pipe, intensity).
    Returns (x0, sigma), or None if the best edge sits at the search limit
    or the fit has no contrast.

    Edge position and blur are correlated: a wrong sigma shifts x0 by up to
    ~0.4 px. So sigma isn't left on a grid. A coarse grid finds the basin,
    then a golden-section search on log(sigma) re-optimises x0 at each step.
    """
    if len(d) < 20:
        return None
    coarse = np.arange(-_X0_RANGE, _X0_RANGE + 1e-9, _COARSE)
    best = (np.inf, 0.0, 1.0)
    for s in _SIGMAS:
        rss, _ = _fit_at(d, I, s, coarse)
        k = int(np.argmin(rss))
        if rss[k] < best[0]:
            best = (rss[k], coarse[k], s)
    _, x0, s0 = best

    local = np.arange(x0 - 0.5, x0 + 0.5 + 1e-9, 0.05)   # wide: wrong sigma shifts x0 ~0.4 px

    def at(log_s: float) -> Tuple[float, float]:
        rss, _ = _fit_at(d, I, round(float(np.exp(log_s)), 3), local)
        k = int(np.argmin(rss))
        return float(rss[k]), float(local[k])

    g = (5 ** 0.5 - 1) / 2
    a, b = np.log(s0 / 1.8), np.log(s0 * 1.8)
    c, e = b - g * (b - a), a + g * (b - a)
    fc, fe = at(c)[0], at(e)[0]
    for _ in range(9):
        if fc < fe:
            b, e, fe = e, c, fc
            c = b - g * (b - a)
            fc = at(c)[0]
        else:
            a, c, fc = c, e, fe
            e = a + g * (b - a)
            fe = at(e)[0]
    sigma = round(float(np.exp((a + b) / 2)), 3)
    _, x0 = at(np.log(sigma))
    fine = np.arange(x0 - 0.025, x0 + 0.025 + 1e-9, 0.002)
    rss, coef = _fit_at(d, I, sigma, fine)
    k = int(np.argmin(rss))
    x0 = float(fine[k])
    bg, rim, _ = coef[k]
    if abs(x0) >= _X0_RANGE - 0.05 or abs(rim - bg) < 2.0:
        return None
    return x0, sigma


def edge_samples(gray: np.ndarray, line: Tuple[float, float], ys: np.ndarray, cos_t: float,
                 pipe_side: int, out_px: float, in_px: float, max_rows: int = 16
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pixels around an edge line ``x = a*y + b``: (perpendicular distance
    into the pipe, intensity). ``pipe_side`` is +1 if the pipe is to the
    right of the edge.
    """
    a, b = line
    h, w = gray.shape
    rows = ys[:: max(1, len(ys) // max_rows)].astype(int)
    ds, vals = [], []
    for y in rows:
        xe = a * y + b
        lo = int(np.floor(xe - (out_px if pipe_side > 0 else in_px) / cos_t))
        hi = int(np.ceil(xe + (in_px if pipe_side > 0 else out_px) / cos_t))
        lo, hi = max(0, lo), min(w - 1, hi)
        xs = np.arange(lo, hi + 1)
        ds.append((xs - xe) * cos_t * pipe_side)
        vals.append(gray[y, lo:hi + 1].astype(np.float64))
    if not ds:
        return np.empty(0), np.empty(0)
    return np.concatenate(ds), np.concatenate(vals)


def edge_shift(gray: np.ndarray, line: Tuple[float, float], ys: np.ndarray, cos_t: float,
               pipe_side: int, out_px: float, in_px: float) -> float:
    """
    How far (in image x, at any row) to move the edge line so it sits on
    the fitted edge. 0.0 when the fit is not trustworthy.
    """
    d, I = edge_samples(gray, line, ys, cos_t, pipe_side, out_px, in_px)
    fit = fit_edge(d, I)
    if fit is None:
        return 0.0
    return fit[0] * pipe_side / cos_t
