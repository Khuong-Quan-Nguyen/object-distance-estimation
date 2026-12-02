"""
Close-range gap measurement between two parallel pipes.

The camera looks at two roughly vertical pipes with the gap near the image
centre. The steps:

1. **Coarse edges.** CLAHE + blur, then Canny, then probabilistic Hough.
   Keep near-vertical segments and cluster them into edge lines.
2. **Pick the gap.** The gap's edges are the closest edge line on each
   side of the image centre. The next lines outward, if any, are the
   pipes' outer edges.
3. **Sub-pixel refinement.** On many horizontal scanlines, find the
   strongest horizontal-gradient peak near each predicted edge, then refine
   it with a parabola fit. A straight line is fitted through each edge's
   points, and that gives the tilt.
3b. **Edge-model fit** (``edge_model="fit"``, default). Gradient peaks sit
   ~0.5 px inside a round pipe because its brightness keeps rising past
   the rim. Each edge line is shifted onto the best fit of a physical edge
   profile (see ``edgefit``). Bias drops to <= ~0.15 px.
4. **Gap.** Per scanline ``(x_right - x_left) * cos(tilt)``, which is the
   width perpendicular to the pipes. Outlier rows are dropped (median ± 3 MAD)
   and the result is reported as median and spread.

Everything is in pixels. Converting to millimetres is a separate step.

With ``edge_model="peak"`` (faster, used to score video frames) shaded
pipes read the gap ~0.4-0.7 px wide; flat-shaded edges are exact either way.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .edgefit import edge_shift


@dataclass
class GapConfig:
    clahe_clip: float = 2.0
    blur_sigma: float = 1.5             # smoothing before Canny (edge detection)
    refine_sigma: float = 1.5           # smoothing before the sub-pixel gradient
    canny_high_frac: float = 0.5        # Canny high = this x the 99.5th-pct gradient
    canny_low_ratio: float = 0.4        # Canny low = this x high
    canny_high_min: float = 30.0        # floor, so pure noise gives no edges
    max_tilt_deg: float = 15.0          # segments further from vertical are ignored
    min_line_frac: float = 0.3          # Hough min segment length, fraction of image height
    merge_px: float = 4.0               # Hough segments closer than this are one edge
    n_scanlines: int = 80
    scan_y: Tuple[float, float] = (0.1, 0.9)   # scanline band, fraction of height
    search_px: float = 6.0              # refinement window around the predicted edge
    min_edge_strength: float = 4.0      # grey levels per pixel at the edge
    min_valid_rows: int = 10
    min_gap_px: float = 2.0
    # Is the gap darker (True) or brighter (False) than the pipes? None = unknown,
    # then the gap is simply the nearest edge on each side of centre. With a hint,
    # the matching edge pair closest to centre is used, so a pipe crossing the
    # centre is not mistaken for the gap.
    gap_darker: Optional[bool] = None
    edge_model: str = "fit"             # "fit" (unbiased on round pipes) | "peak" (fast)
    fit_in_px: float = 10.0             # edge-fit window into the pipe
    fit_out_px: float = 8.0             # edge-fit window away from the pipe


@dataclass
class EdgeLine:
    """A near-vertical edge: ``x = x_mid + slope * (y - y_mid)``."""
    x_mid: float
    slope: float
    support: float           # total Hough segment length behind it
    polarity: int = 0        # sign of d(intensity)/dx across the edge

    def x_at(self, y: np.ndarray | float, y_mid: float) -> np.ndarray | float:
        return self.x_mid + self.slope * (np.asarray(y) - y_mid)


@dataclass
class GapResult:
    ok: bool
    reason: str = ""
    gap_px: Optional[float] = None
    gap_std_px: Optional[float] = None
    n_scanlines: int = 0
    tilt_deg: Optional[float] = None
    left_edge_x: Optional[float] = None      # at the middle row
    right_edge_x: Optional[float] = None
    left_pipe_px: Optional[float] = None     # pipe widths, when outer edges are visible
    right_pipe_px: Optional[float] = None
    left_outer_x: Optional[float] = None     # outer pipe edges at the middle row
    right_outer_x: Optional[float] = None
    edge_strength: Optional[float] = None    # mean gradient at the gap edges
    rows: List[Tuple[float, float, float]] = field(default_factory=list)  # (y, x_left, x_right)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("rows")
        return d


# --- helpers -----------------------------------------------------------------

def to_gray(image) -> np.ndarray:
    """Accept a PIL image, an RGB/RGBA array or a grayscale array and return uint8 grayscale."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        code = cv2.COLOR_RGBA2GRAY if arr.shape[2] == 4 else cv2.COLOR_RGB2GRAY
        arr = cv2.cvtColor(arr, code)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _detection_image(gray: np.ndarray, cfg: GapConfig) -> np.ndarray:
    img = gray
    if cfg.clahe_clip > 0:
        img = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8)).apply(img)
    return cv2.GaussianBlur(img, (0, 0), cfg.blur_sigma)


def _gradient_x(gray: np.ndarray, cfg: GapConfig) -> np.ndarray:
    """Horizontal derivative in grey levels per pixel, on a lightly smoothed image."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), cfg.refine_sigma)
    return cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0


def _canny_thresholds(det: np.ndarray, cfg: GapConfig) -> Tuple[float, float]:
    """Thresholds from the image's own strongest gradients (Canny's L1 Sobel scale)."""
    gx = cv2.Sobel(det, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(det, cv2.CV_32F, 0, 1, ksize=3)
    strong = float(np.percentile(np.abs(gx) + np.abs(gy), 99.5))
    high = max(cfg.canny_high_min, cfg.canny_high_frac * strong)
    return high, cfg.canny_low_ratio * high


def find_edge_lines(gray: np.ndarray, cfg: GapConfig) -> List[EdgeLine]:
    """Near-vertical edge lines from Canny + Hough, merged and sorted left to right."""
    h, _ = gray.shape
    y_mid = (h - 1) / 2
    det = _detection_image(gray, cfg)
    high, low = _canny_thresholds(det, cfg)
    edges = cv2.Canny(det, low, high)
    min_len = cfg.min_line_frac * h
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=int(min_len * 0.5),
                           minLineLength=min_len, maxLineGap=15)
    if segs is None:
        return []

    cands = []
    max_slope = math.tan(math.radians(cfg.max_tilt_deg))
    # OpenCV 4 returns (N, 1, 4), OpenCV 5 returns (N, 4).
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(float):
        if y1 == y2:
            continue
        slope = (x2 - x1) / (y2 - y1)
        if abs(slope) > max_slope:
            continue
        x_mid = x1 + slope * (y_mid - y1)
        cands.append((x_mid, slope, math.hypot(x2 - x1, y2 - y1)))
    cands.sort()

    lines: List[EdgeLine] = []
    for x_mid, slope, length in cands:
        if lines and x_mid - lines[-1].x_mid <= cfg.merge_px:
            ln = lines[-1]
            w = ln.support + length
            ln.x_mid = (ln.x_mid * ln.support + x_mid * length) / w
            ln.slope = (ln.slope * ln.support + slope * length) / w
            ln.support = w
        else:
            lines.append(EdgeLine(x_mid, slope, length))
    return lines


def _refine_edge(gx: np.ndarray, line: EdgeLine, ys: np.ndarray, y_mid: float,
                 window: float, cfg: GapConfig) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Sub-pixel edge x on each scanline (NaN where too weak), plus gradient
    magnitudes. Polarity is decided once per edge, by the sign of the summed
    gradient, so noise can't flip it row to row.
    """
    w = gx.shape[1]
    r = max(1, int(round(window)))
    xs = np.full(len(ys), np.nan)
    mags = np.full(len(ys), np.nan)

    xp = np.clip(np.rint(line.x_at(ys, y_mid)).astype(int), 0, w - 1)
    rows = ys.astype(int)
    polarity = _line_polarity(gx, line, ys, y_mid)

    for i, (y, x0) in enumerate(zip(rows, xp)):
        lo, hi = max(1, x0 - r), min(w - 2, x0 + r)
        if hi <= lo:
            continue
        seg = polarity * gx[y, lo:hi + 1]
        k = int(np.argmax(seg))
        peak = seg[k]
        if peak < cfg.min_edge_strength:
            continue
        xi = lo + k
        a, b, c = polarity * gx[y, xi - 1], peak, polarity * gx[y, xi + 1]
        denom = a - 2 * b + c
        offset = 0.5 * (a - c) / denom if denom < 0 else 0.0
        xs[i] = xi + float(np.clip(offset, -0.5, 0.5))
        mags[i] = peak
    return xs, mags, polarity


def _line_polarity(gx: np.ndarray, line: EdgeLine, ys: np.ndarray, y_mid: float) -> int:
    """+1 if intensity rises left-to-right across the edge, else -1."""
    xp = np.clip(np.rint(line.x_at(ys, y_mid)).astype(int), 0, gx.shape[1] - 1)
    return 1 if gx[ys.astype(int), xp].sum() >= 0 else -1


def _pick_gap_edges(lines: Sequence[EdgeLine], gx: np.ndarray, ys: np.ndarray, y_mid: float,
                    cx: float, gap_darker: Optional[bool]) -> Optional[Tuple[int, int]]:
    """Indices of the (left, right) gap edges, or None."""
    if gap_darker is None:
        left = [i for i, ln in enumerate(lines) if ln.x_mid < cx]
        right = [i for i, ln in enumerate(lines) if ln.x_mid > cx]
        if not left or not right:
            return None
        return left[-1], right[0]   # lines are sorted by x

    # Entering a dark gap, intensity falls: left edge polarity -1, right +1.
    want = -1 if gap_darker else 1
    pol = [_line_polarity(gx, ln, ys, y_mid) for ln in lines]
    pairs = [(i, i + 1) for i in range(len(lines) - 1)
             if pol[i] == want and pol[i + 1] == -want]
    if not pairs:
        return None
    return min(pairs, key=lambda p: abs((lines[p[0]].x_mid + lines[p[1]].x_mid) / 2 - cx))


def _fit_line(ys: np.ndarray, xs: np.ndarray) -> Optional[Tuple[float, float]]:
    """Least-squares x = a*y + b over the non-NaN points, with one outlier pass."""
    m = ~np.isnan(xs)
    if m.sum() < 3:
        return None
    a, b = np.polyfit(ys[m], xs[m], 1)
    resid = np.abs(xs - (a * ys + b))
    keep = m & (resid <= max(1.0, 3 * np.nanmedian(resid[m])))
    if keep.sum() >= 3:
        a, b = np.polyfit(ys[keep], xs[keep], 1)
    return float(a), float(b)


def _robust(values: np.ndarray) -> np.ndarray:
    """Drop values further than 3 MAD from the median."""
    med = np.median(values)
    mad = np.median(np.abs(values - med)) * 1.4826
    if mad == 0:
        return values
    return values[np.abs(values - med) <= 3 * mad]


# --- main entry ------------------------------------------------------------

def measure_gap(image, cfg: GapConfig | None = None, center_x: float | None = None) -> GapResult:
    """
    Measure the gap between the two pipes either side of ``center_x``
    (default: image centre). Returns pixels. ``ok`` is False with a reason
    when no reliable pair of edges is found.
    """
    cfg = cfg or GapConfig()
    gray = to_gray(image)
    h, w = gray.shape
    y_mid = (h - 1) / 2
    cx = (w - 1) / 2 if center_x is None else center_x

    lines = find_edge_lines(gray, cfg)
    gx = _gradient_x(gray, cfg)
    ys = np.linspace(cfg.scan_y[0] * (h - 1), cfg.scan_y[1] * (h - 1), cfg.n_scanlines)

    pair = _pick_gap_edges(lines, gx, ys, y_mid, cx, cfg.gap_darker)
    if pair is None:
        return GapResult(False, f"no gap edge pair around centre ({len(lines)} edge lines)")
    left_i, right_i = pair
    approx_gap = lines[right_i].x_mid - lines[left_i].x_mid
    window = min(cfg.search_px, max(1.0, approx_gap / 3))

    xl, ml, pl = _refine_edge(gx, lines[left_i], ys, y_mid, window, cfg)
    xr, mr, pr = _refine_edge(gx, lines[right_i], ys, y_mid, window, cfg)
    if pl == pr:
        return GapResult(False, "gap edges have the same polarity (not a gap between two pipes)")

    fl, fr = _fit_line(ys, xl), _fit_line(ys, xr)
    if fl is None or fr is None:
        return GapResult(False, "edges too weak to refine")
    slope = (fl[0] + fr[0]) / 2
    cos_t = math.cos(math.atan(slope))

    if cfg.edge_model == "fit":
        # Gap side of each inner edge is bounded by half the gap.
        half_gap = ((fr[0] - fl[0]) * y_mid + fr[1] - fl[1]) * cos_t / 2
        out_px = max(1.5, min(cfg.fit_out_px, half_gap - 1.0))
        sl = edge_shift(gray, fl, ys, cos_t, -1, out_px, cfg.fit_in_px)
        sr = edge_shift(gray, fr, ys, cos_t, +1, out_px, cfg.fit_in_px)
        xl, xr = xl + sl, xr + sr
        fl, fr = (fl[0], fl[1] + sl), (fr[0], fr[1] + sr)

    both = ~np.isnan(xl) & ~np.isnan(xr)
    if both.sum() < cfg.min_valid_rows:
        return GapResult(False, f"only {int(both.sum())} usable scanlines")
    gaps = _robust((xr[both] - xl[both]) * cos_t)
    gap = float(np.median(gaps))
    if gap < cfg.min_gap_px:
        return GapResult(False, f"gap {gap:.1f}px below minimum")

    res = GapResult(
        ok=True,
        gap_px=gap,
        gap_std_px=float(np.std(gaps)),
        n_scanlines=int(len(gaps)),
        tilt_deg=math.degrees(math.atan(slope)),
        left_edge_x=fl[0] * y_mid + fl[1],
        right_edge_x=fr[0] * y_mid + fr[1],
        edge_strength=float(np.nanmean(np.concatenate([ml[both], mr[both]]))),
        rows=[(float(y), float(a), float(b)) for y, a, b in zip(ys[both], xl[both], xr[both])],
    )

    # Outer edges give pipe widths: useful as a known-size scale reference.
    res.left_pipe_px, res.left_outer_x = _pipe_width(
        gray, gx, lines, range(left_i - 1, -1, -1), xl, ys, y_mid, cos_t, cfg, pr, pipe_side=+1)
    res.right_pipe_px, res.right_outer_x = _pipe_width(
        gray, gx, lines, range(right_i + 1, len(lines)), xr, ys, y_mid, cos_t, cfg, pl, pipe_side=-1)
    return res


def _line_strength(gx: np.ndarray, line: EdgeLine, ys: np.ndarray, y_mid: float, polarity: int) -> float:
    """Median signed gradient along a line (max within +/-2 px per row), in grey levels/px."""
    w = gx.shape[1]
    xp = np.rint(line.x_at(ys, y_mid)).astype(int)
    vals = [float((polarity * gx[int(y), max(0, x - 2):min(w, x + 3)]).max())
            for y, x in zip(ys, xp) if 0 <= x < w]
    return float(np.median(vals)) if vals else 0.0


def _pipe_width(gray: np.ndarray, gx: np.ndarray, lines: Sequence[EdgeLine], candidates: Sequence[int],
                inner_xs: np.ndarray, ys: np.ndarray, y_mid: float, cos_t: float, cfg: GapConfig,
                expected_polarity: int, pipe_side: int) -> Tuple[Optional[float], Optional[float]]:
    """
    (width, outer edge x at the middle row) between a gap edge and the same
    pipe's outer edge, or (None, None) if that edge is not in view.
    ``candidates`` are the edge lines beyond the gap edge on that side.
    Shading, highlights and noise can add weak lines inside a pipe, so the
    outer edge is the *strongest* line with the right polarity, not the nearest.
    ``pipe_side`` is +1 when the pipe lies to the right of the outer edge.
    """
    scored = [(i, _line_strength(gx, lines[i], ys, y_mid, expected_polarity)) for i in candidates]
    scored = [(i, st) for i, st in scored if st >= cfg.min_edge_strength]
    if not scored:
        return None, None
    outer_i = max(scored, key=lambda t: t[1])[0]
    xo, _, po = _refine_edge(gx, lines[outer_i], ys, y_mid, cfg.search_px, cfg)
    if po != expected_polarity:
        return None, None
    m = ~np.isnan(xo) & ~np.isnan(inner_xs)
    fit = _fit_line(ys, xo)
    if m.sum() < cfg.min_valid_rows or fit is None:
        return None, None
    if cfg.edge_model == "fit":
        shift = edge_shift(gray, fit, ys, cos_t, pipe_side, cfg.fit_out_px, cfg.fit_in_px)
        xo, fit = xo + shift, (fit[0], fit[1] + shift)
    width = float(np.median(_robust(np.abs(inner_xs[m] - xo[m]) * cos_t)))
    return width, fit[0] * y_mid + fit[1]
