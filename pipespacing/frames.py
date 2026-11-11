"""
Pick the frames of a video that are best for measuring the gap.

Each frame gets a single score in [0, 1], a weighted sum of simple,
explainable checks:

* **sharpness**: edge acuity at the gap edges, peak gradient / brightness
  step (~1 / (2.5 sigma) for a blurred step). Unlike Laplacian variance it
  ignores contrast and is not fooled by noise.
* **noise**: Immerkaer's fast noise estimate (sigma in grey levels)
* **exposure**: share of clipped pixels (crushed shadows or blown highlights)
* **edge**: gradient strength at the two gap edges
* **centring**: how close the gap is to the image centre
* **consistency**: spread of the gap across scanlines (low = straight, clean edges)
* **coverage**: share of scanlines where both edges were found

A frame where no gap can be measured scores 0. The video's gap is the
median over the top-K frames, which is steadier than any single frame.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from .gap import GapConfig, GapResult, measure_gap, to_gray

DEFAULT_WEIGHTS = {
    "sharpness": 0.20,
    "noise": 0.10,
    "exposure": 0.15,
    "edge": 0.15,
    "centring": 0.20,
    "consistency": 0.10,
    "coverage": 0.10,
}


@dataclass
class FrameConfig:
    gap: GapConfig = field(default_factory=GapConfig)
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    acuity_full: float = 0.25    # edge acuity (1/px) that scores 1
    noise_max: float = 25.0      # noise sigma (grey levels) that scores 0
    edge_half: float = 8.0       # edge gradient (grey/px) that scores 0.5
    clip_max: float = 0.15       # share of clipped pixels that scores 0
    centre_max: float = 0.25     # gap offset (fraction of width) that scores 0


@dataclass
class FrameScore:
    index: int
    score: float
    ok: bool
    reason: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    gap: Optional[GapResult] = None
    image: Optional[np.ndarray] = field(default=None, repr=False)   # kept for the best frames only

    def to_dict(self) -> dict:
        return {
            "index": self.index, "score": round(self.score, 4), "ok": self.ok, "reason": self.reason,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "gap_px": self.gap.gap_px if self.gap else None,
        }


@dataclass
class Selection:
    best: List[FrameScore]
    worst: List[FrameScore]
    n_scored: int
    gap_px: Optional[float]        # median over the best frames
    gap_spread_px: Optional[float]  # max - min over the best frames
    all: List[FrameScore] = field(default_factory=list)  # every frame, in input order


def _saturate(x: float, half: float) -> float:
    """0 at 0, 0.5 at ``half``, approaching 1."""
    return x / (x + half) if x > 0 else 0.0


def noise_sigma(gray: np.ndarray) -> float:
    """
    Immerkaer (1996) fast noise estimate. The kernel is the difference of two
    Laplacians, so it cancels smooth image structure and leaves mostly noise.
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    h, w = gray.shape
    resp = np.abs(cv2.filter2D(gray.astype(np.float64), -1, k))[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * resp.sum() / (6 * (w - 2) * (h - 2)))


def edge_acuity(gray: np.ndarray, res: GapResult, cfg: GapConfig, max_rows: int = 20) -> float:
    """
    Median of peak-gradient / brightness-step at the gap edges, in 1/px.
    A step blurred by sigma gives about 1 / (2.5 * sigma).
    """
    gx = np.abs(cv2.Sobel(cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0),
                          cv2.CV_32F, 1, 0, ksize=3) / 8.0)
    w = gray.shape[1]
    vals = []
    step = max(1, len(res.rows) // max_rows)
    for y, xl, xr in res.rows[::step]:
        y = int(y)
        for x in (xl, xr):
            xi = int(round(x))
            if xi - 9 < 0 or xi + 9 >= w:
                continue
            contrast = abs(float(gray[y, xi + 3:xi + 9].mean()) - float(gray[y, xi - 8:xi - 2].mean()))
            if contrast > 1.0:
                vals.append(float(gx[y, xi - 2:xi + 3].max()) / contrast)
    return float(np.median(vals)) if vals else 0.0


def image_quality(gray: np.ndarray, cfg: FrameConfig) -> Dict[str, float]:
    """Gap-independent checks: noise and exposure."""
    sigma = noise_sigma(gray)
    clipped = float(np.mean((gray <= 3) | (gray >= 252)))
    return {
        "noise": max(0.0, 1.0 - sigma / cfg.noise_max),
        "exposure": max(0.0, 1.0 - clipped / cfg.clip_max),
        "noise_sigma": sigma,
        "clipped": clipped,
    }


def score_frame(image, cfg: FrameConfig | None = None, index: int = 0) -> FrameScore:
    """Score one frame. Frames with no measurable gap score 0."""
    cfg = cfg or FrameConfig()
    gray = to_gray(image)
    m = image_quality(gray, cfg)
    res = measure_gap(gray, cfg.gap)
    if not res.ok:
        return FrameScore(index, 0.0, False, res.reason, m, res)

    w = gray.shape[1]
    offset = abs((res.left_edge_x + res.right_edge_x) / 2 - (w - 1) / 2) / w
    acuity = edge_acuity(gray, res, cfg.gap)
    m.update({
        "acuity": acuity,
        "sharpness": min(1.0, acuity / cfg.acuity_full),
        "edge": _saturate(res.edge_strength or 0.0, cfg.edge_half),
        "centring": max(0.0, 1.0 - offset / cfg.centre_max),
        "consistency": 1.0 / (1.0 + (res.gap_std_px or 0.0)),
        "coverage": res.n_scanlines / cfg.gap.n_scanlines,
    })
    total = sum(cfg.weights.values())
    score = sum(wt * m[k] for k, wt in cfg.weights.items()) / total
    return FrameScore(index, float(score), True, "", m, res)


def select_frames(frames: Iterable, top_k: int = 5, cfg: FrameConfig | None = None) -> Selection:
    """
    Score every frame and keep the top-K (to measure) and bottom-K (to inspect).
    ``frames`` yields images, or ``(index, image)`` pairs as from ``read_video``.
    """
    cfg = cfg or FrameConfig()
    scores: List[FrameScore] = []
    top: list = []   # min-heap of (score, n, image): only the current top-K images stay in memory
    for i, item in enumerate(frames):
        idx, img = item if isinstance(item, tuple) else (i, item)
        sc = score_frame(img, cfg, idx)
        scores.append(sc)
        if sc.ok:
            entry = (sc.score, len(scores), img)
            if len(top) < top_k:
                heapq.heappush(top, entry)
            elif entry[0] > top[0][0]:
                heapq.heapreplace(top, entry)
    for _, n, img in top:
        scores[n - 1].image = np.asarray(img)

    ranked = sorted(scores, key=lambda s: s.score, reverse=True)
    best = [s for s in ranked[:top_k] if s.ok]
    worst = ranked[-top_k:] if len(ranked) > top_k else []
    gaps = [s.gap.gap_px for s in best]
    return Selection(
        best=best,
        worst=worst,
        n_scored=len(scores),
        gap_px=float(np.median(gaps)) if gaps else None,
        gap_spread_px=float(max(gaps) - min(gaps)) if gaps else None,
        all=scores,
    )


def read_video(path: str | Path, stride: int = 1, max_frames: int = 0) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(frame_index, RGB array)`` for every ``stride``-th frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        i = n = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % stride == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                n += 1
                if max_frames and n >= max_frames:
                    break
            i += 1
    finally:
        cap.release()
