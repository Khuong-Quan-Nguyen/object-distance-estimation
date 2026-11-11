"""
Gap analysis for one photo or a video, shared by ``scan_gap.py`` and the API.

    image -> measure_gap -> pick a scale -> mm -> flag if too tight -> overlay
    video -> score every frame -> best K -> mm per frame -> median

Scale choice (``mode="auto"``), most exact first:
    cylinder  OD given and all four pipe edges in view
    pipe_od   OD given and at least one pipe width in view
    distance  camera-to-pipe distance given
    fixed     mm per pixel given
    px        nothing given: pixels only

``cylinder`` needs a focal length but tolerates a guessed one: a focal error
mostly cancels in the gap. At 25 cm, a 15 % error costs ~0.9 % (vs ~2.2 %
for ``pipe_od`` with a perfect focal length); at 30 % they are about equal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .analyze import DIM, OK, WARN, _font, _label
from .frames import FrameConfig, FrameScore, select_frames
from .gap import GapConfig, GapResult, measure_gap
from .geometry import Camera
from .scale import GapMM, cylinder_gap, gap_to_mm, scale_fixed, scale_from_distance, scale_from_pipe_od

MODES = ("auto", "cylinder", "pipe_od", "distance", "fixed", "px")


@dataclass
class GapOptions:
    mode: str = "auto"
    od_mm: Optional[float] = None
    right_od_mm: Optional[float] = None      # when the two pipes differ
    mm_per_px: Optional[float] = None        # in the original image's pixels
    distance_mm: Optional[float] = None
    focal_px: Optional[float] = None         # in the original image's pixels
    hfov_deg: float = 65.0
    gap_darker: Optional[bool] = None
    min_gap_mm: Optional[float] = None
    max_side: int = 1600                     # downscale larger inputs first


@dataclass
class GapReport:
    ok: bool
    reason: str = ""
    gap_px: Optional[float] = None           # original image pixels
    gap_std_px: Optional[float] = None
    gap_mm: Optional[float] = None
    method: str = "px"
    mm_per_px: Optional[float] = None
    left_depth_mm: Optional[float] = None
    right_depth_mm: Optional[float] = None
    tilt_deg: Optional[float] = None
    flagged: bool = False
    focal_px: Optional[float] = None
    focal_source: str = ""
    note: str = ""
    # video only
    n_frames: int = 0
    best_index: Optional[int] = None
    gap_spread_mm: Optional[float] = None
    best_frames: List[dict] = field(default_factory=list)
    frames: List[dict] = field(default_factory=list)
    annotated: Optional[Image.Image] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "annotated"}
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 3)
        return d


# --- helpers -----------------------------------------------------------------

def _camera(image: Image.Image, opts: GapOptions) -> Tuple[Camera, str]:
    w, h = image.size
    if opts.focal_px:
        return Camera.from_focal_px(w, h, opts.focal_px), "given"
    cam = Camera.from_exif(image)
    if cam:
        return cam, "exif"
    return Camera.from_fov(w, h, opts.hfov_deg), f"assumed {opts.hfov_deg:g} deg HFOV"


def _shrink(image: Image.Image, cam: Camera, max_side: int) -> Tuple[Image.Image, Camera, float]:
    s = min(1.0, max_side / max(image.size))
    if s >= 1.0:
        return image, cam, 1.0
    small = image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)
    return small, Camera(cam.fx * s, cam.fy * s, cam.cx * s, cam.cy * s), s


def to_mm(res: GapResult, opts: GapOptions, cam: Camera, s: float) -> Tuple[Optional[GapMM], str]:
    """Convert with the requested (or best available) scale. ``s`` = working/original size."""
    tries = {
        "cylinder": lambda: cylinder_gap(res, cam, opts.od_mm, opts.right_od_mm) if opts.od_mm else None,
        "pipe_od": lambda: gap_to_mm(res, scale_from_pipe_od(res, opts.od_mm)) if opts.od_mm else None,
        "distance": lambda: gap_to_mm(res, scale_from_distance(opts.distance_mm, cam.fx))
        if opts.distance_mm else None,
        "fixed": lambda: gap_to_mm(res, scale_fixed(opts.mm_per_px / s)) if opts.mm_per_px else None,
    }
    order = [m for m in tries if opts.mode in ("auto", m)]
    notes = []
    for m in order:
        try:
            out = tries[m]()
        except ValueError as e:
            notes.append(f"{m}: {e}")
            continue
        if out is not None:
            if out.mm_per_px is not None:
                out.mm_per_px *= s   # report per original pixel
            return out, "; ".join(notes)
    if opts.mode not in ("auto", "px") and not notes:
        notes.append(f"{opts.mode}: missing its input")
    return None, "; ".join(notes)


def draw_gap(image: Image.Image, res: GapResult, label: str, flagged: bool) -> Image.Image:
    """Edge lines, the gap dimension at the middle row, and a label."""
    out = image.convert("RGB")
    d = ImageDraw.Draw(out)
    w, h = out.size
    sc = max(w, h) / 1280
    lw = max(2, round(3 * sc))
    font = _font(max(12, round(16 * sc)))
    if not res.ok:
        _label(d, (10, 10), f"no gap: {res.reason}", WARN, font)
        return out

    slope = np.tan(np.radians(res.tilt_deg or 0.0))
    y0, y1, ym = 0.05 * h, 0.95 * h, (h - 1) / 2
    colour = WARN if flagged else OK
    for x, c in ((res.left_outer_x, DIM), (res.right_outer_x, DIM),
                 (res.left_edge_x, colour), (res.right_edge_x, colour)):
        if x is not None:
            d.line([(x + slope * (y0 - ym), y0), (x + slope * (y1 - ym), y1)], fill=c, width=lw)

    xl, xr = res.left_edge_x, res.right_edge_x
    d.line([(xl, ym), (xr, ym)], fill=colour, width=lw)
    for x in (xl, xr):
        r = lw * 2
        d.ellipse((x - r, ym - r, x + r, ym + r), fill=colour)
    _label(d, (xr + 8, ym - 10), label, colour, font)
    return out


def _label_text(rep: GapReport, suffix: str = "") -> str:
    if rep.gap_mm is not None:
        return f"gap {rep.gap_mm:.1f} mm ({rep.method}){suffix}"
    return f"gap {rep.gap_px:.1f} px{suffix}"


def _frame_row(f: FrameScore, s: float) -> dict:
    """Compact per-frame summary; gap in original pixels (``s`` = working/original)."""
    return {
        "index": f.index,
        "score": round(f.score, 4),
        "ok": f.ok,
        "gap_px": round(f.gap.gap_px / s, 2) if f.ok else None,
        "reason": f.reason,
    }


def _fill_mm(rep: GapReport, mm: Optional[GapMM], opts: GapOptions) -> None:
    if mm is None:
        return
    rep.gap_mm, rep.method, rep.mm_per_px = mm.gap_mm, mm.method, mm.mm_per_px
    rep.left_depth_mm, rep.right_depth_mm = mm.left_depth_mm, mm.right_depth_mm
    rep.flagged = bool(opts.min_gap_mm and mm.gap_mm < opts.min_gap_mm)


# --- entry points ------------------------------------------------------------

def analyze_gap_image(image, opts: GapOptions | None = None) -> GapReport:
    """Measure the gap in one photo."""
    opts = opts or GapOptions()
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    cam, src = _camera(image, opts)
    work, cam, s = _shrink(image.convert("RGB"), cam, opts.max_side)

    res = measure_gap(work, GapConfig(gap_darker=opts.gap_darker))
    rep = GapReport(ok=res.ok, reason=res.reason, focal_px=cam.fx / s, focal_source=src)
    if res.ok:
        rep.gap_px, rep.gap_std_px, rep.tilt_deg = res.gap_px / s, res.gap_std_px / s, res.tilt_deg
        mm, rep.note = to_mm(res, opts, cam, s)
        _fill_mm(rep, mm, opts)
    rep.annotated = draw_gap(work, res, _label_text(rep) if res.ok else "", rep.flagged)
    return rep


def analyze_gap_frames(frames: Iterable, opts: GapOptions | None = None, top_k: int = 5) -> GapReport:
    """
    Measure the gap across video frames (images, or ``(index, image)`` pairs).
    The result is the median over the top-K frames by quality score.
    """
    opts = opts or GapOptions()
    scales: dict = {}   # frame index -> working/original size

    def shrink_all():
        for i, item in enumerate(frames):
            idx, img = item if isinstance(item, tuple) else (i, item)
            pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
            s = min(1.0, opts.max_side / max(pil.size))
            if s < 1.0:
                pil = pil.resize((round(pil.width * s), round(pil.height * s)), Image.LANCZOS)
            scales[idx] = s
            yield idx, np.asarray(pil.convert("RGB"))

    # Score every frame with the fast peak edges; re-measure only the best with the edge fit.
    score_cfg = FrameConfig(gap=GapConfig(gap_darker=opts.gap_darker, edge_model="peak"))
    sel = select_frames(shrink_all(), top_k, score_cfg)
    rep = GapReport(ok=bool(sel.best), n_frames=sel.n_scored)
    rep.frames = [_frame_row(f, scales[f.index]) for f in sel.all]
    if not sel.best:
        rep.reason = "no frame had a measurable gap"
        return rep
    fit_cfg = GapConfig(gap_darker=opts.gap_darker)
    for f in sel.best:
        refined = measure_gap(f.image, fit_cfg)
        if refined.ok:
            f.gap = refined

    best = sel.best[0]
    work, s = Image.fromarray(best.image), scales[best.index]
    cam, src = _camera(work, GapOptions(focal_px=opts.focal_px * s if opts.focal_px else None,
                                        hfov_deg=opts.hfov_deg))
    rep.focal_px, rep.focal_source, rep.best_index = cam.fx / s, src, best.index

    per_frame: List[Tuple[FrameScore, Optional[GapMM]]] = []
    notes = set()
    for f in sel.best:
        mm, note = to_mm(f.gap, opts, cam, scales[f.index])
        per_frame.append((f, mm))
        if note:
            notes.add(note)
    rep.note = "; ".join(sorted(notes))

    rep.gap_px = float(np.median([f.gap.gap_px / scales[f.index] for f in sel.best]))
    rep.gap_std_px = best.gap.gap_std_px / s
    rep.tilt_deg = best.gap.tilt_deg
    mms = [m for _, m in per_frame if m is not None]
    if mms:
        med = sorted(mms, key=lambda m: m.gap_mm)[len(mms) // 2]
        _fill_mm(rep, GapMM(float(np.median([m.gap_mm for m in mms])), med.method, med.mm_per_px,
                            med.left_depth_mm, med.right_depth_mm), opts)
        rep.gap_spread_mm = max(m.gap_mm for m in mms) - min(m.gap_mm for m in mms)
    rep.best_frames = [
        {**_frame_row(f, scales[f.index]), "gap_mm": round(m.gap_mm, 3) if m else None}
        for f, m in per_frame
    ]
    suffix = f", median of {len(sel.best)} frames"
    rep.annotated = draw_gap(work, best.gap, _label_text(rep, suffix), rep.flagged)
    return rep
