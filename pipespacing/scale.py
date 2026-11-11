"""
Convert a pixel gap (from ``gap.measure_gap``) to millimetres.

Four ways to get the scale, from simplest to most exact:

* ``scale_fixed``: mm per pixel from a calibration shot (a ruler at the
  same distance). Only valid at that distance.
* ``scale_from_distance``: pinhole model, ``mm_per_px = Z / f``, with Z the
  camera-to-pipe distance (tape measure or depth sensor).
* ``scale_from_pipe_od``: the pipe is its own ruler,
  ``mm_per_px = OD / width_px``. Assumes the pipe is flat, so at close range
  it is a few percent off (see below).
* ``cylinder_gap``: exact for round pipes. A pipe's visible edges are the
  two rays tangent to it. The angle between them gives the axis distance
  ``d = R / sin(half_angle)``, the bisector gives its direction, and with
  both axes in 3D the gap is ``|A - B| - R_a - R_b``. This also works when
  the pipes are at different depths. Needs the focal length and all four
  edges in view.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

from .gap import GapResult
from .geometry import Camera


@dataclass
class Scale:
    mm_per_px: float
    method: str


@dataclass
class GapMM:
    gap_mm: float
    method: str
    mm_per_px: Optional[float] = None
    left_depth_mm: Optional[float] = None    # camera to pipe axis (cylinder model)
    right_depth_mm: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


def scale_fixed(mm_per_px: float) -> Scale:
    """Scale measured directly, e.g. from a ruler photographed at the pipes' distance."""
    if mm_per_px <= 0:
        raise ValueError("mm_per_px must be positive")
    return Scale(mm_per_px, "fixed")


def scale_from_distance(distance_mm: float, focal_px: float) -> Scale:
    """Pinhole scale at distance Z: one pixel spans Z / f millimetres."""
    if distance_mm <= 0 or focal_px <= 0:
        raise ValueError("distance and focal length must be positive")
    return Scale(distance_mm / focal_px, "distance")


def scale_from_pipe_od(res: GapResult, od_mm: float) -> Scale:
    """Scale from a pipe of known outside diameter; averages both pipes when both are in view."""
    widths = [w for w in (res.left_pipe_px, res.right_pipe_px) if w]
    if not widths:
        raise ValueError("no pipe width measured (outer edges not in view); use another scale mode")
    return Scale(od_mm / (sum(widths) / len(widths)), "pipe_od")


def gap_to_mm(res: GapResult, scale: Scale) -> GapMM:
    if not res.ok or res.gap_px is None:
        raise ValueError(f"no gap measured: {res.reason}")
    return GapMM(res.gap_px * scale.mm_per_px, scale.method, scale.mm_per_px)


def _axis_from_edges(x1: float, x2: float, radius: float, cam: Camera) -> Tuple[float, float]:
    """(X, Z) of a vertical cylinder's axis from the image x of its two silhouette edges."""
    a1 = math.atan((x1 - cam.cx) / cam.fx)
    a2 = math.atan((x2 - cam.cx) / cam.fx)
    half = abs(a2 - a1) / 2
    if half <= 0 or radius / math.sin(half) <= radius:
        raise ValueError("pipe edges too close together to locate the pipe")
    d = radius / math.sin(half)
    mid = (a1 + a2) / 2
    return d * math.sin(mid), d * math.cos(mid)


def cylinder_gap(res: GapResult, cam: Camera, od_mm: float,
                 right_od_mm: Optional[float] = None) -> GapMM:
    """
    Exact surface-to-surface gap between two round pipes. Pass ``right_od_mm``
    when the pipes differ. Assumes the pipes run roughly parallel to the
    image plane and the measured middle row is close to the principal point.
    """
    edges = (res.left_outer_x, res.left_edge_x, res.right_edge_x, res.right_outer_x)
    if any(e is None for e in edges):
        raise ValueError("cylinder model needs all four pipe edges in view")

    # Undo in-plane tilt: a row crosses a tilted edge at (x - cx) / cos(t) from centre.
    cos_t = math.cos(math.radians(res.tilt_deg or 0.0))
    lo, li, ri, ro = (cam.cx + (x - cam.cx) * cos_t for x in edges)

    r_l = od_mm / 2
    r_r = (right_od_mm or od_mm) / 2
    left = _axis_from_edges(lo, li, r_l, cam)
    right = _axis_from_edges(ri, ro, r_r, cam)
    return GapMM(
        gap_mm=math.dist(left, right) - r_l - r_r,
        method="cylinder",
        left_depth_mm=math.hypot(*left),
        right_depth_mm=math.hypot(*right),
    )
