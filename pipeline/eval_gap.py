"""
Step 6: measure gap-gauge accuracy against known gaps.

    python pipeline/eval_gap.py --synthetic                 # build + score a rendered benchmark
    python pipeline/eval_gap.py my_clips/manifest.csv       # score your own photos / videos

Manifest CSV (one row per photo or video, paths relative to the manifest):

    file,true_gap_mm,condition,od_mm,distance_mm,mm_per_px,focal_px,gap,mode
    clip_20mm_25cm.mp4,20.0,flash,60.3,,,1450,dark,auto
    photo_10mm.jpg,10.0,room light,60.3,,,,dark,auto

Only ``file`` and ``true_gap_mm`` are required. Empty cells fall back to the
command-line defaults. Measure the true gap with calipers or feeler gauges.

Outputs (in --out, default runs/eval/<manifest name>):
    results.csv    one row per input: measured, error, method, focal source
    summary.md     error table by condition and by scale method
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pipespacing.frames import read_video  # noqa: E402
from pipespacing.gap_report import GapOptions, analyze_gap_frames, analyze_gap_image  # noqa: E402
from pipespacing.synth import PerspectiveSpec, render_perspective, tangent_edges_px, _axes  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
DARKNESS = {"dark": True, "bright": False, "any": None, "": None}
BENCH = ROOT / "data" / "gap_bench"


# --- synthetic benchmark ------------------------------------------------------

def synthetic_cases() -> List[dict]:
    """
    Perspective renders across gap sizes, distances and conditions. Each
    case is a PerspectiveSpec override plus the focal length the evaluator
    is told (``focal_scale`` != 1 simulates a guessed focal length).
    """
    conditions = {
        "clean": {},
        "blur": {"blur_sigma": 2.2},
        "noise": {"noise_sigma": 9.0},
        "dim": {"ambient": 45.0, "diffuse": 70.0, "background": 25.0},
        "pan 35mm": {"pan_mm": 35.0},
        "roll 6deg": {"roll_deg": 6.0},
        "depth step 30mm": {"depth_step_mm": 30.0},
        "mixed OD": {"od_mm": (48.3, 60.3)},
        "focal -15%": {"_focal_scale": 0.85},
        "focal +15%": {"_focal_scale": 1.15},
    }
    cases = []
    seed = 0
    for cond, over in conditions.items():
        for gap in (5.0, 10.0, 20.0, 30.0):
            for depth in (200.0, 260.0, 340.0):
                spec = {"gap_mm": gap, "axis_depth_mm": depth, "seed": seed}
                spec.update({k: v for k, v in over.items() if not k.startswith("_")})
                cases.append({"condition": cond, "spec": spec, "focal_scale": over.get("_focal_scale", 1.0)})
                seed += 1
    return cases


def render_perspective_edges(spec: PerspectiveSpec):
    """Exact silhouette edges (px) without rendering the image."""
    left, right, (r1, r2) = _axes(spec)
    cx = (spec.width - 1) / 2
    return (*tangent_edges_px(*left, r1, spec.focal_px, cx), *tangent_edges_px(*right, r2, spec.focal_px, cx))


def build_synthetic(out_dir: Path) -> Path:
    """Render the benchmark into ``out_dir`` and write its manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    rows, hidden = [], 0
    for i, case in enumerate(synthetic_cases()):
        spec = PerspectiveSpec(**case["spec"])
        _, li, ri, _ = render_perspective_edges(spec)
        if ri - li < 3.0:
            # The nearer pipe hides the gap from this viewpoint: not measurable, skip.
            hidden += 1
            continue
        img, truth = render_perspective(spec)
        name = f"{i:03d}.png"
        Image.fromarray(img).save(out_dir / name)
        rows.append({
            "file": name, "true_gap_mm": round(truth.gap_mm, 4), "condition": case["condition"],
            "od_mm": spec.od_mm[0], "right_od_mm": spec.od_mm[1],
            "focal_px": round(spec.focal_px * case["focal_scale"], 2),
            "gap": "dark", "mode": "auto",
            "distance_mm": "", "mm_per_px": "",
        })
    manifest = out_dir / "manifest.csv"
    write_csv(manifest, rows)
    print(f"rendered {len(rows)} benchmark images -> {out_dir} "
          f"(skipped {hidden} where the near pipe hides the gap)")
    return manifest


# --- evaluation --------------------------------------------------------------

def _num(row: dict, key: str, default: Optional[float]) -> Optional[float]:
    v = (row.get(key) or "").strip()
    return float(v) if v else default


def options_for(row: dict, args) -> GapOptions:
    return GapOptions(
        mode=(row.get("mode") or args.mode).strip() or "auto",
        od_mm=_num(row, "od_mm", args.od_mm),
        right_od_mm=_num(row, "right_od_mm", None),
        distance_mm=_num(row, "distance_mm", args.distance_mm),
        mm_per_px=_num(row, "mm_per_px", args.mm_per_px),
        focal_px=_num(row, "focal_px", args.focal_px),
        hfov_deg=args.hfov,
        gap_darker=DARKNESS[(row.get("gap") or args.gap).strip()],
    )


def evaluate(manifest: Path, args) -> List[dict]:
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    results = []
    for i, row in enumerate(rows, 1):
        path = manifest.parent / row["file"]
        truth = float(row["true_gap_mm"])
        opts = options_for(row, args)
        if path.suffix.lower() in VIDEO_EXT:
            rep = analyze_gap_frames(read_video(path, stride=args.stride, max_frames=args.max_frames),
                                     opts, top_k=args.top_k)
        else:
            rep = analyze_gap_image(Image.open(path), opts)
        err = rep.gap_mm - truth if rep.gap_mm is not None else None
        results.append({
            "file": row["file"], "condition": row.get("condition") or "-", "true_gap_mm": truth,
            "measured_mm": round(rep.gap_mm, 3) if rep.gap_mm is not None else "",
            "error_mm": round(err, 3) if err is not None else "",
            "method": rep.method if rep.ok else "failed", "focal": rep.focal_source,
            "gap_px": round(rep.gap_px, 2) if rep.gap_px else "", "reason": rep.reason or rep.note,
        })
        if i % 25 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}")
    return results


def summarise(results: List[dict], key: str) -> List[dict]:
    """MAE, bias, RMSE and worst error per group, plus failure count."""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in results:
        groups[r[key]].append(r)
    groups["ALL"] = results
    out = []
    for name, rs in groups.items():
        errs = np.array([r["error_mm"] for r in rs if r["error_mm"] != ""], dtype=float)
        rel = np.array([r["error_mm"] / r["true_gap_mm"] for r in rs if r["error_mm"] != ""], dtype=float)
        out.append({
            key: name, "n": len(rs), "failed": len(rs) - len(errs),
            "MAE mm": errs.__abs__().mean() if len(errs) else math.nan,
            "bias mm": errs.mean() if len(errs) else math.nan,
            "RMSE mm": math.sqrt((errs ** 2).mean()) if len(errs) else math.nan,
            "max abs err mm": np.abs(errs).max() if len(errs) else math.nan,
            "MAPE %": 100 * np.abs(rel).mean() if len(rel) else math.nan,
        })
    return out


def markdown(rows: List[dict]) -> str:
    cols = list(rows[0])
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) and "%" not in str(v) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(
            f"{r[c]:.1f}" if c == "MAPE %" and isinstance(r[c], float) else fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> List[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path, nargs="?", help="manifest CSV (omit with --synthetic)")
    ap.add_argument("--synthetic", action="store_true", help=f"render a benchmark into {BENCH} first")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--od-mm", type=float)
    ap.add_argument("--distance-mm", type=float)
    ap.add_argument("--mm-per-px", type=float)
    ap.add_argument("--focal-px", type=float)
    ap.add_argument("--hfov", type=float, default=65.0)
    ap.add_argument("--gap", choices=["dark", "bright", "any"], default="any")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=150)
    args = ap.parse_args(argv)

    if args.synthetic:
        args.manifest = build_synthetic(BENCH)
    if not args.manifest:
        ap.error("give a manifest CSV or --synthetic")
    out = args.out or ROOT / "runs" / "eval" / args.manifest.parent.name

    results = evaluate(args.manifest, args)
    write_csv(out / "results.csv", results)
    by_cond, by_method = summarise(results, "condition"), summarise(results, "method")
    md = f"## By condition\n\n{markdown(by_cond)}\n\n## By scale method\n\n{markdown(by_method)}\n"
    (out / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md + f"\nreport: {out}")
    return results


if __name__ == "__main__":
    main()
