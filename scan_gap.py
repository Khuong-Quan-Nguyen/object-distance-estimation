"""
Close-range gap scan: measure the gap between two pipes in photos and videos.

    python scan_gap.py clip.mp4 --od-mm 60.3 --gap dark
    python scan_gap.py photos/ --mm-per-px 0.12 --min-gap-mm 25
    python scan_gap.py clip.mp4 --distance-mm 250 --focal-px 1450 --stride 2 --top-k 8

Inputs: an image, a video, or a folder of either. For a video every
--stride-th frame is scored, and the gap is the median over the --top-k
best frames.

Scale (pixels -> mm), picked automatically from what you pass:
    --od-mm            pipe outside diameter; exact cylinder model when both
                       pipes are fully in view, else OD / pipe width
    --distance-mm      camera-to-pipe distance (needs a focal length)
    --mm-per-px        from a ruler photographed at the same distance
Focal length: --focal-px, else photo EXIF, else --hfov (default 65 deg).

Outputs (in --out, default runs/gap):
    annotated/<input>.jpg   edges + gap dimension (red = below --min-gap-mm)
    results.csv             one row per input
    frames/<video>.csv      every scored frame of each video
    summary.json            everything above, as JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List, Optional, Sequence

from PIL import Image

from pipespacing.frames import read_video
from pipespacing.gap_report import MODES, GapOptions, GapReport, analyze_gap_frames, analyze_gap_image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
DARKNESS = {"dark": True, "bright": False, "any": None}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="image, video, or folder")
    ap.add_argument("--out", type=Path, default=Path("runs/gap"))
    ap.add_argument("--mode", choices=MODES, default="auto")
    ap.add_argument("--od-mm", type=float, help="pipe outside diameter, e.g. 60.3 for 2in NPS")
    ap.add_argument("--right-od-mm", type=float, help="right pipe OD if different")
    ap.add_argument("--distance-mm", type=float)
    ap.add_argument("--mm-per-px", type=float)
    ap.add_argument("--focal-px", type=float)
    ap.add_argument("--hfov", type=float, default=65.0)
    ap.add_argument("--gap", choices=DARKNESS, default="any",
                    help="is the gap darker or brighter than the pipes? (helps when panning)")
    ap.add_argument("--min-gap-mm", type=float, help="flag gaps below this")
    ap.add_argument("--top-k", type=int, default=5, help="video: frames to combine")
    ap.add_argument("--stride", type=int, default=1, help="video: score every n-th frame")
    ap.add_argument("--max-frames", type=int, default=0, help="video: stop after this many scored frames")
    return ap


def collect(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXT | VIDEO_EXT)


def run_one(path: Path, opts: GapOptions, args) -> GapReport:
    if path.suffix.lower() in VIDEO_EXT:
        frames = read_video(path, stride=args.stride, max_frames=args.max_frames)
        return analyze_gap_frames(frames, opts, top_k=args.top_k)
    return analyze_gap_image(Image.open(path), opts)


def main(argv: Optional[Sequence[str]] = None) -> List[dict]:
    args = build_parser().parse_args(argv)
    files = collect(args.input)
    if not files:
        raise SystemExit(f"no images or videos found in {args.input}")
    opts = GapOptions(
        mode=args.mode, od_mm=args.od_mm, right_od_mm=args.right_od_mm, mm_per_px=args.mm_per_px,
        distance_mm=args.distance_mm, focal_px=args.focal_px, hfov_deg=args.hfov,
        gap_darker=DARKNESS[args.gap], min_gap_mm=args.min_gap_mm,
    )
    (args.out / "annotated").mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    t0 = time.time()

    for i, path in enumerate(files, 1):
        rel = path.relative_to(args.input) if args.input.is_dir() else Path(path.name)
        stem = str(rel.with_suffix("")).replace("\\", "__").replace("/", "__")
        rep = run_one(path, opts, args)
        if rep.annotated is not None:
            rep.annotated.save(args.out / "annotated" / f"{stem}.jpg", quality=90)
        if rep.frames:
            (args.out / "frames").mkdir(exist_ok=True)
            write_csv(args.out / "frames" / f"{stem}.csv", rep.frames)

        d = {"input": str(rel), **rep.to_dict()}
        summary.append(d)
        rows.append({k: v for k, v in d.items() if not isinstance(v, (list, dict))})

        if rep.ok:
            val = f"{rep.gap_mm:.2f} mm ({rep.method})" if rep.gap_mm is not None else f"{rep.gap_px:.1f} px"
            extra = f", best of {rep.n_frames} frames: #{rep.best_index}" if rep.n_frames else ""
            flag = "  !! below minimum" if rep.flagged else ""
            print(f"[{i}/{len(files)}] {rel}: gap {val}{extra}{flag}")
            if rep.note:
                print(f"      note: {rep.note}")
        else:
            print(f"[{i}/{len(files)}] {rel}: no gap ({rep.reason})")

    write_csv(args.out / "results.csv", rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{len(files)} inputs in {time.time() - t0:.1f}s -> {args.out.resolve()}")
    return summary


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
