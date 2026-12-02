"""Build the example-image album served at frontend/samples/.

Copies a hand-picked set of public rack photos (CC0 / CC BY only, resized) and
synthetic gap-benchmark renders (exact ground truth) into frontend/samples/,
and writes samples.json with credits and per-sample settings.

Run after `pipeline/collect_images.py` and `pipeline/eval_gap.py --synthetic`:
    python scripts/build_samples.py
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from urllib.parse import unquote

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BENCH = ROOT / "data" / "gap_bench"
OUT = ROOT / "frontend" / "samples"

# Picked by eye: clear parallel runs, no people, detector finds pairs.
# Values are short thumbnail labels; the original titles stay in the credits.
RACK_PICKS = {
    "1c8ca36d2f72": "rusty overhead rack",
    "2bb447d23306": "steelworks rack",
    "45ee37c230b8": "insulated loops",
    "b5e66252d91a": "turbine hall",
    "822ef0507faf": "plant-room risers",
    "089d0693f861": "wall risers",
    "abfc81f021a7": "two wall pipes",
    "9c2fdfaea202": "pipe bundle",
}
# One per condition, spread over 5-30 mm gaps. All measure within 0.05 mm.
GAP_PICKS = ["003", "018", "033", "048", "066", "078"]

ALLOWED_LICENSES = {"CC CC0 1.0": "CC0 1.0", "CC BY 2.0": "CC BY 2.0"}
LICENSE_URLS = {
    "CC0 1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC BY 2.0": "https://creativecommons.org/licenses/by/2.0/",
}
MAX_SIDE = 1024
THUMB_SIDE = 240


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    """Read a CSV into a dict keyed by its `file` column."""
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def clean_text(s: str) -> str:
    """Undo URL-encoding some sources leave in names (UTF-8 first, then Latin-1)."""
    s = s.strip()
    if "%" not in s:
        return s
    try:
        return unquote(s, errors="strict")
    except UnicodeDecodeError:
        return unquote(s, encoding="latin-1")


def save_resized(src: Path, dst: Path, side: int) -> None:
    """Save `src` as JPEG at `dst`, longest side at most `side` px, metadata dropped."""
    im = Image.open(src).convert("RGB")
    im.thumbnail((side, side))
    im.save(dst, "JPEG", quality=85, optimize=True)


def build_rack(attribution: dict[str, dict[str, str]]) -> list[dict]:
    """Copy rack photos with their credits; refuse any non-redistributable licence."""
    (OUT / "rack").mkdir(parents=True, exist_ok=True)
    items = []
    for key, label in RACK_PICKS.items():
        row = attribution[f"{key}.jpg"]
        lic = ALLOWED_LICENSES.get(row["license"])
        if lic is None:
            raise ValueError(f"{key}: licence {row['license']!r} is not allowed")
        save_resized(RAW / "images" / f"{key}.jpg", OUT / "rack" / f"{key}.jpg", MAX_SIDE)
        save_resized(RAW / "images" / f"{key}.jpg", OUT / "rack" / f"{key}_t.jpg", THUMB_SIDE)
        items.append({
            "file": f"rack/{key}.jpg", "thumb": f"rack/{key}_t.jpg", "label": label,
            "title": clean_text(row["title"]), "author": clean_text(row["author"]),
            "license": lic, "license_url": LICENSE_URLS[lic], "source": row["source"],
        })
    return items


def build_gap(manifest: dict[str, dict[str, str]]) -> list[dict]:
    """Copy synthetic gap renders with their exact gap and the settings that reproduce it."""
    (OUT / "gap").mkdir(parents=True, exist_ok=True)
    items = []
    for key in GAP_PICKS:
        row = manifest[f"{key}.png"]
        shutil.copyfile(BENCH / f"{key}.png", OUT / "gap" / f"{key}.png")
        save_resized(BENCH / f"{key}.png", OUT / "gap" / f"{key}_t.jpg", THUMB_SIDE)
        items.append({
            "file": f"gap/{key}.png", "thumb": f"gap/{key}_t.jpg",
            "label": f"{row['condition']} · {float(row['true_gap_mm']):g} mm",
            "condition": row["condition"],
            "true_gap_mm": float(row["true_gap_mm"]),
            "settings": {"od_mm": float(row["od_mm"]), "focal_px": float(row["focal_px"]),
                         "gap": row["gap"], "mode": row["mode"] or "auto"},
        })
    return items


def main() -> None:
    """Rebuild frontend/samples/ from scratch."""
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    samples = {
        "rack": build_rack(read_csv(RAW / "attribution.csv")),
        "gap": build_gap(read_csv(BENCH / "manifest.csv")),
    }
    (OUT / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{len(samples['rack'])} rack + {len(samples['gap'])} gap samples, {size / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
