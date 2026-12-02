# PipeSpacing — pipe detection + depth-based spacing for pipe racks

Scan photos of industrial piping, detect each pipe, estimate how far it is
from the camera, and measure the **centreline spacing** and **wall-to-wall
clearance** between neighbouring parallel pipes. Pairs below a minimum
clearance are flagged. Runs one image at a time in a browser or across a
whole folder from the command line.

> Clean-room portfolio rebuild of the *kind* of pipeline I worked on as an
> AI Engineer intern at Kinectrics (detection → depth → real-world distance
> between infrastructure components). Uses only public images (Wikimedia
> Openverse / Wikimedia Commons), public pretrained models, and code written from scratch. It
> contains no data, code, or models from the employer project.

## Pipeline

```
 Openverse / Commons ──► collect_images.py ──► data/raw/images  (+ attribution.csv)
                                                   │
        Grounding DINO "pipe." prompt ──► autolabel.py ──► data/labels.json  (drafts)
                                                   │
                     review.html (accept / fix / reject) ──► reviewed labels
                                                   │
                                  train.py ──► models/pipe_yolov8n.pt
                                                   │
 image ──► detector ──► run direction ──► depth per pipe ──► 3D centrelines ──► spacing / clearance
                              ▲                 ▲
                              │        Depth Anything V2 (metric), or a real
                              │        RGB-D depth frame, or a known pipe OD
                              └── horizontal / vertical / other from box shape
```

| Step | What happens |
|---|---|
| **Collect** | Openverse search over Creative Commons photos (mostly Flickr; no API key), with Wikimedia Commons as an optional top-up. Excludes organs, tobacco pipes, pipe bands, and scanned books. Dedupes by image content and saves author + licence per image. |
| **Auto-label** | Zero-shot Grounding DINO (tiny) with a "pipe." prompt. Drops slivers and whole-scene boxes, and auto-rejects images with no pipe at all (off-topic web photos). YOLO-World was tried first but scores pipes below 0.05 even on photos full of them, so it's kept only as an option. After training, `--labeler finetuned` runs a second labelling round with your own model. |
| **Review** | Browser tool: drag to add a box, click + Del to remove, `a` accept, `r` reject. The original draft is kept, so you can see how much the human pass changed. |
| **Train** | Single-class YOLOv8n fine-tune. Deterministic 80/20 split by file hash. Fits a 4 GB GPU. |
| **Measure** | See *Geometry* below. |

## Geometry

Pinhole camera. Focal length comes from EXIF `FocalLengthIn35mmFilm` when the
photo has it, otherwise from an assumed horizontal FOV (default 65°), or you
can pass `--focal-px` from a calibration.

1. **Run direction.** An axis-aligned box ≥ 2:1 wide is a horizontal run, so
   its height is the pipe's apparent diameter. ≥ 2:1 tall is a vertical run.
   Anything squarer (elbows, diagonals, end-on) is marked `other` and not paired.
2. **Depth per pipe** has three modes:
   * `reference`: every pipe has a known outside diameter (OD), so
     `Z = f · OD / d_px` (similar triangles). No depth model needed.
   * `depth`: median metric depth over the core of the box, plus one radius
     (the depth map sees the near wall). OD is then *estimated* as
     `d_px · Z / f` and snapped to the nearest NPS size.
   * `fused` (default when an OD is given): the depth map supplies the
     relative layout, and its global scale is corrected so pipe sizes agree
     with the known OD. Monocular metric depth is often off by a constant factor.
3. **3D centre:** `X = (u − cx)·Z/f`, `Y = (v − cy)·Z/f`.
4. **Neighbours:** same run direction, sorted across the run, extents along
   the run overlap ≥ 30 %. So pipe 1↔2 and 2↔3 are paired, but not 1↔3.
5. **Spacing** is the component of `P_b − P_a` perpendicular to the run
   axis, which includes depth differences. **Clearance** is
   `spacing − (OD_a + OD_b)/2`.

`tests/test_geometry.py` projects synthetic pipes through a known camera and
checks each mode recovers the true spacing (including a depth map that
reads 20 % short, which `fused` corrects).

## Close-range gap gauge

A second mode for close-ups (about 15–50 cm) of **two** parallel pipes:
measure the gap between them in mm from one photo or a short video.

1. **Edges.** CLAHE + Canny (thresholds adapt to each image) + Hough to find
   the near-vertical pipe edges. The gap is the edge pair either side of
   centre, or with `--gap dark|bright`, the matching pair nearest centre, so
   a pipe crossing the centre during a pan isn't mistaken for the gap.
2. **Sub-pixel.** About 80 scanlines. Each edge is the strongest gradient
   peak near the predicted line, refined with a parabola fit. A line is
   fitted per edge for tilt, and the gap is measured perpendicular to the
   pipes (median after dropping rows beyond 3 MAD).
3. **Edge-model fit.** On a round pipe the gradient peak isn't the edge.
   Brightness keeps rising past the rim (≈ √distance for flash light), so
   every peak lands ~0.5 px *inside* its pipe. Each edge line is moved onto
   the best fit of `blur_σ(bg | rim + k·√(d − x₀))` across all scanlines.
   That's linear in (bg, rim, k), so each candidate is a 3×3 least-squares
   solve. σ is refined by golden-section search, because a wrong σ shifts x₀
   by ~0.4 px. Bias falls from ~0.5 px to ≤ 0.1 px for blur σ 0.8–3.
   ([`edgefit.py`](pipespacing/edgefit.py), ~60 ms per image.)
4. **Scale** (`--mode auto` picks the best available):

   | mode | needs | idea |
   |---|---|---|
   | `cylinder` | OD, all 4 edges, focal | edges are tangent rays: `d = R / sin(half-angle)` locates each axis in 3D, `gap = ‖A−B‖ − R₁ − R₂` |
   | `cylinder_1` | OD, one whole pipe, focal | as above for the whole pipe; the cut-off pipe sits tangent to its inner edge at the same depth (e.g. far pipe out of frame mid-pan) |
   | `pipe_od` | OD, one pipe width | `mm/px = OD / width_px` (reads ~3.5 % low at 20 cm) |
   | `distance` | distance, focal | `mm/px = Z / f` |
   | `fixed` | mm/px | ruler at the same distance |

   A guessed focal length (EXIF or assumed HFOV) costs `cylinder` only
   ~0.9 % for a 15 % focal error at 25 cm, because the error mostly cancels.
5. **Video.** Every frame gets a 0–1 score: edge acuity (peak gradient ÷
   brightness step, ~1/(2.5σ) for blur σ), Immerkær noise estimate,
   clipped pixels, edge strength, centring, scanline consistency, and
   coverage. Frames are scored with the fast peak edges, and only the top-K
   are re-measured with the edge fit. The gap is their median.

```powershell
python scan_gap.py clip.mp4 --od-mm 60.3 --gap dark --min-gap-mm 25
python scan_gap.py photos\ --mm-per-px 0.12
# browser: http://localhost:8010/gap.html
```

Outputs go to `runs/gap/`: annotated frames, `results.csv`, `frames/<video>.csv`
and `summary.json`.

### Accuracy

`pipeline/eval_gap.py --synthetic` renders 117 perspective-correct test
images and scores them. Each one ray-casts two 3D cylinders under flash
light, with gaps of 5–30 mm at 20–34 cm, 60.3 mm pipes and f = 700 px.
Three views where the near pipe hides the gap are skipped. The true gap is
exact.

| condition | n | MAE mm | bias mm | max abs err mm | MAPE % |
|---|---|---|---|---|---|
| clean | 12 | 0.043 | +0.035 | 0.139 | 0.6 |
| blur σ 2.2 | 12 | 0.052 | +0.046 | 0.124 | 0.6 |
| noise σ 9 | 12 | 0.070 | +0.015 | 0.156 | 0.5 |
| dim | 12 | 0.059 | +0.048 | 0.158 | 0.7 |
| pan 35 mm | 12 | 0.038 | +0.023 | 0.092 | 0.4 |
| roll 6° | 12 | 0.040 | +0.038 | 0.068 | 0.4 |
| depth step 30 mm | 9 | 0.097 | −0.001 | 0.246 | 0.6 |
| mixed OD (48.3 / 60.3) | 12 | 0.045 | +0.045 | 0.129 | 0.6 |
| focal guessed −15 % | 12 | 0.184 | +0.184 | 0.508 | 1.3 |
| focal guessed +15 % | 12 | 0.095 | −0.057 | 0.292 | 0.7 |
| **all** | **117** | **0.071** | **+0.039** | **0.508** | **0.6** |

0 failures. These are *synthetic* numbers: they test the geometry and the
edge model, not real-world optics (lens distortion, specular highlights,
textured backgrounds). The largest real-world error source left is the
focal length, so calibrate it (checkerboard) or use EXIF.

**Your own clips.** Film two pipes or tubes at a few gaps you've measured
with calipers (e.g. 5 / 10 / 20 mm) from 20–35 cm, gap near the centre,
with and without flash. List them in a manifest and run:

```powershell
# my_clips/manifest.csv
# file,true_gap_mm,condition,od_mm,focal_px,gap
# gap10_flash.mp4,10.0,flash,60.3,1450,dark
python pipeline\eval_gap.py my_clips\manifest.csv
```

## Setup

Everything installs inside the project folder.

```powershell
python -m venv backend\venv
backend\venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # or the CPU build
pip install -r requirements.txt
```

First runs download Grounding DINO tiny (~700 MB) and Depth Anything V2
Small (~100 MB) into the Hugging Face cache, plus YOLOv8n weights into `models/`.

## Usage

```powershell
# 1. data
python pipeline\collect_images.py --max 400                     # Openverse (default)
python pipeline\collect_images.py --source commons --max 450    # optional top-up
python pipeline\autolabel.py

# 2. review: start the API, open http://localhost:8010/review.html
uvicorn backend.main:app --port 8010

# 3. train
python pipeline\train.py --epochs 60

# 4. inspect
#    browser:  http://localhost:8010/        (drop one or many images)
#    batch:
python scan.py path\to\photos --od-mm 114.3 --min-clearance-mm 25
python scan.py path\to\photos --depth-dir path\to\depth_frames   # real RGB-D frames (16-bit PNG mm or .npy m)
python scan.py path\to\photos --mode reference --od-mm 168.3     # no depth model
```

`scan.py` writes `runs/scan/annotated/*.jpg`, `pipes.csv`, `pairs.csv`, and `summary.json`.

**Example album.** Both pages show clickable examples from `frontend/samples/`:
8 rack photos (CC0 / CC BY only, resized, credited on the page) and 6 synthetic
gap renders whose true gap is shown next to the measurement. Rebuild it with
`python scripts\build_samples.py` (the picks are listed at the top of the script).

## Deploying

The static page goes on **Vercel**. The model API (PyTorch, too big for
Vercel's 250 MB function limit) goes on a free **Hugging Face Space** via
the included `Dockerfile`. Step-by-step instructions are in [DEPLOY.md](DEPLOY.md).

## Layout

```
pipespacing/     geometry.py (camera, pipes, spacing) · depth.py · detector.py · analyze.py · labels.py
                 gap.py · edgefit.py · scale.py · frames.py · gap_report.py · synth.py (close-range gap)
pipeline/        collect_images.py · autolabel.py · train.py · eval_gap.py (gap accuracy)
backend/main.py  FastAPI: /api/analyze, /api/labels, serves frontend/
frontend/        index.html (inspection) · gap.html (gap gauge) · review.html (annotation review)
scan.py          batch CLI (rack spacing)
scan_gap.py      close-range gap CLI (photos / video)
Dockerfile       API image (CPU) for Hugging Face Spaces / Render / Railway
vercel.json      static frontend deploy (scripts/vercel-build.sh writes config.js)
tests/           geometry unit tests
```

## Limitations

* Axis-aligned boxes can't measure diagonal runs. An oriented-box (YOLOv8-OBB)
  or segmentation model would fix this.
* Spacing assumes the camera roughly faces the rack (the run axis is taken as
  the image x or y axis).
* Monocular depth is approximate. Use a known OD (`fused`) or a real depth frame for numbers you'd act on.
* Training labels come from a small reviewed set of web photos, not a curated inspection dataset.

Image credits: see `data/raw/attribution.csv` (generated by the collector).
