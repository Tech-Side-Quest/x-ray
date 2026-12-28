# Testing

Four layers: unit/integration tests, a synthetic benchmark with exact ground truth, DAVIS segmentation/tracking
evaluation, and real-footage runs checked visually and through the dashboard in a real browser.

## 1 · Automated tests (`pytest`)

```bash
.venv/bin/python -m pytest -q tests        # 55 tests, ~4 min on the M4 (22 V1 + 21 Phase II + 12 Phase III)
```

`tests/conftest.py` points `XRAY_DATA` at a fresh temporary directory **before** any X-RAY module is imported, so the suite
never reads or writes real projects (a guard test fails if isolation breaks; it did once, and stopped the run before
anything was written).

| File | What it proves |
|---|---|
| `test_engine.py` | static camera reconstruction is exact; pixels outside the mask never change and stay ORIGINAL; never-visible regions are flagged and left as original (Scene 9 guarantee); generative fallback is off by default and labelled; pan recovers > 35 dB with < 1 % false-confident; scene cuts are detected and evidence never crosses them; exposure compensation beats nearest-frame by > 5 dB; retrieval diversity beats nearest-first on the unselected-walker scene; protected pixels are untouched; provenance fields are consistent; push-pull; IoU |
| `test_phase2.py` | memory engine: outside the mask never changes; a pedestrian entering or leaving through **each of the four borders** leaves < 0.5 % ghost (the left-edge ghost regression); edge pan recovers (> 35 dB, > 95 %); never-observed regions are flagged and the original kept; HYBRID labels every completed pixel (PLATE / GENERATED / INTERPOLATED, never observed); protected subjects untouched; sources never sampled inside the exclusion mask; evidence stays inside its shot; confidence tiers ordered; the PURE view never shows unresolved original as removed; HYBRID reusing a PURE run equals a fresh HYBRID and refuses changed settings, masks or a non-PURE base; results independent of processing order; separate holes solved as regions without side effects; temporal bridge labelled LOW and limited to one-frame gaps; full verification path with local alignment (CINEMATIC crash regression) |
| `test_release.py` | release audit regressions: malformed ids → 400, path traversal incl. Windows backslashes, cross-origin POST/DELETE refused while same-origin works, corrupted/truncated uploads, low disk → 507, missing model → clear message / 503, export keeps resolution, frame rate, frame count and audio, procedural figure deterministic and used without DAVIS |
| `test_phase3.py` | CLEAN PLATE: the protected subject **and its shadow** are bit-identical with restoration on; without restoration only the person is replaced; the removed person is never blended back (leakage < 1 %, false clean < 1 %); restoration removes the shadow (> 75 %) and the dent (> 70 %) with < 0.2 % unrelated harm; the moving-shadow gain regression (false clean 56 % → < 5 %); no clean observation stays unresolved and nothing is generated; future-only background is used; a lingering dent is restored to the settled state (> 80 %); scene classes and AUTO recommendation; a real job: summary/provenance (`env` layers), refusing a clean run as base, `/scene`, env/plate frames (422 on a bad layer), Inspector honesty note, `/affected` validation |
| `test_io_server.py` | garbage and empty files are rejected **without leaking paths**; exports carry BT.709 primaries/transfer/matrix and the right frame count; ingest; Host-header check (403 for foreign hosts); upload of wrong type (415) and garbage (422) with no local paths in the response; unknown project / path traversal → 404; no home path in listings; **a protected person is never removed by "remove all people"** (regression for E10) |

## 2 · Synthetic benchmark (19 scenarios + an input-validation scenario)

```bash
.venv/bin/python -m xray.bench --tag v4 --T 72          # all scenes × all methods → data/bench/v4/results.{json,csv} + strips
.venv/bin/python scripts/bench_report.py v4             # Markdown tables (used in BENCHMARKS.md)
```

Scenes are procedural (`xray/synth.py`, 640×360) with exact ground truth: clean background, per-frame masks of removed,
protected and unselected objects, and the set of background pixels that are **never visible in any other frame**.

| # | scenario | tests |
|---|---|---|
| s01 | one walker, static camera | basic temporal copy |
| s02 | three walkers | multiple objects |
| s03 | protected subject in front + unselected passer-by | protect mode, unselected movers |
| s04 | two walkers crossing | crossing occluders |
| s05 | wide slow occluder | background visible only briefly |
| s06 | five walkers | no frame with a fully clean background |
| s07 | hand-held shake | small random motion |
| s08 | pan | moving camera |
| s09 | rotation + slight zoom | rotation |
| s10 | translation with perspective change | projective motion |
| s11 | two depth layers | parallax |
| s12 | static selected object | permanently unobserved region (must be flagged) |
| s13 | occluder passing behind near pillars | temporary full occlusion |
| s14 | pan + motion blur + noise | degraded footage |
| s15 | ±25 % exposure changes | photometric compensation |
| s16 | hard cut mid-clip | shot boundaries |
| s17 | low-texture wall, pan | registration failure must be honest |
| s18 | repetitive bricks, pan | ambiguous matches |
| s19 | animated background region | dynamic background |
| s20 | corrupted / unsupported input | covered by `test_io_server.py` and the browser QA (garbage MP4 → 422, .txt → 415, empty file) |

**Metrics** (`xray/metrics.py`): PSNR / SSIM / MAE inside the removed region **only where the background was observable**
(unresolved pixels count with the original, wrong, footage, so holes are penalised; never-observable pixels are
excluded, so inventing them is never rewarded); recovered / unresolved / fallback shares; **false-confident rate**
(confidently recovered pixels that are wrong by > 30/255); never-observed pixels flagged vs claimed; pixels changed
outside the mask; temporal flicker on static background; speed and peak memory.

## 3 · DAVIS 2017 (segmentation & tracking)

```bash
.venv/bin/python -m xray.davis_eval --protocol click --seqs 30 --max-frames 50 --variant small
.venv/bin/python -m xray.davis_eval --protocol mask  --seqs 30 --max-frames 50 --variant small
```

`click`: one positive click per object on the first frame, at the interior point farthest from the boundary (what a
user does in the Studio). `mask`: first-frame ground-truth mask (standard semi-supervised protocol). Reports J (IoU),
F (boundary F-measure, 3 px tolerance), speed and peak memory per sequence. Results appear in the Benchmark Arena.

## 4 · Real footage and browser QA

Real clips are processed as short reduced-resolution excerpts and kept with all artifacts (private development notes). Results are judged by viewing original / result / reality map grids frame by frame and the
exported MP4s, not by metrics alone.

Browser QA drives the built dashboard in headless Chromium with Playwright (script kept outside the repo, in the session
scratchpad): open each workspace with a real project (zero console errors, zero failed requests), upload through the
file input, click-select with live SAM preview, delete and redo a wrong selection, one-click process with live progress,
**cancel a running task**, compare (wipe, side by side, 4× zoom), inspect a pixel, trace a frame in the Time Machine,
export a native-resolution MP4 and verify it with `ffprobe` (duration, frame count, size, colour tags, audio), and upload
an invalid file. Seven real bugs were found this way (development log, not published).

Type checks and build:

```bash
cd frontend && npx tsc --noEmit -p . && npm run build
```

## 5 · Phase II benchmark: DAVIS composites (known background)

```bash
.venv/bin/python -m xray.dcbench --engines v1,mem_dd,mem_dd_hyb --conds gt,sel --tag final --videos
```

Builds 12 composites from the local DAVIS copy (cached), runs each engine on exact (`gt`) and app-selected (`sel`) masks and
writes one JSON line per scene to stdout (and per-scene videos with `--videos`, shown in the Benchmark Arena). Variants for the
ablation ladder and calibration are listed in `xray/dcbench.py` (`MEM_VARIANTS`). A full round of 3 engines × 2 conditions
takes 30–40 min on the M4.

## 6 · Phase III: environmental impact benchmark

`python -m xray.envbench --tag p3_env5 --videos`: eight controlled scenes with exact ground truth for the person, their
shadow and their surface deformation (BENCHMARKS.md §7). Metrics: person PSNR, clean-plate / unresolved / generated share,
foreground leakage, false clean plate, shadow restored / leakage, deformation restored, environment PSNR, boundary PSNR,
flicker, protected-pixel and protected-shadow changes, unrelated pixels modified / harmed, runtime and peak memory.
Real footage: a private real-world test clip (never published) compared on identical masks, with V1, PURE, HYBRID, CLEAN
and CLEAN+ENV exported at native resolution (the Phase III report (not published)).
