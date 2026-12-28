<p align="center"><img src="docs/media/banner.svg" alt="PROJECT X-RAY: remove people from videos using information already captured in other frames" width="100%"></p>

# PROJECT X-RAY

**Remove people from videos using information already captured in other frames.**

Free. Local. Open source. · Tech Side Quest · Experiment 007 · **v0.1.0, experimental**

When someone walks through your shot, the background behind them is usually **not lost**. The camera saw it a second
earlier, or will see it a second later. X-RAY finds those moments, lines them up with the current frame and copies
back what was actually filmed. It doesn't ask an AI to imagine the missing background.

Every output pixel carries a **provenance record**: which frame it came from, how it was transformed, and how far the
engine trusts it. Places that no frame ever showed are **left visibly unresolved, not invented**, unless you explicitly
choose a mode that generates, and then they are labelled GENERATED.

> **X-RAY does not see through people.** It searches other frames for background that was visible at some point. If a
> spot was never visible, X-RAY can't recover it honestly. Results depend heavily on the footage: still cameras and
> people who keep moving work well; parallax, dense crowds and people who never move do not.

![X-RAY Studio](docs/screenshots/studio.png)

## Contents

[How it works](#how-it-works) · [Demonstration](#demonstration-rights-cleared) · [Install](#installation) ·
[Quick start](#quick-start) · [Modes](#reconstruction-modes) · [Architecture](#architecture) ·
[Workspaces](#the-six-workspaces) · [Hardware & performance](#hardware-and-measured-performance) ·
[Limitations](#known-limitations) · [Contributing](#contributing) · [Licences](#research-acknowledgements-and-licences)

## How it works

1. **You click the person.** SAM 2.1 small (46 M parameters, 184 MB) segments them and tracks the mask through the clip.
   You can also mark people to **protect**. Optionally, Grounding DINO finds every person.
2. **X-RAY measures the camera.** SIFT features and MAGSAC homographies register every frame to its neighbours, and
   each shot is classified: static, shake, pan, parallax.
3. **It searches time.** For each hidden pixel it looks for frames where that spot was visible and not covered by
   anyone, in **both** directions: past and future.
4. **It verifies before trusting.** Each candidate is reprojected into the current frame and checked against the
   visible surroundings. Sources that don't fit are rejected.
5. **It keeps the receipts.** Each pixel gets a category, a source frame, a source position and a reliability score.
   You can click any pixel in the Reality Inspector and see where it came from.

The reconstruction itself uses **no neural network**: it is geometry, robust statistics and bookkeeping. The models only
help you select what to remove.

## Demonstration (rights-cleared)

All media in this repository is **procedurally generated** (see [ASSET_LICENSES.md](ASSET_LICENSES.md)). Real stock
clips were used during development, but their redistribution rights couldn't be verified, so they aren't included.
Each strip shows: **input · ground truth · masked temporal median (a classic baseline) · X-RAY**.

**Works: static camera, one walker.** Exact reconstruction (the background was visible in other frames).
![static](docs/media/synthetic_s01_single_static.jpg)

**Works: no single clean frame exists.** Several walkers cover different parts at different times; every pixel is
recovered from *some* other moment.
![another moment](docs/media/synthetic_s06_no_clean_frame.jpg)

**Works: moving camera.** A median of unaligned frames smears (16.95 dB); X-RAY aligns frames first (47.26 dB).
![pan](docs/media/synthetic_s08_pan.jpg)

**Fails, honestly: the background is never visible.** The striped box never moves, so nothing behind it was ever filmed.
X-RAY leaves it as is: 64 % of the removal area is reported unresolved, 0 % is claimed.
![permanent](docs/media/synthetic_s12_permanent.jpg)

**Worse than the baseline: protected subject next to the removed one.** Here the plain masked median wins
(33.5 vs 30.9 dB); X-RAY picks up slight contamination near the protected person.
![protect](docs/media/synthetic_s03_protect.jpg)

**Fails: parallax and dynamic textures.** Near objects at a different depth (s11, 15.8 dB) and "water-like" moving
backgrounds (s19, 14 % of recovered pixels confidently wrong) break the one-plane-per-region geometry.
![parallax](docs/media/synthetic_s11_parallax.jpg)
![dynamic](docs/media/synthetic_s19_dynamic.jpg)

**Real footage.** On real stock clips (not redistributed), X-RAY recovered 98–99 % of a static street wall, 81–94 % of a
vehicle-mounted street pan and **only 10.9 % of a dense temple crowd**: the crowd is a failure, and HYBRID's generated
fill there is a visible smear. The numbers are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**The EP.007 reel** shows X-RAY on the maintainer's own private recording, which isn't published. In that one run,
12,725,076 pixel-frames were reconstructed, 73.02 % of them from **later** frames, with **0 generated** pixels. These are
figures for that clip only, not accuracy claims, and you can't reproduce them without the footage.

## Installation

**Tested:** macOS 27 on Apple M4 (16 GB), Python 3.13, end to end. **Unverified:** Linux, Windows, NVIDIA CUDA, Intel
Macs (unsupported). Detailed steps for each platform, CUDA, CPU-only use and troubleshooting:
[docs/INSTALLATION.md](docs/INSTALLATION.md).

You need **Python 3.13** (or [uv](https://docs.astral.sh/uv/), which fetches it for you), **FFmpeg** with libx264,
**Node.js 20+**, about **3 GB** of disk for the environment and models, plus space for your projects.

```bash
git clone https://github.com/Tech-Side-Quest/x-ray.git
cd x-ray
python3 scripts/setup.py          # .venv + pinned packages + SAM 2.1 small (184 MB, SHA-256 checked) + dashboard
python3 scripts/doctor.py         # diagnostics; paste this into issues
```

Optional models: `python3 scripts/fetch_models.py --people` (Grounding DINO, 933 MB, "remove all people") and `--lama`
(LaMa, 208 MB, HYBRID's labelled generative fill).

## Quick start

```bash
python3 scripts/start.py          # → http://127.0.0.1:8800   (stop: python3 scripts/stop.py)
```

1. **X-RAY Studio:** drop in a video (MP4/MOV/WebM/MKV, at most 4 GB; up to 450 frames are processed by default).
2. **Click** the person to remove. Use **−click** for parts that shouldn't be selected, **box** or **brush** for
   corrections. Add a **protected** subject if someone must stay.
3. **Propagate**, which tracks the masks through the clip.
4. **X-RAY · REMOVE**. AUTO picks an engine. Watch the progress; you can cancel.
5. **Reality Inspector:** check what was recovered, from where, and what is unresolved.
6. **Export** at native resolution, with the original audio.

A command-line interface for experiments:

```bash
.venv/bin/python -m xray.cli create clip.mp4 --preset balanced --start 3 --duration 5
.venv/bin/python -m xray.cli click <job> --frame 30 --x 290 --y 380      # or: people <job> --enable
.venv/bin/python -m xray.cli track <job>
.venv/bin/python -m xray.cli recon <job>                                 # PURE (default engine)
.venv/bin/python -m xray.cli cleanplate <job> --env                      # CLEAN PLATE + environmental restoration
.venv/bin/python -m xray.cli export <job> <run> --resolution native
```

## Reconstruction modes

| Mode | What fills the hole | Generates? | Best for |
|---|---|---|---|
| **AUTO** | classifies each shot and recommends one of the modes below | depends | start here |
| **PURE** | the nearest valid **observations** from other frames, reprojected and verified per pixel; never-observed pixels stay visibly unresolved | **never** | honest results on any camera motion |
| **HYBRID** | PURE first, then one background plate per shot whose holes are completed **once** (push-pull, or LaMa if installed) and reprojected | only if LaMa is installed and chosen; labelled GENERATED | small gaps that were never visible |
| **CLEAN PLATE** | whole regions from **one** verified, settled, empty moment of the clip | **never** in observed-only mode | still / nearly still cameras |
| **CLEAN PLATE + environment** | as above, plus the person's **impact**: cast shadows, dents, lingering marks | never | someone who sat, leaned or cast a shadow |
| **V1** | the original engine (kept for comparison) | no | benchmarks |

Each pixel is one of these categories:
- ORIGINAL
- RECOVERED · SAME POSITION
- RECOVERED · GEOMETRICALLY WARPED
- RECOVERED · MULTI-FRAME FUSION
- RECOVERED · LOW RELIABILITY
- CLEAN PLATE (same position / reprojected)
- BACKGROUND PLATE (unverified)
- INTERPOLATED
- GENERATED
- UNRESOLVED · NEVER OBSERVED
- UNRESOLVED · OBSERVED BUT UNRELIABLE

In strict mode, unresolved pixels keep the **original foreground**, and the export is tagged PARTIAL REMOVAL.
Details and maths: [docs/RECONSTRUCTION_MODES.md](docs/RECONSTRUCTION_MODES.md).

## Architecture

```mermaid
flowchart LR
  V[Video] --> I[Ingest<br/>ffprobe / ffmpeg]
  I --> S[Select + track<br/>SAM 2.1 small]
  S --> M[Masks<br/>remove · protect · exclude]
  I --> G[Geometry<br/>SIFT + MAGSAC<br/>shot classes]
  M --> A{AUTO}
  G --> A
  A --> P[PURE<br/>temporal memory]
  A --> H[HYBRID<br/>plate + labelled fill]
  A --> C[CLEAN PLATE<br/>+ environment]
  P --> R[Per-pixel provenance<br/>category · source · reliability]
  H --> R
  C --> R
  R --> E[Native export<br/>+ original audio]
  R --> W[Inspector · Time Machine<br/>Geometry Lab · Arena]
```

* **Temporal memory engine (PURE).** For every hidden pixel, a pool of its nearest valid observations in both time
  directions. Each source is aligned through the shot's homography chain, checked against rigid feature matches near the
  hole (a source drifting by more than 6 px is rejected) and gain-matched on the visible ring. The pool votes with a
  weighted mode. The result is graded by support, agreement and alignment into HIGH / MEDIUM / LOW; anything below that
  stays unresolved.
* **Clean Plate Engine.** Frames are registered onto a shot canvas of 8 px cells. A cell is a candidate if it is outside
  everyone's influence zone, settled, not in a cast shadow, and (with environment on) not still settling, such as a dent
  that is relaxing. A Viterbi pass picks one coherent moment per region, matching the target frame's **surface state**,
  not just the nearest time.
* **Geometry and moving cameras.** Identity transforms for static shots, so pixels are copied, not resampled. Otherwise
  masked SIFT → USAC-MAGSAC homographies with strict acceptance, up to three planes, and optional verified DIS-flow
  refinement. Evidence never crosses a scene cut. Depth (true parallax handling) is **not** implemented.
* **Environmental restoration.** Shadows are found as darker-but-same-chromaticity regions near the person, and surface
  changes (dents, creases) as changes that appear during contact. Both are restored from clean moments, never generated.

Full description: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## The six workspaces

| | |
|---|---|
| **01 X-RAY Studio**: upload; click / box / brush selection with live SAM preview; remove and protect roles; propagate; AUTO; progress with cancel; export. | ![](docs/screenshots/studio.png) |
| **02 Comparison Studio**: any two layers of any runs side by side, as a wipe or flicker, with linked zoom. | ![](docs/screenshots/compare.png) |
| **03 Time Machine**: which moments of the video supplied which hidden pixels, for one frame. | ![](docs/screenshots/timemachine.png) |
| **04 Geometry Lab**: shot classification, camera trajectory, feature matches, residual (parallax) motion, mosaic. | ![](docs/screenshots/geometry.png) |
| **05 Reality Inspector**: reality / reliability / temporal-source maps; click any pixel for its provenance (source frame, transform, reliability, "generative: no/yes"). | ![](docs/screenshots/inspector.png) |
| **06 Benchmark Arena**: 19 synthetic scenes with exact ground truth, composite rounds, run a quick benchmark. | ![](docs/screenshots/bench.png) |

The **reliability** score is a heuristic: a product of alignment, sharpness, edge distance, agreement and support. It
is **not a calibrated probability**. Even HIGH pixels can be wrong: on DAVIS composites, 3.4 % of HIGH pixels were off
by more than 30 levels.

## Hardware and measured performance

Measured on **one machine**: MacBook Air, Apple M4, 16 GB, PyTorch MPS. Other hardware is untested, and
[hardware reports](https://github.com/Tech-Side-Quest/x-ray/issues/new?template=hardware_report.yml) are very welcome.

| Step | Measured |
|---|---|
| SAM 2.1 small tracking | ≈ 0.6–1.1 s per frame per object |
| "Remove all people" (Grounding DINO + SAM) | ≈ 1.5 s per frame at 960 px |
| PURE, BALANCED | 37–400 s for 150–293 frames at 540–960 px |
| CLEAN PLATE + environment | ≈ 6.5 min for 420 frames at 960×540, ≈ 2.7 GB peak memory |
| Synthetic suite, V1 engine | 23 fps at 640×360 |

Minimum, untested below these: 16 GB RAM, 3 GB free disk plus about 0.5–3 GB per project. Without a GPU, tracking runs
on the CPU and is much slower (untested).

## Known limitations

* **Parallax** (near objects at different depths with a moving camera): no depth model yet, so those sources are
  rejected and pixels stay unresolved.
* **Dense crowds**: the background behind most people is never visible (10.9 % observed on a temple crowd).
* **People who never move**: nothing to recover; only HYBRID can fill the area, and that is generated.
* **Dynamic backgrounds** (water, foliage, screens): borrowed pixels are from a different moment and can be confidently
  wrong.
* **Shadows and environmental effects** are handled for still cameras only (CLEAN PLATE + environment), conservatively,
  and not universally: long low-sun shadows can be missed.
* **Confidence is not calibrated** on real footage. Coverage ("% observed") is **not** a measure of visual accuracy.
* A clean plate is **another moment**: it shows what the area looked like then, not proof of what it looked like now.

Measured details for each item: [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) ·
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Contributing

> Is it perfect? No. That's why it's open source. Break it, experiment with it, improve it. Let's build something better together.

* **Report failures.** The [reconstruction failure template](https://github.com/Tech-Side-Quest/x-ray/issues/new?template=reconstruction_failure.yml) asks
  for the details we need. Only attach footage you have the right to share.
* **Hardware reports** for Linux, Windows, CUDA and other Macs.
* **Good first contributions:** a full synthetic benchmark of the current default engine; Windows/Linux validation;
  low-memory settings.
* **Research directions:** depth-aware geometry for parallax; foreground contamination; a generated fallback that stays
  temporally consistent; confidence calibration on real footage.

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).

```bash
.venv/bin/python -m pytest -q -rs       # the whole suite runs offline, no model weights or datasets needed
```

## Research acknowledgements and licences

X-RAY combines established techniques; it doesn't claim to have invented them. The closest prior work is Granados et
al., *Background Inpainting for Videos with Dynamic Objects and a Free-moving Camera* (ECCV 2012), along with Wexler et
al. (2007) and Huang et al. (2016). Feature matching, robust estimation, optical flow and interpolation come from Lowe,
Fischler & Bolles, Barath et al., Kroeger et al. and Gortler et al.

X-RAY's own contributions are:
- per-pixel provenance with categories that never count generated pixels as recovered;
- strict "unresolved stays visible" behaviour;
- clean-plate selection by **scene state** (including still-settling rejection);
- environmental-impact restoration;
- the inspection tools.

Full references: [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md).

* **Code:** MIT, see [LICENSE](LICENSE). The MIT licence covers X-RAY's code only, **not** the models, datasets or
  footage.
* **Models** (downloaded separately, never bundled): SAM 2.1, Grounding DINO and LaMa are all Apache-2.0. See
  [MODEL_LICENSES.md](MODEL_LICENSES.md), including the training-data caveat.
* **Software dependencies:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* **Media and datasets:** [ASSET_LICENSES.md](ASSET_LICENSES.md). DAVIS 2017 is optional and non-commercial, and you
  download it yourself.
* ProPainter (non-commercial) was used only as an external research comparison. It is not part of X-RAY.

Built by Tech Side Quest. Small models. Massive possibilities.
