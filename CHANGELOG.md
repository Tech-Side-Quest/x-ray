# Changelog

## Unreleased
- Added `low_memory` preset (`long_side=480`, `pool=4`, `batch=6`, `max_frames=48`, `direct=False`, `local=False`, `thin_far=True`) for 8 GB machines (#4). On a 10 s 720p synthetic `ffmpeg testsrc` clip (300 frames, Apple M4 16 GB, macOS 27.2), peak RSS dropped from 2220.1 MB (`balanced`) to 576.9 MB (`low_memory`).

## v0.1.0 (Experimental): 2026-12-28

First public release, introduced in Tech Side Quest EP.007. **Experimental: results vary a lot with the footage.**

### Engines
* **PURE** temporal memory engine: every hidden pixel is filled from its nearest valid observations in other frames,
  geometrically reprojected and checked; anything never observed is left visibly unresolved.
* **HYBRID**: PURE, then one background plate per shot. Plate holes are completed once (push-pull, or LaMa if installed)
  and reprojected. Those pixels are labelled PLATE / INTERPOLATED / GENERATED.
* **CLEAN PLATE** (still cameras): whole regions are restored from one verified, settled empty moment. Optional
  **environmental restoration** covers shadows, dents and lingering marks.
* **AUTO** classifies each shot and recommends an engine.
* **V1** (the original engine), kept for comparison.

### Studio
X-RAY Studio, Comparison Studio, Time Machine, Geometry Lab, Reality Inspector (per-pixel provenance), Benchmark Arena,
and native-resolution export with the original audio.

### Release audit (changes since the EP.007 recording build)
* Security: state-changing requests from other origins are refused (CSRF via `Origin` / `Sec-Fetch-Site`).
* Security: project, run and benchmark IDs and file names are validated against ASCII allow-lists, which also rejects
  Windows backslash traversal.
* Malformed IDs return HTTP 400 instead of 500.
* Missing model weights give a clear message with the exact `fetch_models.py` command (HTTP 503), not a stack trace.
* New `scripts/setup.py`, `doctor.py`, `fetch_models.py` (pinned revisions + SHA-256), and cross-platform `start.py` /
  `stop.py`.
* The DAVIS dataset path is configurable (`XRAY_DAVIS`). Without DAVIS, the environmental benchmark and its tests use a
  procedural figure, so the whole test suite runs on a fresh clone.
* `python-multipart` 0.0.22 → 0.0.31 (five advisories on multipart/form parsing; uploads use it).
* Windows: the engine no longer imports the Unix-only `resource` module (it failed to import on Windows; found by the
  first CI run). Peak memory is now correct on Linux (`ru_maxrss` is KiB there, it was reported 1024× too small).
* 28 new regression test cases for the above (83 tests in total; all run without model weights or datasets).

### Known limitations
See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md). In short: parallax, dense crowds, permanently hidden
backgrounds and dynamic textures (water, foliage) still fail; confidence is a heuristic, not a calibrated probability.
Only macOS on Apple Silicon (M4) has been tested end to end.
