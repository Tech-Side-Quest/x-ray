# PROJECT X-RAY: architecture

The formulas for weights, confidence and clean-plate selection are in [RECONSTRUCTION_MODES.md](RECONSTRUCTION_MODES.md). Measured limits: [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

X-RAY removes people and objects from video by **recovering the background from other moments of the same video**.
Generation is an explicit, labelled, opt-in fallback. Every output pixel carries provenance: where it came from, how it
was transformed, and how far the engine trusts it.

```
 upload ─► A ingest ─► B segment ─► C track ─► masks ─► D classify shot ─► E/F geometry ─► G retrieve ─► H fuse ─► I composite ─► J unresolved
           (ffmpeg)    (SAM 2.1)    (SAM 2.1     (remove /   (cuts, static,     (SIFT +          (evidence-   (robust     (strict:       (flag, or
                       GDINO        video)       protect /    shake, pan,        MAGSAC homog.,   driven set   weighted    original       labelled
                       people)                   exclude)     parallax)          planes, flow)    cover)       mode)       elsewhere)     fallback)
                                                                                                                           │
                                                              provenance per pixel: category · source frame · source xy · weights · reliability
```

## Process model

| Piece | File | Notes |
|---|---|---|
| HTTP API + static dashboard | `xray/server.py` | FastAPI on **127.0.0.1:8800** only; Host-header check (403 for anything but `127.0.0.1`/`localhost`); cross-origin POST/DELETE refused (`Origin`, `Sec-Fetch-Site`); ASCII allow-lists for ids and file names; every error message is scrubbed of local paths. |
| Task queue | `server.py` (`Task`, `submit`, `_worker`) | One worker thread (GPU/MPS work is serialised), bounded queue (6), states `queued → running → done / error / cancelled`, real progress (`stage`, `done/total`), cooperative cancellation (`cancel()` checked per frame / per chunk). Progress is pushed to the browser over SSE (`/api/events`). |
| Project ("job") store | `xray/job.py` | One directory per project under `data/jobs/<id>/`. Intermediates are cached and reused: decoded frames, object tracks, people masks, final masks, geometry, runs. Changing masks invalidates geometry automatically. |
| Dashboard | `frontend/` | React 19 + TypeScript + Vite. Built into `frontend/dist` and served by the same FastAPI process. No external requests (fonts are bundled). |
| CLI | `xray/cli.py` | Same pipeline for experiments; `create` links local footage instead of copying it. |

### Project directory (all git-ignored)

```
data/jobs/<id>/
  input.<ext>          uploaded file (CLI: symlink)        meta.json   probe + processing settings + timestamps
  frames/00000.jpg     decoded processing frames (q2)      objects.json selections, prompts, roles, auto-people flag
  masks/obj_N.npz      tracked object masks (bit-packed)   masks/people.npz + people_labels.npz  person union + instance ids
  masks/final.npz      remove / exclude / protect          geometry.json  pairs, chain, shots, classification
  runs/<rid>/out/      reconstructed frames (JPEG q95)     runs/<rid>/prov/*.npz  per-pixel provenance
  runs/<rid>/frames.json per-frame engine log              runs/<rid>/summary.json coverage, histograms, timings, peak RSS
  runs/<rid>/tm/       Time-Machine traces (on demand)     exports/  clean MP4s      diagnostics/  diagnostic MP4s
```

## Stage by stage

**A · Ingestion** (`video.py`). `ffprobe` reads rotation (display matrix), frame rate, variable-frame-rate hints, HDR
transfer, audio streams, and picks the first real video stream (attached cover pictures are skipped). One `ffmpeg` pass
decodes the selected range with a `select` stride, rotates, scales to the processing size (`fast` 640 / `balanced` 960 /
`high` 1280 px long side), converts with the source colour matrix to BT.709 and records real presentation timestamps
(`showinfo`). HLG/PQ sources are processed as SDR (this ffmpeg build has no `zscale`, so no true tone-mapping; documented).

**B · Segmentation** (`segment.py`). SAM 2.1 **Hiera-small** (fp16 on MPS) from click/box prompts, positive and negative
points, and brush-corrected masks (a corrected mask becomes a mask prompt). "Remove all people" runs Grounding DINO
base (`"person. pedestrian. motorcyclist. cyclist."`, box NMS) and turns each box into a SAM mask; instances are stored
as a label map so protection can act per person.

**C · Tracking** (`segment.track`). SAM 2.1 video propagation forward and backward from every prompted frame, in chunks
of 90 frames with mask hand-off (bounded memory), video frames on CPU, state on the accelerator.

**Masks** (`job.build_masks`). `remove = dilate(selected ∪ people − protected instances) − protect`;
`exclude = dilate(remove ∪ protect ∪ every detected person)`. Excluded pixels are never used as evidence. A detected
person overlapping a protected subject (±2 frames) *is* that subject: never removed, added to the protect mask.

**D · Shot classification** (`geometry.detect_cuts`, `geometry.classify`). Colour-histogram cut detection; per shot:
static, minor shake, rotation, pan/translation, significant parallax (residual flow after the homography), dynamic
background, insufficient visibility, unreliable registration. Evidence never crosses a cut.

**E/F · Geometry** (`geometry.py`).
* Static shots get identity transforms (pixels are copied, not resampled: category *same position*).
* Level 1: masked SIFT (2,500 features, ratio 0.78) → USAC-MAGSAC homography; accepted only with ≥24 inliers, inlier
  ratio ≥0.25, RMS ≤2.5 px and sane corner motion. Direct pair first, otherwise chained through the shot reference.
* Level 2: up to three planes by sequential RANSAC (piecewise-planar layers), and optional DIS optical-flow refinement
  that is kept only when it lowers the alignment error by more than 8 % (skipped when the homography is already good).
* Level 3 (depth) is not implemented: see KNOWN_LIMITATIONS.md.

**G · Temporal evidence retrieval** (`reconstruct._retrieve`). Every frame of the shot is scored by a cheap
low-resolution visibility test (its exclusion mask warped into the target). Sources are chosen greedily to cover each
hidden pixel `target_support` times, with a proximity tie-break that is **damped near already-chosen frames**
(temporal diversity: adjacent frames repeat the same transient content). If planned sources are rejected or fail
alignment, retrieval **re-plans** for the still-uncovered pixels, skipping frames already tried.

**H · Confidence-aware fusion** (`Reconstructor.frame`). Each source is warped, colour-matched on a ring around the hole
(per-channel gain), and rejected if the ring still disagrees (median error > 28/255). Surviving observations vote with a
**weighted mode** (tolerates > 50 % outliers), a near-plane z-buffer rule for layered sources, and an agreement margin.
Selection is spatially coherent (box-filtered scores), seams are hidden by push-pull offset diffusion.

Reliability (0..1, stored per pixel) = alignment score × sharpness × distance to the source's own mask edge × agreement
ratio × support × (0.5 + 0.5·margin). It is a heuristic score, **not a calibrated probability**, and the UI says so.

**I · Compositing** (`render.export_clean`). Exports re-decode the source at native resolution and replace **only** the
dilated removal region with the upscaled reconstruction (the mask is dilated by one processing pixel to cover anti-aliased
edges; outside it every native pixel is the original decode). Default edge (Final Quality Pass): background-only inward
blending (`edge_blend`): within 2 processing px inside the edge, the original returns only where it agrees with the
reconstruction (the mask's background margin), plus a ±10-level offset membrane measured on those pixels. The removed subject
disagrees and is never blended back. `--edge hard` gives the previous hard edge. Duration, frame count, resolution, orientation,
frame rate and audio are preserved; colour is tagged BT.709 (primaries, transfer, matrix, limited range).

**J · Unresolved regions.** Pixels no frame ever showed are `UNRESOLVED · NEVER OBSERVED`; pixels whose only evidence was
rejected are `UNRESOLVED · OBSERVED BUT UNRELIABLE`. Strict mode (default) leaves the original footage there.
Optional fallbacks: push-pull interpolation (`INTERPOLATED`) or LaMa inpainting (`GENERATED`, ONNX, per connected
component). Fallback pixels are never counted as recovered.

## Phase II: temporal memory engine (`xray/memory.py`, default) and HYBRID (`xray/plate.py`)

V1 (`xray/reconstruct.py`) picks a few source frames per region and blends them. The memory engine instead keeps, for every
hidden pixel, a pool of its nearest valid observations in time (both directions) and decides per pixel:

1. **Regions.** Spatially separate holes are solved independently (own ROI, ring, alignment, geometric verdict).
2. **Candidates, nearest first,** in batches. Each source is aligned by the composed chain; in each time direction the chain is
   probed against rigid (fundamental-matrix) feature matches near the hole and trusted until it drifts. Beyond that, the direct
   pairwise homography (and in CINEMATIC a local APAP warp) competes, and the alignment with the clearly lower rigid residual
   wins. A source whose residual exceeds 6 px is rejected (its pixels become UNRELIABLE, not NEVER OBSERVED); matches on the
   motion-foreground mask are ignored. Matching runs in a canonical direction and every RANSAC call is seeded per pair, so
   results do not depend on processing order.
3. **Validity.** A source pixel counts only if it is outside that frame's exclusion and motion masks by at least 3 px.
4. **Fusion.** Weighted mode of the pool (weight = temporal kernel × alignment score × edge distance), then the mean of the
   agreeing cluster; a per-source photometric gain and a seam correction from the visible ring.
5. **Confidence** = support (1 − 0.5ⁿ agreeing) × consistency × alignment: HIGH ≥ 0.6, MEDIUM ≥ 0.5, LOW ≥ 0.15 (shown,
   labelled), below that unresolved. Conflicting observations without a clear winner are UNRELIABLE.
6. **Optional temporal bridge** (off): one-frame gaps filled from agreeing neighbour recoveries, labelled LOW.

HYBRID builds one background plate per shot in reference coordinates from all observed pixels, completes the plate's holes
once (LaMa, or push-pull), and reprojects it only into pixels the evidence pass left unresolved: PLATE where the plate was
observed, GENERATED where LaMa filled it, INTERPOLATED outside the plate canvas. A HYBRID run can reuse an identical PURE run
(same engine, settings, masks and geometry, checked by signature) and then costs only the plate.

## Phase III: CLEAN PLATE and environmental restoration (`xray/cleanplate.py`, `xray/scene.py`)

For a still or nearly still camera, removing a person is not the same as removing their effect on the scene: a cast
shadow, a dented or creased mat, or a fold they left behind all stay in the footage. CLEAN PLATE replaces whole affected
regions with ONE coherent patch from a real moment when that area was empty and settled. It doesn't pick pixels one by
one.

1. **Scene classification** (`scene.py`): from the existing geometry (corner displacement, step size, residual flow,
   registration success, excluded/dynamic share) each shot is classed stationary, minor shake, rotation/panning,
   translation with parallax or complex dynamic. Together with clean-plate availability this gives the AUTO
   recommendation: CLEAN PLATE for still cameras with ≥ 50 % availability, otherwise PURE (CINEMATIC for parallax), and
   HYBRID only if generated pixels are allowed.
2. **Discovery** (both directions, the whole shot): frames are registered on a 1/4-scale shot canvas cut into cells of 8
   processing px. A cell of frame s is a candidate if (a) it is outside every person's influence zone (exclusion + motion,
   grown by 0.22 × median person height, 10–40 px), (b) it is settled (mean change to ±1..3 frames ≤ 5 levels),
   (c) at least 4 frames have passed since a removed person's zone last touched it, and (d) it is not a cast shadow: within
   1.5 person heights of anyone, a cell darker than its usual lit state (75th percentile) with unchanged chromaticity is
   rejected. With environmental restoration, (e) a candidate that later changes by itself (more than 6 levels after
   exposure correction, with no removed person touching it in between) was still settling, for example a relaxing dent,
   and is rejected: the settled state is the reference. Users can restrict candidates to frames they approve
   (`manual_sources`). Each frame's exposure is measured once (per-channel median ratio to the per-pixel temporal
   median on background valid in ≥ 90 % of frames) and is the only gain used during selection.
3. **Selection** (Viterbi per shot): cost = ring state error (gain-corrected difference between the target frame and
   the candidate on valid cells around the region, so the plate's surface state matches the target frame, for example
   the mat folds) + coverage penalty + time distance + a post-contact penalty, plus a switch cost whenever the moment
   changes. Up to 3 levels cover cells the earlier levels could not, and a per-component residual pass judges each
   leftover piece on its own ring. With environmental restoration, the person area is planned first, exactly as without
   it, and the surroundings fill only what that plan left open. Person cells that only ever had still-settling views get a third pass that may use them (a settling floor is still an observation; the surroundings never use one).
4. **Environmental impact** (env on): the region searched is the person, their influence zone over the last 45 frames
   and 0.8 person heights around their current position. The disturbance is the blurred max-channel difference between
   the frame and the gain-corrected plate, tolerant to ±1 px of misregistration. Components with seeds above 16 levels,
   grown above 8.8, within half the influence radius of the removed person are theirs. Components that only continue a
   previous frame's disturbance are lingering. Anything touching a protected subject or an unrelated mover is never
   attributed: only motion blobs that never reach the removed person's zone count as "other", so a person's own moving
   shadow stays theirs. Oversized components are trimmed to the pixels nearest the person. A 2-of-3 temporal vote
   stabilises the mask, and each pixel is classed shadow (darker, same hue) or surface.
5. **Compositing:** pixel-level soft layer weights (cell masks blurred by σ 8 px, gated by the source's own background
   mask), a per-moment gain = the frames' exposure ratio, refined by at most ±3 % on pixels outside every influence zone where
   plate and frame already agree (median-smoothed over ±6 frames), and a push-pull seam offset (±12). Restored environment gets a soft 1.6 px outer
   edge, while alpha stays 1 inside the person mask, so the removed person is never blended back. Person pixels just outside every chosen moment's cells take the first moment of that frame that shows background
   there. Person pixels without any plate come from a base run (PURE, or HYBRID if allowed) with its own categories. Environment pixels without a plate
   stay original.
6. **Honesty:** a clean plate is a genuine observation of another moment, chosen because the surroundings matched. It
   is not proof of how the area looked at the target time. The Inspector says so for every clean-plate pixel.

Clean runs store `prov["env"]` (0 none, 1 person, 2 shadow, 3 surface, 4 lingering, 5 drawn by hand) in addition to the
usual provenance. The native export re-takes plate detail from the native-resolution source frames (`NativePlates`).

## Pixel provenance

| code | category | meaning |
|---|---|---|
| 0 | ORIGINAL FOOTAGE | untouched pixel |
| 1 | RECOVERED · SAME POSITION | copied from another frame at the same coordinates (static camera) |
| 2 | RECOVERED · GEOMETRICALLY WARPED | reprojected from one frame (resampled) |
| 3 | RECOVERED · MULTI-FRAME FUSION | robust blend of agreeing observations |
| 4 | RECOVERED · LOW RELIABILITY | recovered, reliability < 0.45 |
| 5 | UNRESOLVED · NEVER OBSERVED | no frame shows this background |
| 6 | UNRESOLVED · OBSERVED BUT UNRELIABLE | evidence existed but was rejected / reliability < 0.18 / alignment failed |
| 7 | FALLBACK · CLASSICAL INTERPOLATION | push-pull fill (opt-in) |
| 8 | FALLBACK · GENERATIVE INPAINTING (LaMa) | generated (opt-in) |
| 9 | FALLBACK · BACKGROUND PLATE (UNVERIFIED) | HYBRID plate pixel (observed somewhere in the shot, not verified for this frame) |
| 10 | CLEAN PLATE · DIRECT OBSERVATION | copied from one clean, settled moment at the same position (no resampling) |
| 11 | CLEAN PLATE · GEOMETRICALLY REPROJECTED | from one clean, settled moment, reprojected by the shot homography |

Per pixel and frame `prov/*.npz` stores: category, reliability (uint8), dominant and second source frame, their weights,
number of agreeing observations, and the source coordinates. `frames.json` stores the per-source log (transform, plane,
inliers, RMS, ring error, gain, status / rejection reason). The Reality Inspector reads only these files.

## Dashboard workspaces

| Workspace | Reads |
|---|---|
| 01 X-RAY Studio | upload, selection (click ± / box / brush ±, remove / protect, auto-people), propagate, AUTO / CLEAN PLATE / PURE / HYBRID, camera stability + clean-plate candidate timeline, plate-source frames, drawn affected areas, IMPACT (person / shadow / surface / lingering) and PLATE views, split against any run (restoration on/off), export |
| 02 Comparison Studio | any two layers (original, result, masks, reality, reliability, temporal source) of any runs: side by side, wipe, flicker, linked zoom |
| 03 Time Machine | re-runs one frame with tracing; per-source "what it can see", contribution and cumulative coverage |
| 04 Geometry Lab | shot classification, trajectory, per-pair registration, feature matches, residual motion, background mosaic |
| 05 Reality Inspector | reality / reliability / temporal-source maps, click-a-pixel provenance, coverage statistics, diagnostic videos |
| 06 Benchmark Arena | synthetic results with ground truth, DAVIS segmentation/tracking results, run a quick benchmark |

## Performance controls

Presets differ in real work (processing size, number of sources, planes, support) and are measured in [BENCHMARKS.md](BENCHMARKS.md).
Memory is bounded: frames are held at processing size, tracking is chunked, the server keeps at most two projects in
an LRU, and the benchmark keeps only one preview frame per method.
