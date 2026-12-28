# Benchmarks

> **Three kinds of numbers live here, and they are not interchangeable.**
>
> | kind | reproducible from this repository? |
> |---|---|
> | **Synthetic** scenes (`xray/synth.py`, `xray/envbench.py` with the procedural figure): exact ground truth | **Yes.** Fully procedural, no downloads. |
> | **DAVIS 2017** segmentation and DAVIS composites (§2, §5, §7 as published) | Only after you download DAVIS yourself (research licence; see ASSET_LICENSES.md). |
> | **Real clips** (§3, §6, and the EP.007 demonstration below): third-party stock footage and the maintainer's private recordings | **No.** The footage is not redistributed (rights unverified or private). These are reported observations, not reproducible benchmarks. |
>
> "Observed" / "recovered" coverage is the share of removed pixels that were filled with pixels seen in other frames. It is
> **not** a measure of visual accuracy: an observed pixel can still be wrong (misalignment, a different moment). Accuracy
> (PSNR, false-confident rate) is only measurable where ground truth exists, i.e. on synthetic and composite scenes.


Hardware: Apple M4, 16 GB unified memory, PyTorch MPS. Several jobs often ran at the same time during development,
so the speeds below are conservative. Each section says whether the machine was busy.

## 1 · Synthetic suite (known ground truth)

**Engine:** these rows are the **V1 engine** (`xray/reconstruct.py`, bench method `xray`), measured 2026-12-26. The Phase II
memory engine (the app's default since then) was only benchmarked on subsets of these scenes (4–8 scenes; see §5 for the
DAVIS composites). A full 19-scene run of the current default (`--methods mem`) has not been published yet: a good first
contribution. Reproduce: `python -m xray.bench --tag mine --methods naive_median,masked_median,nearest,xray,mem` (fully procedural, no downloads).

### Run `v4` · T=72 · 640×360 · 2026-12-26 08:40:06

| method | mean PSNR obs (dB, exact capped at 60) | mean recovered | mean false-confident | mean temporal | mean fps |
|---|---:|---:|---:|---:|---:|
| naive_median | 31.81 | 100.0% | 34.70% | 5.18 | 76.7 |
| masked_median | 31.15 | 96.3% | 27.71% | 5.25 | 24.0 |
| nearest | 37.97 | 91.0% | 6.76% | 4.49 | 42.1 |
| xray_1plane | 40.07 | 88.6% | 2.49% | 4.56 | 17.3 |
| xray_noflow | 40.13 | 89.4% | 2.07% | 4.67 | 20.0 |
| xray | 40.12 | 89.4% | 2.04% | 4.67 | 23.2 |
| xray_interp | 42.98 | 89.4% | 2.04% | 2.99 | 10.5 |

#### psnr_observable

| scene | naive_median | masked_median | nearest | xray_1plane | xray_noflow | xray | xray_interp |
|---|---:|---:|---:|---:|---:|---:|---:|
| s01_single_static | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** |
| s02_multi_static | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** |
| s03_protect | 29.93 | **33.48** | 25.18 | 30.85 | 30.85 | 30.85 | 31.23 |
| s04_crossing | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** |
| s05_partial_visibility | 17.11 | 32.29 | 32.18 | 31.16 | 31.16 | 31.16 | **40.12** |
| s06_no_clean_frame | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** | **exact** |
| s07_shake | 24.22 | 24.27 | 44.13 | **44.87** | **44.87** | **44.87** | **44.87** |
| s08_pan | 16.67 | 16.95 | 43.92 | 47.26 | 47.26 | 47.26 | **47.30** |
| s09_rotation | 21.34 | 21.14 | 44.28 | **44.95** | **44.95** | **44.95** | **44.95** |
| s10_translation | 17.42 | 17.63 | 42.77 | **43.80** | **43.80** | **43.80** | **43.80** |
| s11_parallax | 14.89 | 15.11 | 14.87 | 15.12 | 15.72 | 15.76 | **17.65** |
| s12_permanent | **exact** | 27.88 | 27.88 | 27.88 | 27.88 | 27.88 | 30.00 |
| s13_identity | 16.62 | 16.43 | 17.38 | 16.64 | 16.99 | 16.97 | **20.77** |
| s14_blur_noise | 16.67 | 16.96 | 28.59 | 29.41 | 29.41 | 29.41 | **29.42** |
| s15_exposure | 19.55 | 18.80 | 21.30 | 45.05 | 45.14 | 45.05 | **46.53** |
| s16_scene_cut | 17.02 | 17.28 | 70.09 | **72.09** | **72.09** | **72.09** | **72.09** |
| s17_low_texture | 40.28 | 40.64 | 10.61 | 10.61 | 10.61 | 10.61 | **45.80** |
| s18_repetitive | 27.80 | 27.88 | 44.59 | **49.61** | **49.61** | **49.61** | **49.61** |
| s19_dynamic | 24.88 | **25.08** | 23.71 | 24.04 | 24.15 | 24.15 | 24.51 |

#### false_confident_rate

| scene | naive_median | masked_median | nearest | xray_1plane | xray_noflow | xray | xray_interp |
|---|---:|---:|---:|---:|---:|---:|---:|
| s01_single_static | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s02_multi_static | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s03_protect | 1.75% | **0.47%** | 4.05% | 1.92% | 1.92% | 1.92% | 1.92% |
| s04_crossing | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s05_partial_visibility | 55.46% | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s06_no_clean_frame | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s07_shake | 6.22% | 5.74% | 0.07% | **0.05%** | **0.05%** | **0.05%** | **0.05%** |
| s08_pan | 77.48% | 75.42% | 0.09% | **0.01%** | **0.01%** | **0.01%** | **0.01%** |
| s09_rotation | 23.79% | 23.03% | 0.07% | **0.05%** | **0.05%** | **0.05%** | **0.05%** |
| s10_translation | 66.49% | 65.54% | 0.11% | **0.07%** | **0.07%** | **0.07%** | **0.07%** |
| s11_parallax | 85.15% | 82.99% | 42.76% | 21.52% | 17.67% | **17.35%** | **17.35%** |
| s12_permanent | 59.21% | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s13_identity | 77.15% | 77.97% | 21.33% | 5.10% | 1.47% | **1.22%** | **1.22%** |
| s14_blur_noise | 77.75% | 75.43% | 3.94% | **3.86%** | **3.86%** | **3.86%** | **3.86%** |
| s15_exposure | 41.52% | 41.64% | 33.10% | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s16_scene_cut | 63.20% | 54.52% | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s17_low_texture | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s18_repetitive | 5.80% | 5.73% | **0.00%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** |
| s19_dynamic | 18.30% | 18.03% | 22.98% | 14.75% | **14.30%** | **14.30%** | **14.30%** |

**How to read it.** PSNR is measured only on pixels whose true background was visible in some other frame
("observable"). Pixels left unresolved count with the original footage still in them, so leaving a hole costs
quality. *False-confident* is the share of pixels labelled as confidently recovered (same position, warped or multi-frame fusion; low-reliability pixels are excluded) whose error is above 30/255. It is the number
that punishes made-up content. Pixels that were never visible are excluded from PSNR, so inventing them can never
raise the score; `unobservable_flagged` reports whether they were labelled honestly.

## 2 · DAVIS 2017 val · segmentation and tracking (SAM 2.1 small)

| protocol | sequences | frames | J (IoU) | F (boundary) | J&F | speed | peak RSS |
|---|---:|---:|---:|---:|---:|---|---:|
| one click per object on frame 0 | 30 | ≤50 | **0.759** | **0.759** | **0.759** | ~1.05 frames/s per object (busy machine) | 952 MB |
| ground-truth mask on frame 0 (standard semi-supervised) | <!-- DAVIS_MASK --> | | | | | | |

Worst with one click: paragliding-launch 0.30, lab-coat 0.34, kite-surf 0.35, mbike-trick 0.38 (thin, small or
multi-part objects, where a single click is ambiguous). Best: car-roundabout 0.99, car-shadow 0.98, cows 0.98.
In the app, users correct with −clicks and brush strokes, so the one-click number is a lower bound.
Raw data: `data/bench/davis/*.json`.

## 3 · Real clips (no ground truth: share of removed pixels recovered from other frames)

_Third-party stock clips, processed locally; not redistributed and not reproducible from this repository. V1 engine._

| clip (job) | camera | res | frames | run | observed | never observed | observed, unreliable | time | fps | peak RSS |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| archway stock clip walker | minor shake | 540 | 288 | v1 run (failure) | 65.7 % | 28.3 % | 6.0 % | 69 s | 4.2 | 2477 MB |
| | | | | v2 run | 99.9 % | 0.0 % | 0.1 % | 33 s | 8.7 | 1652 MB |
| pedestrian wall, 4K HLG | static | 360 | 150 | fast, no re-plan run | 83.3 % | 15.6 % | 1.1 % | 7.6 s | 19.7 | 1242 MB |
| | | | | fast + re-plan run | 91.2 % | 7.4 % | 1.4 % | 10.4 s | 14.4 | 518 MB |
| | | | | balanced + re-plan run | 98.2 % | 0.3 % | 1.5 % | 16.1 s | 9.3 | 739 MB |
| Brooklyn, all people | pan, 288 px drift | 960 | 150 | balanced run | 94.0 % | 0.0 % | 6.0 % | 48 s | 3.1 | 1047 MB |
| urban explorer, protect + all people | handheld follow, 8.8° roll | 960 | 204 | before protect fix run | 65.2 % | 0.2 % | 34.5 % | 166 s | 1.2 | 2382 MB |
| | | | | protect-by-person run | 77.8 % | 0.3 % | 21.9 % | 173 s | 1.2 | 2443 MB |
| Senso-ji, protect couple + all people | walking, dense crowd | 960 | 150 | run | **25.8 %** | **64.8 %** | 9.4 % | 729 s | 0.21 | 3068 MB |
| synthetic demo | static | 960 | 96 | balanced run | 99.8 % | 0.0 % | 0.2 % | 53 s | 1.8 | 802 MB |

Reconstruction times only; tracking and detection are listed below.
Unresolved pixels are left as the original footage and shown red in the provenance view.

## 4 · Stage speeds

| stage | speed | notes |
|---|---|---|
| SAM 2.1 small propagation | ~1 frame/s per object at 960 px (busy) | encoder 0.26 s/frame; tiny 0.22 s but fails on clicks (dance-twirl J 0.34 vs 0.89); base+ 0.67 s |
| person detection (Grounding DINO base + SAM boxes) | 1.5 s/frame idle, 6.8 s/frame busy | Dense temple crowd (stock clip): 1016 s for 150 frames (23 people/frame) |
| geometry analysis (SIFT + MAGSAC) | 7.6 s for 96 frames at 960 px; 28.9 s for a marketplace stock clip (fast, stride 2) | |
| export, native 4K, 150 frames | 14.3 s | H.264, BT.709 tagged, audio copied |

## 5 · Phase II: DAVIS composites (known background), V1 vs PURE vs HYBRID

A DAVIS person is pasted onto another DAVIS sequence with real camera motion, so the clean background is known exactly
(`xray/dcomp.py`, 12 scenes: pans, fast pan, handheld, parallax, follow shot, edge entries and exits). `gt` = exact masks,
`sel` = masks from the app's own click-and-track path. The evaluation region excludes the background clip's own movers. Masks are
never shrunk; every engine gets the same masks. Composites stay local (DAVIS is research data).

Metrics: coverage (share of the removal area recovered from real pixels), generated (completed by HYBRID), PSNR / MAE on
recovered pixels, PSNR visible (all of the removal area as a viewer sees it), confidently wrong (recovered, labelled
DIRECT/WARPED/FUSED, error > 30 levels), error rate per reliability tier (HIGH ≥ 0.6, MEDIUM ≥ 0.4, LOW), leakage (output still
looks like the person), flicker (temporal error change, all and recovered-only), protected-pixel changes, pixels modified
outside the mask (always 0), fps, peak memory.

| engine | masks | coverage | generated | PSNR rec | PSNR vis | confidently wrong | leakage | flicker | flicker rec | HIGH / MED / LOW error | fps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | gt | 0.881 | 0 | 25.06 | 21.17 | 0.025 | 0.124 | 15.76 | 10.68 | 2.6 / 11.0 / 24.1 % | 2.5 |
| PURE | gt | 0.915 | 0 | 26.02 | 21.89 | 0.029 | 0.093 | 13.40 | 9.77 | 3.4 / 14.2 / 28.7 % | 2.6 |
| HYBRID | gt | 0.915 | 0.084 | 26.02 | 25.09 | 0.029 | 0.031 | 10.64 | 9.77 | 3.4 / 14.2 / 28.7 % | 2.1 |
| V1 | sel | 0.886 | 0 | 22.81 | 19.03 | 0.034 | 0.135 | 18.72 | 13.48 | 3.5 / 10.4 / 26.7 % | 2.5 |
| PURE | sel | 0.922 | 0 | 23.36 | 20.58 | 0.039 | 0.099 | 15.44 | 11.83 | 4.5 / 18.1 / 31.7 % | 2.2 |
| HYBRID | sel | 0.922 | 0.077 | 23.36 | 22.17 | 0.039 | 0.050 | 13.09 | 11.83 | 4.5 / 18.1 / 31.7 % | 1.9 |

Protected pixels changed and pixels modified outside the mask: 0 for every engine and scene. PURE / HYBRID confidently-wrong at
the final 0.5 confidence boundary (`p2_dcomp_cal.log`); the other columns from `p2_dcomp_final.log` (identical pixels).
Per-scene rows, the ablation ladder and rejected variants: the Phase II report (not published). Weakest scenes for every engine: d03
handheld parkour (PURE 16.0 dB, 15 % confidently wrong) and d09 left-edge exit (18.1 dB).

## 6 · Phase II: real clips (same masks, BALANCED)

_Stock clips and one private clip; not redistributed._

| clip | V1 observed (low) | PURE observed (low) | never observed (PURE) | HYBRID completed | V1 / PURE time |
|---|---:|---:|---:|---:|---:|
| Brooklyn, 14 tracked people | 84.5 % (20.6 %) | 81.4 % (13.9 %) | 14.3 % | 18.6 % | 134 / 305 s |
| Private handheld test clip (not published) | 66.3 % (38.1 %) | 61.8 % (25.5 %) | 30.1 % | 38.2 % | 150 / 398 s |
| Pedestrian wall, shadows attached | 98.3 % (7.5 %) | 98.8 % (3.2 %) | 0.3 % | 1.2 % | 26 / 37 s |
| Senso-ji, 70 identities | 22.3 % (15.8 %) | 10.9 % (5.7 %) | 82.9 % | 89.1 % | 323 / 353 s |

No ground truth: "observed" counts pixels taken from real frames. Visual comparison at the known failure points is in
the Phase II report (not published); preset timings and memory in the Phase II report (not published).

## 7 · Phase III: environmental impact benchmark (`python -m xray.envbench`, published tag `p3_env5`)

Eight controlled scenes, 640×400, 72 frames each. **The published numbers below were measured with DAVIS person cutouts.**
Without a local DAVIS copy the bench (and the test suite) uses a procedural striped figure instead, so your numbers will differ;
procedural-figure results have not been published yet. Each scene has a textured wall, a fabric mat, person cutouts, soft cast
shadows, sitting dents with creases, sub-pixel camera shake, ±2 % exposure drift and sensor noise. Ground truth is the
same scene with only the protected subject's contacts and shadows. All engines see identical inputs and masks. CLEAN modes
fall back to the same PURE pass for person pixels without a plate. Reproduce with
`.venv/bin/python -m xray.envbench --tag p3_env5 --videos` (≈ 6 min, 3.5 GB peak). Earlier tags p3_env…p3_env4 are kept as
the record of the fixes in the Phase III report (not published).

| scene | what it tests |
|---|---|
| s1_sit_deform | walks in, sits on the mat (dent + creases), leaves; the mat relaxes in 8 frames |
| s2_leave_disturbed | sits from the start and leaves at 28; the dent lingers to 52 and relaxes by 60 (the clean state exists only in the future) |
| s3_shadows | one walker with a long soft cast shadow |
| s4_overlap | three walkers overlapping mid-clip, each with a shadow |
| s5_protected_after | two removed walkers leave by 30; the protected subject enters at 34 (their shadow must stay) |
| s6_future_only | stands in place until 45, then leaves: the background is visible only in the future |
| s7_staggered | two seated people leave at 20 and 50: their regions clear at different times |
| s8_no_clean | the person never moves: no clean observation exists |

**Person region PSNR (dB) vs ground truth**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 20.17 | 20.8 | 27.68 | 33.21 | 38.52 |
| s2_leave_disturbed | 22.97 | 23.97 | 23.81 | 25.85 | 34.67 |
| s3_shadows | 9.96 | 17.92 | 23.59 | 29.1 | 29.28 |
| s4_overlap | 13.38 | 20.47 | 23.36 | 24.11 | 24.3 |
| s5_protected_after | 16.21 | 25.12 | 30.68 | 31.34 | 31.34 |
| s6_future_only | 22.44 | 14.23 | 23.89 | 35.98 | 36.05 |
| s7_staggered | 20.69 | 12.08 | 24.62 | 35.24 | 35.84 |
| s8_no_clean | 8.06 | 8.06 | 20.18 | 8.06 | 8.06 |

**Person pixels from a clean plate**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 0.0% | 0.0% | 0.0% | 98.2% | 100.0% |
| s2_leave_disturbed | 0.0% | 0.0% | 0.0% | 100.0% | 99.9% |
| s3_shadows | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| s4_overlap | 0.0% | 0.0% | 0.0% | 97.3% | 99.5% |
| s5_protected_after | 0.0% | 0.0% | 0.0% | 99.9% | 100.0% |
| s6_future_only | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% |
| s7_staggered | 0.0% | 0.0% | 0.0% | 99.9% | 99.9% |
| s8_no_clean | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Person pixels unresolved**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 5.8% | 4.8% | 0.0% | 0.2% | 0.0% |
| s2_leave_disturbed | 0.3% | 0.1% | 0.0% | 0.0% | 0.1% |
| s3_shadows | 45.9% | 4.7% | 0.0% | 0.0% | 0.0% |
| s4_overlap | 23.0% | 2.4% | 0.0% | 0.2% | 0.1% |
| s5_protected_after | 12.1% | 1.6% | 0.0% | 0.0% | 0.0% |
| s6_future_only | 0.1% | 19.3% | 0.0% | 0.0% | 0.0% |
| s7_staggered | 1.4% | 32.8% | 0.0% | 0.1% | 0.1% |
| s8_no_clean | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% |

**Person pixels generated**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 0.0% | 0.0% | 4.8% | 0.0% | 0.0% |
| s2_leave_disturbed | 0.0% | 0.0% | 0.1% | 0.0% | 0.0% |
| s3_shadows | 0.0% | 0.0% | 4.7% | 0.0% | 0.0% |
| s4_overlap | 0.0% | 0.0% | 2.4% | 0.0% | 0.0% |
| s5_protected_after | 0.0% | 0.0% | 1.6% | 0.0% | 0.0% |
| s6_future_only | 0.0% | 0.0% | 19.3% | 0.0% | 0.0% |
| s7_staggered | 0.0% | 0.0% | 32.8% | 0.0% | 0.0% |
| s8_no_clean | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |

**Foreground leakage (output closer to the removed person than to the truth)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 5.5% | 4.6% | 0.5% | 0.4% | 0.0% |
| s2_leave_disturbed | 2.4% | 2.0% | 2.0% | 1.3% | 0.1% |
| s3_shadows | 42.3% | 5.7% | 1.4% | 0.6% | 0.5% |
| s4_overlap | 22.0% | 4.2% | 2.3% | 1.5% | 1.4% |
| s5_protected_after | 11.5% | 1.6% | 0.4% | 0.1% | 0.1% |
| s6_future_only | 3.3% | 18.4% | 2.0% | 0.0% | 0.0% |
| s7_staggered | 2.5% | 28.1% | 0.9% | 0.1% | 0.1% |
| s8_no_clean | 84.8% | 84.8% | 2.5% | 84.8% | 84.8% |

**False clean plate (labelled clean but > 30 levels from truth)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s2_leave_disturbed | 0.0% | 0.0% | 0.0% | 6.3% | 0.0% |
| s3_shadows | 0.0% | 0.0% | 0.0% | 2.1% | 2.0% |
| s4_overlap | 0.0% | 0.0% | 0.0% | 5.1% | 5.9% |
| s5_protected_after | 0.0% | 0.0% | 0.0% | 1.3% | 1.3% |
| s6_future_only | 0.0% | 0.0% | 0.0% | 0.1% | 0.1% |
| s7_staggered | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s8_no_clean | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Cast-shadow pixels restored (< 10 levels from truth)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 2.5% | 4.5% | 4.5% | 6.0% | 89.1% |
| s2_leave_disturbed | 0.9% | 1.6% | 1.6% | 1.6% | 86.4% |
| s3_shadows | 4.0% | 4.1% | 4.1% | 6.6% | 80.0% |
| s4_overlap | 3.0% | 3.2% | 3.2% | 5.1% | 14.6% |
| s5_protected_after | 3.5% | 5.4% | 5.4% | 7.6% | 80.5% |
| s6_future_only | 1.9% | 2.8% | 2.8% | 8.4% | 92.3% |
| s7_staggered | 0.7% | 1.2% | 1.2% | 5.8% | 93.1% |
| s8_no_clean | 0.0% | 0.0% | 0.3% | 0.0% | 0.0% |

**Shadow leakage (mean residual darkening)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 25.3% | 24.8% | 24.7% | 24.6% | 2.9% |
| s2_leave_disturbed | 27.7% | 27.5% | 27.5% | 27.2% | 3.7% |
| s3_shadows | 23.6% | 23.6% | 23.6% | 22.9% | 2.5% |
| s4_overlap | 22.4% | 22.6% | 22.6% | 22.0% | 19.4% |
| s5_protected_after | 21.4% | 21.1% | 21.1% | 20.7% | 2.2% |
| s6_future_only | 25.6% | 25.9% | 25.6% | 24.6% | 2.2% |
| s7_staggered | 29.1% | 29.3% | 28.9% | 28.2% | 2.3% |
| s8_no_clean | 33.5% | 33.5% | 32.7% | 33.5% | 33.5% |

**Deformation pixels restored**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 43.6% | 43.6% | 43.6% | 44.9% | 84.9% |
| s2_leave_disturbed | 39.3% | 39.3% | 39.3% | 39.3% | 89.1% |
| s3_shadows | — | — | — | — | — |
| s4_overlap | — | — | — | — | — |
| s5_protected_after | — | — | — | — | — |
| s6_future_only | 35.3% | 35.5% | 35.4% | 37.9% | 93.9% |
| s7_staggered | 40.6% | 40.8% | 40.7% | 42.3% | 92.0% |
| s8_no_clean | 38.4% | 38.4% | 39.1% | 38.4% | 38.4% |

**Environment (shadow + deformation) PSNR (dB)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 17.9 | 17.97 | 17.99 | 18.01 | 28.05 |
| s2_leave_disturbed | 20.15 | 20.16 | 20.16 | 20.21 | 30.17 |
| s3_shadows | 13.48 | 13.47 | 13.47 | 13.62 | 26.83 |
| s4_overlap | 14.16 | 14.11 | 14.11 | 14.25 | 14.8 |
| s5_protected_after | 14.36 | 14.41 | 14.42 | 14.48 | 27.81 |
| s6_future_only | 19.73 | 19.63 | 19.73 | 19.87 | 32.8 |
| s7_staggered | 18.73 | 18.69 | 18.77 | 18.84 | 31.25 |
| s8_no_clean | 18.64 | 18.64 | 18.8 | 18.64 | 18.64 |

**Boundary band PSNR (dB)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 23.54 | 23.77 | 27.97 | 32.53 | 39.81 |
| s2_leave_disturbed | 23.06 | 23.78 | 23.53 | 25.51 | 37.18 |
| s3_shadows | 13.77 | 20.59 | 23.85 | 31.27 | 31.54 |
| s4_overlap | 18.53 | 21.99 | 23.06 | 24.41 | 24.36 |
| s5_protected_after | 22.76 | 28.73 | 30.81 | 33.51 | 33.26 |
| s6_future_only | 23.23 | 17.04 | 24.61 | 37.26 | 37.31 |
| s7_staggered | 22.82 | 14.87 | 25.33 | 36.61 | 37.76 |
| s8_no_clean | 11.98 | 11.98 | 20.15 | 11.98 | 11.98 |

**Temporal flicker (lower is better)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 6.012 | 5.079 | 4.6 | 4.803 | 3.068 |
| s2_leave_disturbed | 2.344 | 2.144 | 2.145 | 2.162 | 2.068 |
| s3_shadows | 30.659 | 9.109 | 5.04 | 4.374 | 2.924 |
| s4_overlap | 16.613 | 5.076 | 3.737 | 4.296 | 4.336 |
| s5_protected_after | 10.819 | 5.645 | 4.602 | 4.727 | 2.762 |
| s6_future_only | 2.295 | 2.834 | 2.197 | 2.266 | 2.017 |
| s7_staggered | 3.222 | 3.2 | 3.559 | 3.128 | 2.039 |
| s8_no_clean | 0.779 | 0.779 | 0.743 | 0.779 | 0.779 |

**Protected pixels changed**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | — | — | — | — | — |
| s2_leave_disturbed | — | — | — | — | — |
| s3_shadows | — | — | — | — | — |
| s4_overlap | — | — | — | — | — |
| s5_protected_after | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s6_future_only | — | — | — | — | — |
| s7_staggered | — | — | — | — | — |
| s8_no_clean | — | — | — | — | — |

**Protected subject's shadow changed**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | — | — | — | — | — |
| s2_leave_disturbed | — | — | — | — | — |
| s3_shadows | — | — | — | — | — |
| s4_overlap | — | — | — | — | — |
| s5_protected_after | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s6_future_only | — | — | — | — | — |
| s7_staggered | — | — | — | — | — |
| s8_no_clean | — | — | — | — | — |

**Unrelated pixels modified (> 3 levels, far from any impact)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% |
| s2_leave_disturbed | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s3_shadows | 0.0% | 0.0% | 0.0% | 0.0% | 0.3% |
| s4_overlap | 0.0% | 0.0% | 0.0% | 0.0% | 1.6% |
| s5_protected_after | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% |
| s6_future_only | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s7_staggered | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s8_no_clean | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Unrelated pixels harmed (moved away from truth by > 8)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s2_leave_disturbed | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s3_shadows | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% |
| s4_overlap | 0.0% | 0.0% | 0.0% | 0.0% | 0.8% |
| s5_protected_after | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s6_future_only | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s7_staggered | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| s8_no_clean | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Runtime (s, incl. the PURE pass for clean modes)**

| scene | V1 | PURE | HYBRID | CLEAN | CLEAN+ENV |
|---|---:|---:|---:|---:|---:|
| s1_sit_deform | 2.7 | 5.4 | 8.8 | 8.7 | 14.9 |
| s2_leave_disturbed | 1.7 | 3.8 | 6.8 | 5.3 | 9.4 |
| s3_shadows | 5.5 | 11.9 | 14.0 | 14.8 | 27.7 |
| s4_overlap | 14.6 | 40.8 | 43.2 | 46.7 | 65.2 |
| s5_protected_after | 5.2 | 6.8 | 11.0 | 8.2 | 16.4 |
| s6_future_only | 3.8 | 8.7 | 12.9 | 11.6 | 21.5 |
| s7_staggered | 4.5 | 7.4 | 13.7 | 10.0 | 17.8 |
| s8_no_clean | 2.9 | 5.0 | 9.5 | 6.0 | 11.6 |
Reading the tables:
- **Environmental restoration is what moves shadows and dents.** Without it (CLEAN), shadows stay 2–8 % restored, like
  every person-only engine. With it, 80–93 % in six scenes, and residual darkening falls from 21–29 % to 2–4 %.
- **It doesn't touch the protected subject or their shadow** (0.0 %, s5). Unrelated harm is ≤ 0.1 % except in the crowded
  scene s4 (0.8 %).
- **s4 (three overlapping walkers) is the honest failure.** Only about half its shadow area is ever clean and settled, so
  14.6 % of shadows are restored. False clean plates are 5–6 %: gap-filled person pixels from moments whose state matched
  neighbouring cells, not those pixels.
- **s8 (no clean observation):** CLEAN and CLEAN+ENV claim nothing (0 % clean plate, 100 % unresolved, nothing generated).
  Only HYBRID fills it, labelled GENERATED.
- **Plain CLEAN false clean plate 6.3 % on s2:** without restoration the person region copies the still-dented state, as
  designed (state matching). Restoration's settled-state rule removes it (0.0 %).
- **Flicker:** CLEAN+ENV is lowest or tied in 7 of 8 scenes.


## 8 · EP.007 demonstration (private footage: reported, not reproducible)

The Tech Side Quest EP.007 reel shows X-RAY on a real recording made by the maintainer. That footage is private and is
**not** in this repository, so the numbers below can't be reproduced by anyone else. They describe **one run on one clip**
and are not accuracy claims. They were re-checked against the saved run files on 2026-12-28.

| figure | value | where it comes from |
|---|---|---|
| SAM 2.1 Hiera-small checkpoint | 184,305,280 bytes (≈ 184 MB, 176 MiB), 46.1 M parameters | `model.safetensors` header; same file `fetch_models.py` installs |
| Reconstructed pixel-frames in the final CLEAN+ENV run | 12,725,076 (8,479,625 person + 4,245,451 environment: shadow, surface, lingering) | per-pixel provenance files, processing resolution 960×540 |
| Taken from a later moment of the clip | 73.02 % (26.98 % from earlier frames, 0 % from the same frame) | provenance `src` vs target frame index |
| Generated (AI-inpainted) pixels in that run | 0 (observed-only mode; category GENERATED never used) | provenance categories; 100 % CLEAN PLATE · GEOMETRICALLY REPROJECTED |

"Reconstructed" means "filled with a real, reprojected observation from another moment". It doesn't mean "proven correct":
the clean plate shows what the area looked like **then**, not what it looked like at the target frame.
