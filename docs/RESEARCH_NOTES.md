# Research notes

The design question was the brief's: *why generate something that we already have?* In most real removal shots the
background behind a moving person **was** visible at some other moment. The job is to find that moment, align it, and
prove agreement. Generation is the last resort, and it must say so.

## Prior work this builds on

| Idea | Origin | How X-RAY uses it |
|---|---|---|
| Background plates from temporal medians | classic clean-plate practice; "median background" in surveillance literature | Baselines `naive_median` / `masked_median`. Exact on static cameras and fast movers, but they fill every pixel, including ones nobody saw (34.7 % / 27.7 % false-confident on our suite). |
| Video completion by aligning other frames with homographies / motion | Wexler, Shechtman & Irani, *Space-Time Completion of Video* (TPAMI 2007); Granados et al., *Background Inpainting for Videos with Dynamic Objects and a Free-moving Camera* (ECCV 2012); Huang et al., *Temporally Coherent Completion of Dynamic Video* (SIGGRAPH Asia 2016) | Core of stages F–H: warp candidate frames into the target and copy observed pixels. Granados' frame-selection-by-coverage is the ancestor of our evidence-driven retrieval. |
| Flow-guided propagation | Xu et al., *Deep Flow-Guided Video Inpainting* (CVPR 2019); Gao et al., *Flow-edge Guided Video Completion* (FGVC, ECCV 2020); Zhou et al., *ProPainter* (ICCV 2023) | We borrow the *propagation* part (observed pixels travel along motion) but not the learned hallucination. Local DIS flow refinement is an optional, verified step. ProPainter is not used (generative by design; non-commercial licence). |
| Robust geometric estimation | Fischler & Bolles RANSAC (1981); Barath et al., MAGSAC++ (CVPR 2020); Lowe SIFT (IJCV 2004) | Masked SIFT + USAC_MAGSAC homographies with strict acceptance; sequential RANSAC for piecewise-planar layers. |
| Fast optical flow | Kroeger et al., *Fast Optical Flow using Dense Inverse Search* (ECCV 2016) | Residual-motion analysis (Geometry Lab) and optional local refinement. |
| Promptable video segmentation | Ravi et al., *SAM 2: Segment Anything in Images and Videos* (2024) | Click/box/brush selection and tracking (SAM 2.1 small). |
| Open-vocabulary detection | Liu et al., *Grounding DINO* (ECCV 2024) | "Remove all people" boxes, prompt `person. pedestrian. motorcyclist. cyclist.` |
| Inpainting | Suvorov et al., *LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions* (WACV 2022) | Opt-in fallback only, labelled GENERATED. |
| Scattered-data interpolation | Push-pull / pull-push (Gortler et al., *The Lumigraph*, SIGGRAPH 1996) | Seam-offset diffusion and the opt-in INTERPOLATED fallback. |
| Gradient-domain seam hiding | Pérez et al., *Poisson Image Editing* (SIGGRAPH 2003) | Approximated by push-pull diffusion of the ring colour offset (much cheaper, no linear solve). |
| VOS evaluation | Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation* | J (region IoU) and F (boundary) metrics in `davis_eval.py`. |

## Decisions and why

1. **Evidence before generation, with categories that cannot lie.** Fallback pixels are excluded from "recovered"
   statistics. Strict mode leaves unresolved pixels as the original footage, so a failure is visible instead of being
   papered over. The benchmark scores PSNR only where the true background was observable, so inventing never-seen
   pixels cannot raise the score.
2. **Weighted mode, not mean or median.** With many sources, transient content (an unselected passer-by, a missed person,
   misalignment) is often a large minority or even a local majority. The mode of agreeing colours with an explicit
   agreement margin rejects it; the margin feeds reliability.
3. **Ring check before trusting a source.** A source whose aligned surroundings disagree with the target (wrong
   geometry, exposure jump, something in front) is rejected, not blended. This is what makes X-RAY refuse the flat wall
   in s17 instead of copying misaligned texture.
4. **Retrieval by visibility, with temporal diversity.** Nearest frames are usually best aligned, but adjacent frames
   share the same transient objects. Damping proximity near already-chosen frames lifted the protected-subject scene
   (s03) from 25.4 to 30.9 dB at no cost elsewhere (development log, not published).
5. **Re-planning after rejection.** Real footage contains unselected movers (cars) right where evidence is needed. When
   planned sources are rejected, retrieval runs again on the still-missing pixels, skipping tried frames (pedestrian stock clip 83.3 % → 98.2 % observed).
6. **Protection is per person.** A detector's mask of the protected subject includes bags and outline that the click mask
   misses; pixel-wise subtraction removed parts of the subject on the handheld stock clip (development log, not published).
7. **Reliability is a score, not a probability.** Calibration would need many real clips with ground truth; we have
   synthetic ground truth only. The UI and docs say so. The synthetic false-confident rate (2.0 % mean) is the honest
   check on it.

## What did not work (kept for the record)

* Adaptive-stride candidate search (v1): spent its budget on near frames that all hid the same region (archway stock clip 65.7 %
  observed). Replaced by set-cover retrieval (99.9 %).
* Temporal-distance penalty inside reliability: marked 78 % of the archway stock clip LOW_CONF although sources agreed perfectly.
  Distance now affects only fusion weights, not reliability.
* Three-plane layering and a z-buffer rule on strong parallax (s11): +0.7 dB at best. Real parallax needs depth (Level 3).
* SAM 2.1 tiny for click prompts: much worse on thin or fast subjects; small is the default.
* Reducing SAM 2 memory bank size at runtime for speed: hurt tracking on bmx-trees.
