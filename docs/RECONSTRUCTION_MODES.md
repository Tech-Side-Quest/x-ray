# Reconstruction modes and pixel provenance

X-RAY's promise is narrow and checkable: **every pixel inside the removal area says where it came from.** This page
explains the modes, the provenance categories and the maths behind the decisions. Code references are to `xray/`.

## The categories (`config.py`)

| Code | Category | Observed? | Meaning |
|---:|---|---|---|
| 0 | ORIGINAL FOOTAGE | n/a | Outside the removal area, untouched. **Also used where removal failed in strict mode:** the original foreground stays visible, and the export is tagged PARTIAL REMOVAL. |
| 1 | RECOVERED · SAME POSITION | yes | Copied from one other frame at the same pixel position (static camera, no resampling). |
| 2 | RECOVERED · GEOMETRICALLY WARPED | yes | One other frame, reprojected through a homography (resampled). |
| 3 | RECOVERED · MULTI-FRAME FUSION | yes | Robust blend of several agreeing observations. |
| 4 | RECOVERED · LOW RELIABILITY | yes, weakly | From observations, but the reliability score is low. Shown and counted separately. |
| 5 | UNRESOLVED · NEVER OBSERVED | no | No searched frame ever showed this background. |
| 6 | UNRESOLVED · OBSERVED BUT UNRELIABLE | no | Observations existed but every one was rejected (misaligned, conflicting). |
| 7 | INTERPOLATED | **no** | Smooth push-pull interpolation from surrounding pixels. |
| 8 | GENERATED | **no** | LaMa inpainting. A plausible guess, not a recovery. |
| 9 | BACKGROUND PLATE (UNVERIFIED) | observed once, not verified here | HYBRID: a value that was observed somewhere on the shot's plate, but whose fit to this frame couldn't be verified. |
| 10 | CLEAN PLATE · DIRECT | yes, **another moment** | One verified, settled, empty moment, same position. |
| 11 | CLEAN PLATE · REPROJECTED | yes, **another moment** | As above, through the shot homography. |

Rules that the code and the tests enforce:
- Categories 7 and 8 are never counted as "recovered" or "observed".
- The Reality Inspector shows `GENERATIVE: yes` only for category 8.
- Nothing outside the removal area changes (tested bit-exactly).

## Modes

### PURE: temporal memory engine (`memory.py`)

For a target frame *t*, each hidden pixel *p* gets a pool of up to *N* (10 in BALANCED) valid observations from other
frames *s*, nearest in time first, in **both** directions.

**Validity.** A source pixel counts only if, in frame *s*:
- it is outside the exclusion mask *E_s* (every selected, protected or detected person, dilated);
- it is outside the motion-foreground mask;
- it is at least 3 px away from those masks' edges.

This is the **foreground exclusion**. A person standing in front of the background in frame *s* can never become
evidence.

**Alignment.** Source *s* is mapped into *t* through the shot's homography chain, $x_t = H_{t\leftarrow s}\,x_s$, where
$H_{t\leftarrow s} = H_{t\leftarrow r}\,H_{r\leftarrow s}$ goes through the shot reference *r*. Homographies come from
masked SIFT matches with USAC-MAGSAC. They are accepted only with at least 24 inliers, an inlier ratio of at least 0.25,
an RMS error of at most 2.5 px, and plausible corner motion. A **geometric check** compares the warp with rigid
(epipolar-consistent) feature matches near the hole. If the 75th-percentile residual is more than 6 px, the source is
rejected for that region, and its pixels become UNRELIABLE, not NEVER OBSERVED.

**Weights.** Each observation *s* of pixel *p* is weighted by time distance, alignment quality and distance to its own
mask edge:

$$w_s = e^{-|s-t|/\tau}\cdot a_s\cdot \mathrm{clip}\!\left(\frac{d_s}{3e},\,0.4,\,1\right),\qquad
a_s = e^{-\mathrm{ring}_s/14}\cdot e^{-\max(0,\,g_s-1.5)/3}$$

with τ = 12 frames, ring_s = the median colour error on the visible ring around the hole after a per-channel gain,
*g_s* = the geometric residual in px, *d_s* = the distance to the source's exclusion edge, and *e* = 3 px.

**Fusion.** The colour is the **weighted mode** of the pool. Observations closer than 20 levels to the mode "agree", and
the output is their weighted mean. *margin* ∈ [0, 1] measures how clearly the winning cluster beats the next one. A
push-pull diffusion of the ring offset hides seams.

**Confidence** (an interpretable heuristic, **not a calibrated probability**):

$$\mathrm{rel} = \underbrace{(1-0.5^{\,n_{agree}})}_{\text{support}}\cdot
\underbrace{\frac{n_{agree}}{n_{valid}}\,(0.5+0.5\,\mathrm{margin})}_{\text{consistency}}\cdot
(0.4+0.6\,\bar a)$$

The tiers are HIGH ≥ 0.6, MEDIUM ≥ 0.5 and LOW ≥ 0.15. Pixels below LOW stay unresolved. So do conflicts (margin < 0.2
with at least 3 valid observations), which become UNRELIABLE.

The thresholds were tuned on DAVIS composites, where ground truth is known. There, 3.4 % of HIGH pixels were wrong (error
> 30 levels), and correlated errors (neighbouring frames sharing one misregistration) pass the consensus test. **High
confidence does not guarantee a correct pixel.**

**Temporal source selection.** Frames are examined nearest-first in batches of 16, up to 240 per target in BALANCED. The
search stops once two consecutive batches add almost nothing to the pixels still short of evidence. This is the "gave up
after ±16 frames" behaviour you can see in the engine log.

### HYBRID (`plate.py`)

PURE runs first; its result is reused if an identical PURE run exists. Then one **background plate** per shot is built in
reference coordinates from all observed pixels. The plate's holes are completed **once**: push-pull gives INTERPOLATED,
or LaMa, if installed and chosen, gives GENERATED. The plate is then reprojected only into pixels PURE left unresolved.
Completing once and reprojecting keeps the fill steady from frame to frame (it doesn't flicker), but it is still a
guess, and it is labelled as one. On dense crowds it smears visibly.

### CLEAN PLATE and environmental restoration (`cleanplate.py`, `scene.py`)

This mode is for still or nearly still cameras. Instead of choosing pixel by pixel, it copies whole regions from **one**
real moment.

1. **Candidates.** Frames are registered on a 1/4-scale canvas of 8 px cells. A cell of frame *s* is a candidate only if
   all of these hold:
   * it is outside everyone's influence zone (exclusion plus motion, grown by 0.22 × the median person height);
   * it is settled (mean change to its neighbours of at most 5 levels);
   * at least 4 frames have passed since the person left it;
   * it is not a cast shadow (darker than its usual lit state with unchanged chromaticity, within 1.5 person heights);
   * with environment on: it is not **still settling**. A cell that later changes by itself was not yet in its final
     state, such as a relaxing dent.
2. **Selection.** A Viterbi pass per shot minimises

   $$C = \underbrace{\mathrm{err}_{ring}(s,t)}_{\text{state match}} + \lambda_c\,(1-\mathrm{cover}) +
   \lambda_t\,|s-t| + \lambda_p\,\mathrm{post\_contact} + \lambda_{sw}\,[s\neq s_{prev}]$$

   The **state match** term compares the target frame with the candidate around the region, after exposure correction.
   This makes the plate match the scene's current state (for example how the mat is folded), not merely the nearest
   time. Up to three levels cover what earlier levels could not.
3. **Environment.** The region searched for restoration is the person, plus their influence zone over the last 45
   frames, plus pixels whose state changed during contact. Those pixels are split into four layers:
   * **shadow:** darker, same chromaticity;
   * **surface:** other change;
   * **lingering:** still disturbed after the person left;
   * **manual:** drawn by hand.
4. **Observed-only.** Pixels that no plate covers fall back to a PURE pass. Small gaps are filled from that frame's
   moments, marked LOW and counted. **Nothing is generated.**

A clean plate is a genuine observation of **another moment**. The Inspector says so: it shows what the area looked like
then, not proof of what it looked like at the target frame.

### AUTO (`scene.py`)

AUTO classifies each shot from the geometry:
- stationary or minor shake (corner displacement, step size);
- panning or rotation;
- translation with parallax (residual flow after the homography);
- complex dynamic.

Recommendations:
- **CLEAN PLATE + environment:** still cameras with clean views for at least 50 % of the affected area.
- **PURE:** all other shots (CINEMATIC preset for parallax).
- **HYBRID:** only if you allow generated pixels.

## Coverage is not accuracy

"Observed 98 %" means that 98 % of the removed pixels were filled with pixels seen in other frames. It doesn't say they
are right. Accuracy can only be measured with ground truth (synthetic scenes, DAVIS composites). See
[BENCHMARKS.md](BENCHMARKS.md).
