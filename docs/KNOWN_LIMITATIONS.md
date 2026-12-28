# Known limitations

Where an item cites a "stock clip" or a "private clip", the footage is not in this repository (see ASSET_LICENSES.md); those are reported observations. Synthetic figures (s01–s24) are reproducible from this repository; DAVIS-composite figures (d01–d10) need your own local DAVIS copy.

Measured, not guessed. Each item names the evidence. "Unresolved" pixels are shown as the original footage in strict
mode, so these limitations appear as visible leftovers, never as silent invention.

## Reconstruction

1. **Strong parallax (near objects at different depths, camera moving).** Homographies and up to three planes cannot
   explain real depth. Synthetic s11: 15.8 dB, 17 % false-confident; s13 (occluder behind near pillars): 17.0 dB.
   A handheld stock clip: 55 % of recovered pixels are LOW RELIABILITY and 22 % unresolved. Level-3 geometry (depth
   per frame, 3D reprojection) is not implemented.
2. **Texture-less backgrounds under camera motion.** Registration needs features; a flat wall under a pan cannot be
   aligned. s17: 0 % recovered (correctly flagged UNRELIABLE). The `interpolate` fallback (45.8 dB on s17) is the
   pragmatic choice there, and is labelled INTERPOLATED.
3. **Dynamic backgrounds (water, foliage in wind, screens).** The "background" changes between frames, so borrowed pixels
   are from a different moment. s19: 24.2 dB, **14.3 % false-confident**: the worst honesty score in the suite. The
   reliability score does not yet detect stochastic texture.
4. **Static camera + an unselected mover near the hole.** The masked median beats X-RAY on s03 (33.5 vs 30.9 dB,
   false-confident 0.5 % vs 1.9 %) because it votes over every frame. Temporal diversity narrowed the gap from 8 dB.
5. **Regions no frame ever shows** stay unresolved by design (s12: 64 % of the removed area, 100 % flagged, 0 % claimed).
   Turning on LaMa fills them with GENERATED pixels; those are plausible guesses, not recoveries.
6. **Shadows and reflections** of removed people are not part of the SAM mask and remain (visible on the pedestrian stock clip at low sun). Expand the mask with the brush to include them.
7. **Reliability is a heuristic score, not a calibrated probability.** It was checked against synthetic ground truth only
   (false-confident rate 2.0 % mean, 14.3 % on dynamic water).
8. **Exposure / white-balance changes** are compensated per source with a global per-channel gain on a ring around the
   hole; local lighting changes (moving shadows across the region) are not.

## Segmentation and tracking

9. **Person detection is slow:** Grounding DINO base + SAM per frame ≈ 1.5 s/frame at 960 px on the M4 (231 s for 150
   frames). Use a stride > 1 for previews.
10. **Small or heavily occluded people can be missed** by Grounding DINO (threshold 0.22); missed people are not removed
    and may contaminate evidence (they are not in the exclusion mask). Add them with a click.
11. **SAM 2 tracking speed on MPS:** memory attention runs on the non-fused attention path; ≈0.6–1.1 s per frame per
    object. Tracking 2 objects over 200 frames takes 2–4 min.
12. **Thin or fast subjects from a single click** can be under-segmented (DAVIS bmx-trees J 0.46 with one click on
    frame 0); add a second click or a box, or brush-correct a frame.

## Video handling

13. **HDR (HLG/PQ) is processed and exported as SDR BT.709** without true tone-mapping (the local ffmpeg has no
    `zscale`). HLG looks acceptable; PQ sources will look flat.
14. **Variable frame rate** sources are decoded with their real timestamps for display, but exports are constant frame rate
    at the probed average rate.
15. **Length:** the processing copy is capped (450 frames by default, 900 max) to keep memory bounded; long clips must be
    processed in ranges.
16. **Native-resolution export upsamples the reconstruction** from the processing size (e.g. 960 px → 4K) inside the removal
    region only; fine detail there is limited to the processing resolution. Use the `high` preset for close-ups.

## Product

17. Single user, single machine, one task at a time (GPU work is serialised). No accounts, no remote access by design.
18. The Time Machine re-runs the reconstruction of one frame with tracing; on 4K-derived projects that takes a few seconds.

## Phase II engine (temporal memory, PURE / HYBRID), measured 2026-12-26

19. **Dense crowds walking with the camera are not recoverable.** Dense temple crowd (stock clip): 70 tracked identities, 29 per frame, 19 % of each
    frame removed and 46 % excluded as evidence. PURE observes 10.9 % of the removal area and marks the rest unresolved; the
    background behind most people is never visible from a viewpoint one homography per region can reuse (10–30 px
    residuals near the stalls). HYBRID completes 77 % of it with LaMa: visibly smeared, labelled GENERATED. Not demo material.
20. **Strong parallax still needs depth.** Homographies per region plus a rigid-match check reject sources that do not fit,
    which keeps the fill honest but leaves those pixels unresolved (a private handheld test clip: 30 % never observed in a fitting view).
    Per-pixel depth reprojection is not implemented (Depth Anything V2 Small would be the allowed candidate).
21. **Confidence is calibrated on composites, not on real footage.** On the DAVIS composites, 3.4 % of HIGH pixels and
    14 % of MEDIUM pixels are wrong (error > 30 levels); after the 0.5 boundary, 2.9 % of recovered pixels are confidently
    wrong (V1: 2.5 %). The hardest cases are pans with a large mover (d08: 8 %) and handheld motion (d03: 15 %).
22. **Soft cast shadows of removed people** (was "exposure seams", cause found in the Final Quality Pass). On a stock street pan, at the wall next to a lamp pole: the walker's wide, soft shadow stayed outside the removal mask, so the recovered (sunlit) wall met
    the shadowed wall with a step. The `shadows` step now attaches such shadows (`soft_shadows`, long-baseline, exposure-
    normalised). It is **opt-in**, conservative (≤ 1.2× the person's area, never touching a protected person) and can still miss
    very long low-sun shadows or include a sliver of a nearby static object with parallax (a lamp pole on a stock street pan). Residual auto-exposure drift (3–7 %) is absorbed by the per-source gain. Native exports now blend the mask's margin
    back where it agrees with the reconstruction, so a remaining small step is softened, never by blending the subject.
23. **Coverage can blink for single frames** where sources are borderline (stock street pan, one frame: a small unresolved patch for one
    frame). The temporal bridge removes some of these (−22 % on a private test clip) but showed no gain on the composites, so it is off by
    default (`bridge=True` to enable).
24. **Speed.** BALANCED PURE takes 37–400 s for 150–293 frames at 540–960 px (1.1–2.7× V1); see the Phase II report (not published).
    HYBRID reuses the PURE pass and adds 10–31 s.
25. **The HYBRID plate is one plane per shot.** It is reprojected with the frame's homography, so on parallax-heavy shots the
    completed areas can bend at depth edges. Pixels outside the plate canvas are border-replicated and labelled
    INTERPOLATED.
26. **Motion exclusion trades confident errors for less leakage.** Excluding every moving pixel that is not selected
    removes ghosts of unselected movers (selection masks: leakage 0.115 → 0.100, visible PSNR +0.7 dB) but also discards
    valid background next to them, which raises confident errors slightly (V2-B).
27. **Correlated errors pass the consensus test** (Final Quality Pass §4). 88 % of confidently wrong pixels are backed by
    4+ agreeing observations: neighbouring source frames share the same misregistration or illumination change. 63 % come
    from sources ≥ 7 frames away. Rejecting weak observations was tested on held-out scenes and made HYBRID worse with LaMa as the
    filler, so it was not adopted.
28. **A learned video inpainter is better in some cases.** Half-resolution ProPainter (non-commercial licence, research only,
    not in X-RAY) beats HYBRID on composites with handheld motion or moving backgrounds (+0.7 dB visible on average), while
    X-RAY's HIGH-confidence pixels remain more accurate than ProPainter's. See the Phase II report (not published).

## Phase III: CLEAN PLATE and environmental restoration, measured 2026-12-27

29. **A clean plate is another moment.** Each restored region is a genuine observation, chosen because its surroundings
    matched the target frame (ring state error) and it was empty and settled. It doesn't prove what the area looked like
    at the target time. On a private real test clip the mat's folds change whenever someone walks on it. The state that
    matches the sitting period is the after-state (frames ≈ 411–419), not the before-state, so selection matches on
    state, not time. Where only mismatched views exist (his feet, frames ≈ 153–205), the pixels go to the temporal fallback
    or stay unresolved. Person pixels just outside the chosen cells are gap-filled from that frame's moments (4 % of the
    person area on a private real test clip). They are verified only on neighbouring cells, so they are LOW reliability and counted per frame.
30. **Only for still or nearly still cameras.** Plates are registered by the shot homography on a 1/4-scale canvas. AUTO
    recommends CLEAN PLATE only for stationary or minor-shake shots with ≥ 50 % availability. Panning and parallax shots
    go to PURE.
31. **Crowded scenes have little to restore from.** With three walkers crossing (benchmark s4), only about half of the
    shadow area is ever clean and settled, so most of their shadows stay original (labelled, never invented). Shadows
    restored: 10–20 %.
32. **Impact attribution is classical, so it can be wrong.** A disturbance counts as the removed person's if it lies
    within half the person-scaled influence radius of them and is not connected to a protected subject or an unrelated
    mover. An unrelated change right next to them (for example a light switching on) could be restored too. A shadow cast
    far from the body (low sun) may be missed beyond 0.8 person heights. Use the IMPACT view to check, and draw extra areas
    by hand. The shadow-vs-surface split is a luminance/chroma rule and labels some mixed pixels as surface.
33. **Exposure is assumed global per frame.** Plate gains are each frame's exposure ratio, measured on background that is
    valid in at least 90 % of frames, with ±3 % local refinement. Strongly local light changes (a lamp, a passing car's
    light) are not corrected and show as a small step at the plate edge, softened by the ±12 seam offset.
34. **Restoration costs time.** CLEAN+ENV on a private 420-frame real test clip takes about 6.5 minutes (the person
    plan, the surroundings plan and a pass for settling-only cells) and about 2.7 GB peak memory, on top of the PURE fallback run, which is reused if one
    exists.
35. **The plate is a cell mosaic at its edges.** Moments meet in soft bands that follow 8 px cells, gated by each source's
    background mask. On strong straight texture a band can still show as a faint step.
36. **Layer names come from position, not cause.** A change near the removed person that is not shadow-dark is named
    "surface". On a private real test clip, part of the surface layer at frame 210 lies on the wall next to the seated person.
    That is most likely soft shadow or bounced light, not a real deformation. The pixels are still restored from real
    clean moments; only the name in the IMPACT view and the Inspector can be wrong.
