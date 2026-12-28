"""Automatic scene classification and engine recommendation (Phase III).

Classes (per shot, from the measured registration chain; classical geometry only, no learned model):
  stationary            the camera does not move measurably (max corner displacement < 0.4 % of the diagonal)
  minor shake           small jitter around a fixed view (< 2 % of the diagonal, no sustained drift)
  rotation / panning    a large move a single homography explains (residual parallax flow <= 0.9 px)
  translation + parallax   the camera moves and depth layers slide past each other (residual > 0.9 px)
  complex dynamic       registration unreliable, most of the frame excluded, or the background itself moves

Recommendation (what AUTO runs):
  stationary / minor shake with clean plates available  -> CLEAN PLATE (+ environmental restoration); pixels
                                                           without a plate fall back to PURE
  stationary / minor shake without clean plates         -> PURE (observed only)
  rotation / panning                                    -> PURE (memory engine, homography)
  translation + parallax                                -> PURE with local warps (CINEMATIC)
  complex dynamic                                       -> PURE, expect unresolved; HYBRID only if generated
                                                           pixels are acceptable (always labelled)
All numbers are returned; the labels are thresholds on them, not a learned judgement.
"""
from __future__ import annotations

import math

import numpy as np

CLASSES = ("stationary", "minor shake", "rotation / panning", "translation with parallax", "complex dynamic")


def classify_shot(c: dict, w: int, h: int, traj: list | None = None) -> dict:
    diag = math.hypot(w, h)
    maxd = c.get("max_corner_displacement_px")
    maxd = float("nan") if maxd is None else float(maxd)
    resid = c.get("residual_flow_px")
    dyn = c.get("dynamic_fraction") or 0.0
    excl = c.get("excluded_fraction") or 0.0
    reg = c.get("registration_success")
    step = c.get("mean_step_px") or 0.0
    reasons = []
    drift = None
    if traj:
        xs = [p["x"] for p in traj if p.get("x") is not None]
        ys = [p["y"] for p in traj if p.get("y") is not None]
        if len(xs) > 4:
            drift = round(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]), 2)
    complex_ = False
    if reg is not None and reg < 0.8:
        complex_ = True
        reasons.append(f"registration succeeded for only {reg:.0%} of frame pairs")
    if excl > 0.45:
        complex_ = True
        reasons.append(f"{excl:.0%} of the frame is excluded foreground on average")
    if dyn > 0.02:
        complex_ = True
        reasons.append(f"{dyn:.1%} of the background moves on its own")
    if complex_:
        cls = "complex dynamic"
    elif math.isnan(maxd):
        cls = "complex dynamic"
        reasons.append("no registered frames")
    elif maxd < 0.004 * diag and step < 0.15:
        cls = "stationary"
        reasons.append(f"camera moves at most {maxd:.1f} px ({maxd / diag:.2%} of the diagonal)")
    elif maxd < 0.02 * diag:
        cls = "minor shake"
        reasons.append(f"camera jitters by up to {maxd:.1f} px ({maxd / diag:.2%} of the diagonal), mean step {step:.2f} px")
    elif resid is not None and resid > 0.9:
        cls = "translation with parallax"
        reasons.append(f"camera moves {maxd:.0f} px and {resid:.2f} px of residual flow remain after the best homography (depth layers)")
    else:
        cls = "rotation / panning"
        reasons.append(f"camera moves {maxd:.0f} px; a homography explains it (residual {resid if resid is not None else float('nan'):.2f} px)")
    stability = {"stationary": 1.0, "minor shake": 0.8, "rotation / panning": 0.5, "translation with parallax": 0.3,
                 "complex dynamic": 0.1}[cls]
    return {"shot": c.get("shot"), "start": c.get("start"), "end": c.get("end"), "class": cls, "stability": stability,
            "reasons": reasons, "drift_px": drift,
            "measured": {k: c.get(k) for k in ("max_corner_displacement_px", "mean_step_px", "rotation_range_deg", "residual_flow_px",
                                                "dynamic_fraction", "excluded_fraction", "registration_success", "chain_coverage")}}


def recommend(shots: list, availability: float | None, allow_generated=False) -> dict:
    """Engine recommendation for the whole clip (the least stable shot decides)."""
    order = {c: i for i, c in enumerate(CLASSES)}
    worst = max(shots, key=lambda s: order[s["class"]])["class"] if shots else "complex dynamic"
    if worst in ("stationary", "minor shake"):
        if availability is not None and availability >= 0.5:
            eng, env = "cleanplate", True
            why = (f"camera: {worst}; {availability:.0%} of the affected area has at least one clean, settled observation, "
                   "so whole regions can be restored from real moments (environmental restoration on). Pixels without a plate "
                   "fall back to PURE")
        else:
            eng, env = "pure", False
            why = (f"camera: {worst}, but only {0 if availability is None else availability:.0%} of the affected area was ever "
                   "seen clean: CLEAN PLATE would leave most of it to the fallback; PURE searches per pixel")
    elif worst == "rotation / panning":
        eng, env, why = "pure", False, "the camera pans: per-pixel temporal memory with homography reprojection (PURE)"
    elif worst == "translation with parallax":
        eng, env, why = "pure", False, "depth layers move differently: PURE with local warps (CINEMATIC preset) is recommended"
    else:
        eng, env = ("hybrid" if allow_generated else "pure"), False
        why = ("the scene is complex (see reasons); expect unresolved regions"
               + ("; HYBRID completes them with labelled generated pixels" if allow_generated else "; enable HYBRID only if generated pixels are acceptable"))
    preset = "cinematic" if worst == "translation with parallax" else "balanced"
    return {"engine": eng, "env": env, "preset": preset, "worst_class": worst, "why": why}


def classify_job(job, with_plates=True, allow_generated=False) -> dict:
    """Classification of every shot of a job (needs masks + geometry) plus the clean-plate availability timeline."""
    from . import job as _j
    g = _j._r(job.dir / "geometry.json")
    if g is None:
        raise ValueError("analyse the geometry first")
    H, W = job.frames[0].shape[:2]
    shots = [classify_shot(c, W, H, [p for p in g["trajectory"] if c["start"] <= p["t"] < c["end"]]) for c in g["classification"]]
    out = {"shots": shots}
    availability = None
    if with_plates:
        from .cleanplate import PlateAnalysis, PlateConfig
        remove, exclude, protect = job.masks()
        an = PlateAnalysis(list(job.frames.frames), list(remove), list(exclude), list(protect), job.dynamic(), job.geometry(), PlateConfig())
        tl = an.timeline()
        seen = []
        for si, sh in an.shots.items():
            if sh.get("ok"):
                U = sh["rzone"].any(0)
                if U.any():
                    seen.append((float((sh["cand"].any(0) & U).sum() / U.sum()), int(U.sum())))
        availability = (sum(a * n for a, n in seen) / max(1, sum(n for _, n in seen))) if seen else None
        vals = [v for v in tl if v is not None]
        best = sorted(range(len(tl)), key=lambda t: -(tl[t] or 0))[:8]
        out["clean_plate"] = {"timeline": tl, "availability": None if availability is None else round(availability, 4),
                              "best_frames": sorted(best), "mean_share": round(float(np.mean(vals)), 4) if vals else None,
                              "influence_px": an.r_inf, "seconds": an.seconds,
                              "note": "share of the area the removed people affect that is clean and settled in each frame"}
    out["recommendation"] = recommend(shots, availability, allow_generated)
    return out
