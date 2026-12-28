"""Diagnostic renderings and exports. Every picture is computed from stored masks, geometry and provenance."""
from __future__ import annotations

import json
import math
import time

import cv2
import numpy as np

from . import config as C
from . import video
from .job import Job, _w

LIME, SKY, LAV, RED, BLACK = (0, 255, 212), (255, 191, 128), (255, 179, 197), (60, 60, 255), (17, 17, 17)


def reality_map(job: Job, rid, t, alpha=0.6):
    p = job.prov(rid, t)
    cat = p["cat"]
    base = job.frames[t].copy()
    gray = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = (gray * 0.55).astype(np.uint8)
    col = np.zeros_like(base)
    for c, bgr in C.CATEGORY_BGR.items():
        if c == C.ORIGINAL:
            continue
        col[cat == c] = bgr
    m = cat != C.ORIGINAL
    recon = job.out_frame(rid, t)
    out[m] = (alpha * col[m] + (1 - alpha) * recon[m]).astype(np.uint8)
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    out[edge] = (255, 255, 255)
    return out


def _ramp(v):
    """0 -> red, 0.5 -> amber, 1 -> lime (BGR)."""
    v = np.clip(v, 0, 1)[..., None]
    r = np.array(RED, np.float32)
    a = np.array((0, 170, 255), np.float32)
    g = np.array(LIME, np.float32)
    return np.where(v < 0.5, r + (a - r) * (v / 0.5), a + (g - a) * ((v - 0.5) / 0.5)).astype(np.uint8)


def confidence_map(job: Job, rid, t):
    p = job.prov(rid, t)
    conf = p["conf"].astype(np.float32)
    cat = p["cat"]
    base = (cv2.cvtColor(cv2.cvtColor(job.frames[t], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.35).astype(np.uint8)
    m = np.isin(cat, C.OBSERVED)
    v = (conf - 1) / 254
    base[m] = _ramp(v[m])
    base[np.isin(cat, C.UNRESOLVED)] = (40, 40, 200)
    base[np.isin(cat, C.FALLBACK)] = (220, 220, 220)
    return base


def source_map(job: Job, rid, t):
    """Colour = where in time the dominant evidence came from: blue past, orange future; brighter = further away."""
    p = job.prov(rid, t)
    src = p["src"].astype(np.int32)
    base = (cv2.cvtColor(cv2.cvtColor(job.frames[t], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.35).astype(np.uint8)
    m = src >= 0
    T = len(job.frames)
    d = (src - t).astype(np.float32)
    mag = np.clip(np.abs(d) / max(8.0, T / 4), 0.15, 1.0)
    past = np.array((255, 140, 40), np.float32)
    fut = np.array((30, 140, 255), np.float32)
    col = np.where((d < 0)[..., None], past, fut) * mag[..., None] + 40 * (1 - mag[..., None])
    base[m] = col[m].astype(np.uint8)
    base[np.isin(p["cat"], C.UNRESOLVED)] = RED
    return base


def mask_overlay(job: Job, t):
    remove, exclude, protect = job.masks()
    f = job.frames[t].copy()
    ov = f.copy()
    ov[exclude[t] & ~remove[t] & ~protect[t]] = (128, 128, 128)
    ov[remove[t]] = (60, 60, 255)
    ov[protect[t]] = LIME
    out = cv2.addWeighted(f, 0.5, ov, 0.5, 0)
    for m, c in ((remove[t], (60, 60, 255)), (protect[t], LIME)):
        e = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        out[e] = c
    return out


ENV_BGR = {C.ENV_PERSON: (60, 60, 255), C.ENV_SHADOW: (200, 60, 160), C.ENV_SURFACE: (0, 150, 255), C.ENV_PERSIST: (0, 230, 255),
           C.ENV_MANUAL: (255, 255, 255)}
ENV_KEYS = {"person": C.ENV_PERSON, "shadow": C.ENV_SHADOW, "surface": C.ENV_SURFACE, "persist": C.ENV_PERSIST, "manual": C.ENV_MANUAL}


def env_overlay(job: Job, rid, t, layer="all"):
    """Environmental-impact overlay of a CLEAN PLATE run: what each restored pixel was restored FROM.
    red = removed person, purple = their cast shadow, orange = surface disturbance next to them, yellow = lingering
    disturbance after they moved away, white = drawn by hand; lime outline = protected subject (never touched)."""
    p = job.prov(rid, t)
    env = p["env"] if "env" in p.files else np.where(p["cat"] != C.ORIGINAL, C.ENV_PERSON, 0).astype(np.uint8)
    f = job.frames[t]
    keep = set(ENV_BGR) if layer == "all" else {ENV_KEYS[layer]}
    ov = f.copy()
    for k, c in ENV_BGR.items():
        if k in keep:
            ov[env == k] = c
    out = cv2.addWeighted(f, 0.45, ov, 0.55, 0)
    for k, c in ENV_BGR.items():
        if k in keep:
            e = cv2.morphologyEx((env == k).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
            out[e] = c
    pro = job.masks()[2][t]
    e = cv2.morphologyEx(pro.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    out[e] = LIME
    return out


def clean_plate_preview(job: Job, rid, t):
    """The clean plate a CLEAN PLATE run used at frame t: the restored region at full brightness, everything else
    dimmed, each contributing moment outlined in its own colour (labels: frame number and time distance)."""
    p = job.prov(rid, t)
    out = (job.frames[t] * 0.35).astype(np.uint8)
    rec = job.out_frame(rid, t)
    m = p["cat"] != C.ORIGINAL
    out[m] = rec[m]
    clean = np.isin(p["cat"], C.CLEAN)
    ids, counts = np.unique(p["src"][clean], return_counts=True)
    for k, s in enumerate(ids[np.argsort(-counts)][:8]):
        col = _distinct(k)
        a = (clean & (p["src"] == s)).astype(np.uint8)
        e = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        out[e] = col
        ys, xs = np.nonzero(a)
        if len(ys):
            cv2.putText(out, f"#{int(s)} ({int(s) - t:+d})", (int(np.median(xs)) - 20, int(np.median(ys))), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, col, 1, cv2.LINE_AA)
    un = np.isin(p["cat"], C.UNRESOLVED)
    out[un] = checker(*out.shape[:2])[un]
    return out


def label(img, text, sub=""):
    out = img.copy()
    h, w = out.shape[:2]
    s = max(0.45, w / 1400)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, s, 1)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 14), (0, 0, 0), -1)
    cv2.putText(out, text, (8, th + 7), cv2.FONT_HERSHEY_DUPLEX, s, (0, 255, 212), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(out, sub, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, s * 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------------------------- time machine
def _distinct(k):
    """Distinct BGR colour for the k-th contributing moment (golden-angle hue spacing)."""
    h = int((20 + k * 137.508 * 0.8) % 150) + 15      # hues 15..165 (OpenCV 0..180): avoids red, reserved for unresolved
    hsv = np.uint8([[[h, 210, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def time_machine_memory(job: Job, rid, t, max_sources=16):
    """Time Machine for temporal-memory runs, read from the stored provenance (exactly what the run used, no re-run):
    every recovered pixel records its dominant source frame, an optional second source and its source coordinates."""
    p = job.prov(rid, t)
    remove, _, _ = job.masks()
    clean_run = (job.summary(rid) or {}).get("engine") == "cleanplate"
    hole = (p["cat"] != C.ORIGINAL) if clean_run else remove[t]     # CLEAN PLATE: person + restored environment
    cat, src, src2, sxy = p["cat"], p["src"], p["src2"], p["sxy"]
    H, W = cat.shape
    d = job.run_dir(rid) / "tm" / f"{t:05d}"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.jpg"):
        old.unlink()
    ts = job.meta.get("timestamps", [])
    fi = job.frame_info(rid, t) or {}
    plates = {pl["s"]: pl for pl in fi.get("plates", [])} if clean_run else {}
    out = {"t": t, "hole_px": int(hole.sum()), "sources": [], "engine": "cleanplate" if clean_run else "memory",
           "info": {k: fi.get(k) for k in ("examined", "used", "rejected", "no_geometry", "memory", "recon_ms") if k in fi}}
    base = job.frames[t]
    tm = base.copy()
    tm[hole] = (tm[hole] * 0.25 + np.array(RED) * 0.75).astype(np.uint8)
    cv2.imwrite(str(d / "mask.jpg"), tm, [cv2.IMWRITE_JPEG_QUALITY, 88])
    rec_px = hole & np.isin(cat, C.OBSERVED) & (src >= 0)
    if not rec_px.any():
        return out
    ids, counts = np.unique(src[rec_px], return_counts=True)
    order = np.argsort(-counts)[:max_sources]
    recon = job.out_frame(rid, t)
    progress = base.copy()
    progress[hole] = (40, 40, 40)
    un = hole & np.isin(cat, C.UNRESOLVED)
    mosaic = (base * 0.3).astype(np.uint8)
    mosaic[un] = checker(H, W)[un]
    covered = np.zeros((H, W), bool)
    for rank, oi in enumerate(order):
        sidx = int(ids[oi])
        col = _distinct(rank)
        contrib = rec_px & (src == sidx)
        second = hole & (src2 == sidx)
        mosaic[contrib] = col
        progress[contrib] = recon[contrib]
        covered |= contrib
        # the source frame, with the pixels it supplied marked at their source positions
        src_img = job.frames[sidx].copy()
        ys, xs = np.nonzero(contrib)
        q = sxy[ys, xs]
        okq = np.isfinite(q).all(1)
        qi = np.rint(q[okq]).astype(int)
        inb = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < H)
        qi = qi[inb]
        m = np.zeros((H, W), np.uint8)
        m[qi[:, 1], qi[:, 0]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        src_img[m] = (src_img[m] * 0.35 + np.array(col) * 0.65).astype(np.uint8)
        vis = (base * 0.3).astype(np.uint8)
        vis[contrib] = recon[contrib]
        e = cv2.morphologyEx(contrib.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        vis[e] = col
        name = f"s{sidx:05d}_l0"
        cv2.imwrite(str(d / f"{name}_src.jpg"), src_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(d / f"{name}_vis.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(d / f"{name}_prog.jpg"), progress, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rec = next((r for r in fi.get("sources", []) if r.get("s") == sidx and r.get("status") == "used"), {})
        out["sources"].append({"frame": sidx, "layer": 0, "dt": sidx - t, "time": ts[sidx] if sidx < len(ts) else None,
                               "visible_px": int((contrib | second).sum()), "provided_px": int(contrib.sum()),
                               "visible_pct": round(100 * (contrib | second).sum() / max(1, hole.sum()), 2),
                               "cumulative_pct": round(100 * covered[hole].mean(), 2),
                               "colour": "#%02x%02x%02x" % (col[2], col[1], col[0]),
                               "align": rec.get("align"), "geo_px": rec.get("geo_px"), "ring_err": rec.get("ring_err"),
                               **({"clean_plate": {k: plates[sidx].get(k) for k in ("level", "err", "applied_gain", "stable_run", "post_contact",
                                                                                     "direct", "residual")}} if sidx in plates else {}),
                               "images": {"source": f"{name}_src.jpg", "visible": f"{name}_vis.jpg", "progress": f"{name}_prog.jpg"}})
    rest = rec_px & ~covered
    mosaic[rest] = (200, 200, 200)
    cv2.imwrite(str(d / "mosaic.jpg"), mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])
    out["mosaic"] = "mosaic.jpg"
    out["other_sources_px"] = int(rest.sum())
    out["unresolved_px"] = int(un.sum())
    out["n_distinct_sources"] = int(len(ids))
    _w(d / "tm.json", out)
    return out


def plate_image(job: Job, rid, t):
    """The frozen background plate of the shot containing frame t (HYBRID's memory in reference coordinates):
    median of valid observations; red = never observed in the sampled frames. Cached per run and shot."""
    from .plate import ShotPlate
    geo = job.geometry()
    shot = next((tuple(s) for s in geo.shots if s[0] <= t < s[1]), None)
    if shot is None:
        raise ValueError("frame outside every shot")
    d = job.run_dir(rid) / "tm"
    d.mkdir(parents=True, exist_ok=True)
    name = f"plate_{shot[0]:05d}.jpg"
    meta_p = d / (name + ".json")
    if (d / name).exists() and meta_p.exists():
        return json.loads(meta_p.read_text())
    _, exclude, _ = job.masks()
    dyn = job.dynamic()
    P = ShotPlate(list(job.frames.frames), list(exclude), geo, shot, dyn).build()
    img = P.plate.copy()
    never = P.count == 0
    img[never] = (img[never] * 0.3 + np.array(RED) * 0.7).astype(np.uint8)
    cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    info = {"image": name, "shot": list(shot), "canvas": [P.cw, P.ch], "samples": len(P.samples),
            "observed_pct": round(100 * float((~never).mean()), 2)}
    _w(meta_p, info)
    return info


def time_machine(job: Job, rid, t):
    """Re-runs the reconstruction of frame t with tracing enabled and returns the actual per-source contributions."""
    from .reconstruct import ReconConfig, Reconstructor
    s = job.summary(rid)
    if s.get("engine") in ("memory", "cleanplate"):
        return time_machine_memory(job, rid, t)
    cfg = ReconConfig(**s["config"])
    remove, exclude, _ = job.masks()
    geo = job.geometry()
    rec = Reconstructor(list(job.frames.frames), list(remove), list(exclude), [tuple(x) for x in geo.shots], geo, cfg)
    r = rec.frame(t, trace=True)
    d = job.run_dir(rid) / "tm" / f"{t:05d}"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.jpg"):
        old.unlink()
    H, W = job.frames[0].shape[:2]
    hole = remove[t]
    out = {"t": t, "hole_px": int(hole.sum()), "sources": [], "info": {k: v for k, v in r.info.items() if not k.startswith("_") and k != "trace_meta"}}
    if not r.trace:
        return out
    y0, y1, x0, x1 = r.info["trace_meta"]["roi"]
    gy, gx, dom_src, ok = r.info["_dom"]
    covered = np.zeros((H, W), bool)
    ts = job.meta.get("timestamps", [])
    base = job.frames[t]
    cv2.imwrite(str(d / "target.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 88])
    tm = base.copy()
    tm[hole] = (tm[hole] * 0.25 + np.array(RED) * 0.75).astype(np.uint8)
    cv2.imwrite(str(d / "mask.jpg"), tm, [cv2.IMWRITE_JPEG_QUALITY, 88])
    progress = base.copy()
    progress[hole] = (40, 40, 40)
    seen = set()
    for k, tr in enumerate(r.trace):
        sidx = tr["s"]
        key = (sidx, tr.get("layer", 0))
        if key in seen:
            continue
        seen.add(key)
        contrib = np.zeros((H, W), bool)
        sel = ok & (dom_src == sidx)
        contrib[gy[sel], gx[sel]] = True
        valid_full = np.zeros((H, W), bool)
        valid_full[y0:y1, x0:x1] = tr["valid"]
        visible = valid_full & hole
        warped = np.zeros((H, W, 3), np.uint8)
        warped[y0:y1, x0:x1] = np.clip(tr["col"], 0, 255).astype(np.uint8)
        # source thumbnail with its usable region (lime) and the region it ended up providing (sky)
        src_img = job.frames[sidx].copy()
        vis = base.copy()
        vis = (vis * 0.3).astype(np.uint8)
        vis[visible] = warped[visible]
        e1 = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        vis[e1] = LIME
        e2 = cv2.morphologyEx(contrib.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        vis[e2] = SKY
        progress[contrib] = job.out_frame(rid, t)[contrib] if (job.run_dir(rid) / "out" / f"{t:05d}.jpg").exists() else warped[contrib]
        covered |= contrib
        name = f"s{sidx:05d}_l{tr.get('layer', 0)}"
        cv2.imwrite(str(d / f"{name}_src.jpg"), src_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(d / f"{name}_vis.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(d / f"{name}_prog.jpg"), progress, [cv2.IMWRITE_JPEG_QUALITY, 85])
        out["sources"].append({"frame": int(sidx), "layer": int(tr.get("layer", 0)), "dt": int(sidx - t), "time": ts[sidx] if sidx < len(ts) else None,
                               "visible_px": int(visible.sum()), "provided_px": int(contrib.sum()),
                               "visible_pct": round(100 * visible.sum() / max(1, hole.sum()), 2),
                               "cumulative_pct": round(100 * covered[hole].mean(), 2) if hole.any() else 0,
                               "images": {"source": f"{name}_src.jpg", "visible": f"{name}_vis.jpg", "progress": f"{name}_prog.jpg"}})
    _w(d / "tm.json", out)
    return out


# ----------------------------------------------------------------------------------------------- geometry lab
def matches_image(job: Job, t, k=5):
    geo = job.geometry()
    T = len(job.frames)
    s = min(T - 1, t + k)
    p = geo.direct(t, s)
    a, b = job.frames[t], job.frames[s]
    H, W = a.shape[:2]
    canvas = np.hstack([a, b]).copy()
    if p.pts_s is not None and len(p.pts_s):
        inl = p.inlier_mask if p.inlier_mask is not None else np.zeros(len(p.pts_s), bool)
        # readable subset: up to 120 inliers and 60 outliers (counts in the header are for all matches)
        rng = np.random.default_rng(0)
        ii, oo = np.nonzero(inl)[0], np.nonzero(~inl)[0]
        idx = np.concatenate([rng.choice(ii, min(120, len(ii)), replace=False) if len(ii) else ii,
                              rng.choice(oo, min(60, len(oo)), replace=False) if len(oo) else oo]).astype(int)
        for i in idx:
            c = LIME if inl[i] else RED
            x0, y0 = p.pts_s[i]
            x1, y1 = p.pts_t[i]
            cv2.line(canvas, (int(x0), int(y0)), (int(x1 + W), int(y1)), c, 1, cv2.LINE_AA)
            cv2.circle(canvas, (int(x0), int(y0)), 2, c, -1)
            cv2.circle(canvas, (int(x1 + W), int(y1)), 2, c, -1)
    _, exclude, _ = job.masks()
    for off, f in ((0, t), (W, s)):
        e = cv2.morphologyEx(exclude[f].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(e)
        canvas[ys, xs + off] = (128, 128, 128)
    info = {"t": t, "s": s, "ok": p.ok, "inliers": p.inliers, "matches": p.matches, "rms": None if not np.isfinite(p.rms) else round(p.rms, 3), "reason": p.reason}
    return canvas, info


def residual_image(job: Job, t, k=10):
    """Global vs pairwise alignment, measured on rigid (epipolar-consistent) matches between frame t and t+k:
    left = composed frame-to-frame chain, right = direct pairwise homography. Each match is drawn at its true
    position in frame t with a line to where the transform puts it (x3); colour = residual (lime < 2 px,
    amber 2-6 px, red > 6 px). Blue crosses: correspondences that violate the rigid-scene constraint (movers)."""
    from .geometry import rigid_matches
    geo = job.geometry()
    T = len(job.frames)
    s = min(T - 1, t + k) if t + k < T else max(0, t - k)
    base = job.frames[t]
    H_, W_ = base.shape[:2]
    info = {"t": t, "s": s}
    panels = []
    rm = rigid_matches(geo, s, t)
    a_all, b_all = geo.match(s, t)
    chain = None
    if geo.chain_ok[s] and geo.chain_ok[t]:
        chain = np.linalg.inv(geo.chain[t]) @ geo.chain[s]
    d = geo.direct(s, t)
    Hd = d.H if d.ok else None
    if Hd is None:
        d2 = geo.direct(t, s)
        Hd = np.linalg.inv(d2.H) if d2.ok else None
    for name, Hm in (("chain", chain), ("direct", Hd)):
        img = (base * 0.55).astype(np.uint8)
        if rm is not None and Hm is not None:
            ps, pt = rm
            q = cv2.perspectiveTransform(ps.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
            r = np.linalg.norm(q - pt, axis=1)
            for (x, y), (qx, qy), e in zip(pt, q, r):
                c = LIME if e < 2 else ((0, 170, 255) if e < 6 else RED)
                ex, ey = x + 3 * (qx - x), y + 3 * (qy - y)
                cv2.line(img, (int(x), int(y)), (int(ex), int(ey)), c, 1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), 2, c, -1)
            info[name] = {"p50": round(float(np.median(r)), 2), "p90": round(float(np.percentile(r, 90)), 2), "n": int(len(r))}
        else:
            info[name] = None
        title = "COMPOSED CHAIN (frame to frame)" if name == "chain" else "DIRECT PAIRWISE HOMOGRAPHY"
        panels.append(label(img, title, "no transform" if info[name] is None else f"rigid-match residual: median {info[name]['p50']} px, p90 {info[name]['p90']} px (lines x3)"))
    if rm is not None and len(a_all):
        rig = {(round(float(x), 1), round(float(y), 1)) for x, y in rm[1]}
        bad = [(x, y) for x, y in b_all if (round(float(x), 1), round(float(y), 1)) not in rig]
        for img in panels:
            for x, y in bad:
                cv2.drawMarker(img, (int(x), int(y)), (255, 140, 40), cv2.MARKER_TILTED_CROSS, 7, 1)
        info["non_rigid"] = len(bad)
        info["rigid"] = int(len(rm[1]))
    sep = np.full((H_, 6, 3), 255, np.uint8)
    return np.hstack([panels[0], sep, panels[1]]), info


def flow_image(job: Job, t, k=1):
    """Residual motion after homography alignment of frame t to t+k (what one plane cannot explain = parallax / movers)."""
    geo = job.geometry()
    s = min(len(job.frames) - 1, t + k)
    p = geo.pair(t, s)
    a, b = job.frames[t], job.frames[s]
    H, W = a.shape[:2]
    wa = cv2.warpPerspective(a, p.H, (W, H)) if p.ok else a
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(cv2.cvtColor(wa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
    hsv = np.zeros((H, W, 3), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * 40, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), {"aligned": p.ok, "method": p.method, "median_residual_px": round(float(np.median(mag)), 3)}


def mosaic(job: Job, max_side=2400, step=None):
    """Mask-aware median mosaic in the reference frame of the first shot (static, pan and rotation shots)."""
    geo = job.geometry()
    _, exclude, _ = job.masks()
    a, b = geo.shots[0]
    idx = [t for t in range(a, b) if geo.chain_ok[t]]
    if not idx:
        return None, {"error": "no registered frames"}
    step = step or max(1, len(idx) // 40)
    idx = idx[::step]
    H, W = job.frames[0].shape[:2]
    c = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32).reshape(-1, 1, 2)
    pts = np.concatenate([cv2.perspectiveTransform(c, geo.chain[t]) for t in idx]).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0))
    x1, y1 = np.ceil(pts.max(0))
    sc = min(1.0, max_side / max(x1 - x0, y1 - y0))
    MW, MH = int((x1 - x0) * sc), int((y1 - y0) * sc)
    if MW * MH > 6e6:
        return None, {"error": "mosaic too large (camera moved too far for one plane)"}
    Tm = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc], [0, 0, 1]])
    stack = np.full((len(idx), MH, MW, 3), np.nan, np.float32)
    for i, t in enumerate(idx):
        Hm = Tm @ geo.chain[t]
        img = cv2.warpPerspective(job.frames[t], Hm, (MW, MH)).astype(np.float32)
        v = cv2.warpPerspective((~exclude[t]).astype(np.uint8) * 255, Hm, (MW, MH)) >= 250
        stack[i][v] = img[v]
    with np.errstate(all="ignore"):
        med = np.nanmedian(stack, 0)
    cov = np.isfinite(med[..., 0])
    out = np.where(cov[..., None], np.nan_to_num(med), 0).astype(np.uint8)
    out[~cov] = (40, 40, 200)
    return out, {"frames_used": len(idx), "size": [MW, MH], "coverage": round(float(cov.mean()), 4), "shot": [a, b]}


# ----------------------------------------------------------------------------------------------- exports
def checker(h, w, cell=12, a=70, b=120):
    yy, xx = np.mgrid[0:h, 0:w]
    v = np.where(((yy // cell) + (xx // cell)) % 2 == 0, a, b).astype(np.uint8)
    return np.repeat(v[..., None], 3, -1)


def unresolved_mask(job: Job, rid, t):
    """Pixels the run was asked to remove but could not: still the original footage (X-RAY PURE)."""
    cat = job.prov(rid, t)["cat"]
    return np.isin(cat, C.UNRESOLVED)


def pure_view(job: Job, rid, t, img=None):
    """X-RAY PURE preview: unresolved pixels are shown as a checkerboard, never as the original passing for removed."""
    out = (job.out_frame(rid, t) if img is None else img).copy()
    un = unresolved_mask(job, rid, t)
    if un.any():
        out[un] = checker(*out.shape[:2])[un]
        edge = un & ~cv2.erode(un.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)   # inner outline only
        out[edge] = RED
    return out


def run_unresolved_px(job: Job, rid):
    return sum(int(unresolved_mask(job, rid, t).sum()) for t in range(len(job.frames)))


def edge_blend(orig, rec, mask, band=3.0, tau=10.0, offset=True):
    """Background-only inward edge blending (Final Quality Pass). Only pixels INSIDE `mask` change; outside it the
    result is `orig` bit for bit.

    The removal mask carries a safety margin, so its outer band is mostly background in the original frame. There, and
    only where the original pixel AGREES with the reconstruction (max channel difference, dilated 3x3 so isolated chance
    matches next to the subject do not count; weight exp(-(d/tau)^2)), the original is mixed back in with a weight that
    falls from 1 at the mask edge to 0 at `band` px inside. A pixel of the removed subject disagrees with the
    reconstruction and keeps the reconstruction: the subject is never blended back.
    offset: the agreeing margin pixels also measure the residual exposure difference (original - reconstruction); it
    is spread over the mask (push-pull membrane, clipped to +-tau) and added to the reconstruction, so the interior
    meets the margin without a step. Without agreeing margin pixels nothing changes."""
    m = mask.astype(bool)
    if not m.any():
        return orig.copy()
    o = orig.astype(np.float32)
    r = rec.astype(np.float32)
    d_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    diff = cv2.dilate(np.abs(o - r).max(-1), np.ones((3, 3), np.uint8))
    agree = np.exp(-(diff / tau) ** 2) * m
    near = m & (d_in <= band + 0.5)
    if offset:
        from .fill import push_pull
        kn = near & (agree > 0.6)
        if kn.sum() > 20:
            off = np.zeros_like(o)
            off[kn] = (o - r)[kn]
            off = np.clip(push_pull(off, kn), -tau, tau)
            off = cv2.GaussianBlur(off, (0, 0), 3.0)
            r = np.where(m[..., None], r + off, r)
            diff = cv2.dilate(np.abs(o - r).max(-1), np.ones((3, 3), np.uint8))
            agree = np.exp(-(diff / tau) ** 2) * m
    w = np.clip(1.0 - (d_in - 1.0) / max(band, 1e-3), 0, 1) * agree * near
    out = w[..., None] * o + (1 - w[..., None]) * r
    out = np.where(m[..., None], out, o)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def composite_native(full, rec, sel, edge="hard", up_native=None):
    """Native-resolution composite of a processing-resolution result. The removal mask is dilated by one processing
    pixel so the person's anti-aliased edge at native resolution is covered; outside it every pixel is the original
    decode. edge='hard': inside, the upscaled reconstruction (no blend). edge='bg': background-only inward blending
    (edge_blend): the original returns only in the mask's margin and only where it agrees with the reconstruction."""
    msk = cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8))
    if not msk.any():
        return full
    H, W = full.shape[:2]
    up = cv2.resize(rec, (W, H), interpolation=cv2.INTER_CUBIC) if up_native is None else up_native
    mu = cv2.resize(msk.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5
    if edge == "bg":
        sc = W / rec.shape[1]
        return edge_blend(full, up, mu, band=max(2.0, 2.0 * sc))
    out = full.copy()
    out[mu] = up[mu]
    return out


class NativePlates:
    """CLEAN PLATE native detail: clean-plate pixels are re-taken from the NATIVE-resolution source frames (warped by
    the shot homography scaled to native px), so a plate is as sharp as the original footage instead of an upscaled
    processing-resolution copy. The processing result's low-frequency corrections (per-moment gain, seam offset,
    feathering) are kept: native = upscale(result) + (native plate - upscale(processing plate)), on plate pixels only."""

    def __init__(self, job: Job, rid, budget_mb=1500, say=lambda **k: None):
        self.job, self.rid = job, rid
        m = job.meta
        pr, src = m["processing"], m["source"]
        self.Wp, self.Hp = pr["width"], pr["height"]
        self.Wn, self.Hn = src["display_width"] - src["display_width"] % 2, src["display_height"] - src["display_height"] % 2
        sx, sy = self.Wn / self.Wp, self.Hn / self.Hp
        self.S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]], np.float64)
        self.geo = job.geometry()
        self.infos = json.load(open(job.run_dir(rid) / "frames.json"))
        T = len(job.frames)
        use = np.zeros(T, np.int64)
        for t in range(T):
            for pl in self.infos[t].get("plates", []):
                use[pl["s"]] += pl.get("px", 0)
        per = self.Wn * self.Hn * 3 / 2 ** 20
        keep = [int(s) for s in np.argsort(-use) if use[s] > 0][: max(0, int(budget_mb / per))]
        self.keep = set(keep)
        self.cache = {}
        nat = video.decode_native(job.input, src, pr["start"], pr["duration"], pr["stride"], T)
        for t in range(T):
            try:
                f = next(nat)
            except StopIteration:
                break
            if t in self.keep:
                self.cache[t] = f[: self.Hn, : self.Wn].copy()
            if t % 40 == 0:
                say(stage="native plate sources", done=t + 1, total=T)
        self.dropped = int((use > 0).sum()) - len(self.cache)

    def up_native(self, t, rec, prov):
        """Native composite candidate for frame t (the whole frame; composite_native picks the affected pixels)."""
        up = cv2.resize(rec, (self.Wn, self.Hn), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        cat = prov["cat"]
        clean = np.isin(cat, C.CLEAN)
        if not clean.any():
            return np.clip(up, 0, 255).astype(np.uint8)
        gains = {pl["s"]: np.array(pl.get("applied_gain", pl.get("gain", [1, 1, 1])), np.float32) for pl in self.infos[t].get("plates", [])}
        src, src2 = prov["src"].astype(np.int32), prov["src2"].astype(np.int32)
        w0, w1 = prov["w01"][..., 0].astype(np.float32), prov["w01"][..., 1].astype(np.float32)
        ws = np.maximum(w0 + np.where(src2 >= 0, w1, 0), 1e-3)
        detail = np.zeros((self.Hn, self.Wn, 3), np.float32)
        cover = np.zeros((self.Hn, self.Wn), np.float32)
        for s in np.unique(np.concatenate([src[clean], src2[clean & (src2 >= 0)]])):
            s = int(s)
            if s not in self.cache:
                continue
            wp = np.where(clean & (src == s), w0, 0) + np.where(clean & (src2 == s), w1, 0)
            wp = (wp / ws).astype(np.float32)
            if not (wp > 0).any():
                continue
            g = gains.get(s, np.ones(3, np.float32))
            Hst = np.linalg.inv(self.geo.chain[t]) @ self.geo.chain[s]
            Pp = cv2.warpPerspective(self.job.frames[s], Hst, (self.Wp, self.Hp), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32) * g
            Hn = self.S @ Hst @ np.linalg.inv(self.S)
            Pn = cv2.warpPerspective(self.cache[s], Hn, (self.Wn, self.Hn), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32) * g
            d = Pn - cv2.resize(Pp, (self.Wn, self.Hn), interpolation=cv2.INTER_CUBIC)
            wn = cv2.resize(wp, (self.Wn, self.Hn), interpolation=cv2.INTER_LINEAR)
            detail += d * wn[..., None]
            cover += wn
        out = up + detail * np.clip(cover, 0, 1)[..., None] / np.maximum(cover, 1)[..., None]
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)



def export_clean(job: Job, rid, resolution="native", crf=18, audio=True, say=lambda **k: None, cancel=lambda: False,
                 unresolved="checker", edge="bg"):
    """Clean MP4. 'native': full-resolution original frames with ONLY the removal region replaced (upscaled from the
    processing resolution); everything else is the original decode. 'processing': the processing-resolution result.
    unresolved='checker' (default) marks pixels that could not be recovered with a checkerboard; 'original' keeps the
    original footage there and the export is named and tagged PARTIAL REMOVAL.
    edge (native only): 'bg' (default since the Final Quality Pass) background-only inward blending, see edge_blend;
    'hard' every native pixel is the original or the upscaled reconstruction (file name gets _hard)."""
    if unresolved not in ("checker", "original"):
        raise ValueError("unresolved must be checker or original")
    if edge not in ("bg", "hard"):
        raise ValueError("edge must be bg or hard")
    m = job.meta
    pr = m["processing"]
    src = m["source"]
    remove, _, _ = job.masks()
    T = len(job.frames)
    d = job.dir / "exports"
    d.mkdir(exist_ok=True)
    n_un = run_unresolved_px(job, rid)
    summ = job.summary(rid) or {}
    clean_run = summ.get("engine") == "cleanplate"
    nplates = NativePlates(job, rid, say=say) if clean_run and resolution == "native" else None
    partial = unresolved == "original" and n_un > 0
    name = (f"xray_{rid}_{resolution}{'_PARTIAL' if partial else ''}{'_marked' if unresolved == 'checker' and n_un else ''}"
            f"{'_hard' if resolution == 'native' and edge == 'hard' else ''}.mp4")
    out = d / name
    W, H = (src["display_width"], src["display_height"]) if resolution == "native" else (pr["width"], pr["height"])
    W, H = W - W % 2, H - H % 2

    def gen():
        nat = video.decode_native(job.input, src, pr["start"], pr["duration"], pr["stride"], T) if resolution == "native" else None
        for t in range(T):
            if cancel():
                raise InterruptedError("cancelled")
            rec = job.out_frame(rid, t)
            if unresolved == "checker" and n_un:
                un = unresolved_mask(job, rid, t)
                if un.any():
                    rec = rec.copy()
                    rec[un] = checker(*rec.shape[:2])[un]
            if nat is None:
                yield rec
                continue
            try:
                full = next(nat)[:H, :W].copy()
            except StopIteration:
                break
            sel = remove[t]
            upn = None
            if clean_run:
                pv = job.prov(rid, t)
                sel = pv["cat"] != C.ORIGINAL                  # CLEAN PLATE: the whole affected region (person + environment)
                if nplates is not None:
                    upn = nplates.up_native(t, rec, pv)
            if unresolved == "original" and n_un:
                sel = sel & ~unresolved_mask(job, rid, t)      # keep the native original there, not an upscaled copy
            yield composite_native(full, rec, sel, edge=edge, up_native=upn)

    dur = (T / m["fps"]) if m.get("fps") else 0
    has_audio = bool(src.get("audio")) and audio
    n = video.encode(gen(), out, m["fps"], (W, H), job.input if has_audio else None, pr["start"], dur, crf=crf, say=say, total=T)
    info = video.probe(out)
    _w(d / (name + ".json"), {"run": rid, "resolution": resolution, "frames": n, "crf": crf, "audio": has_audio,
                              "duration": info["duration"], "size": [info["display_width"], info["display_height"]],
                              "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "unresolved_px": n_un, "unresolved_mode": unresolved,
                              "status": "PARTIAL REMOVAL" if partial else ("MARKED UNRESOLVED" if n_un else "COMPLETE"),
                              "edge": edge if resolution == "native" else None,
                              "engine": summ.get("engine", "v1"), "mode": summ.get("mode"),
                              "native_plate_detail": (None if nplates is None else
                                                      {"sources_cached": len(nplates.cache), "sources_upscaled": nplates.dropped}),
                              "note": ("native: only the removal region (dilated by 1 processing pixel) differs from the original decode; "
                                       + ("hard edge, no feathering" if edge == "hard" else
                                          "inside it, the original returns only in a 2-processing-px margin band where it agrees with the "
                                          "reconstruction (background-only blending; the removed subject is never blended back)"))})
    return name


def export_versus(job: Job, runs, say=lambda **k: None, cancel=lambda: False, start=0, end=None):
    """Synchronised comparison video for the episode and the V1-vs-improved report: the original next to each run.
    runs: [(run_id, title)]. A PURE run is shown with unresolved pixels as a checkerboard, so nothing unrecovered can
    pass for removed. Same masks, same frames, processing resolution; a diagnostic, never a clean export."""
    T = len(job.frames)
    end = T if end is None else min(T, end)
    d = job.dir / "diagnostics"
    d.mkdir(exist_ok=True)
    name = "versus_" + "_".join(r for r, _ in runs) + (f"_{start}-{end}" if (start, end) != (0, T) else "") + ".mp4"
    modes = {r: (job.summary(r) or {}).get("mode", "pure") for r, _ in runs}
    eng = {r: (job.summary(r) or {}).get("engine", "v1") for r, _ in runs}

    def frame(t):
        tiles = [label(job.frames[t], "ORIGINAL")]
        for r, title in runs:
            img = pure_view(job, r, t) if eng[r] == "memory" and modes[r] == "pure" else job.out_frame(r, t)
            tiles.append(label(img, title))
        h, w = tiles[0].shape[:2]
        if w >= h and len(tiles) == 4:                        # landscape: 2 x 2
            return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        return np.hstack(tiles)                               # portrait: side by side

    f0 = frame(start)
    size = (f0.shape[1] - f0.shape[1] % 2, f0.shape[0] - f0.shape[0] % 2)

    def gen():
        for t in range(start, end):
            if cancel():
                raise InterruptedError("cancelled")
            yield frame(t)[: size[1], : size[0]]

    video.encode(gen(), d / name, job.meta["fps"], size, None, crf=20, say=say, total=end - start)
    return name


def export_diagnostic(job: Job, rid, kind, say=lambda **k: None, cancel=lambda: False):
    """Separate diagnostic videos for episode production (never mixed into clean exports)."""
    T = len(job.frames)
    d = job.dir / "diagnostics"
    d.mkdir(exist_ok=True)
    name = f"diag_{kind}_{rid}.mp4"
    W, H = job.meta["processing"]["width"], job.meta["processing"]["height"]

    def frame(t):
        o = job.frames[t]
        r = job.out_frame(rid, t)
        if kind == "side_by_side":
            return np.hstack([label(o, "ORIGINAL"), label(r, "X-RAY")])
        if kind == "masks":
            return label(mask_overlay(job, t), "SELECTION", "red = remove · lime = protected · grey = not used as evidence")
        if kind == "reality":
            return label(reality_map(job, rid, t), "REALITY MAP", "lime same-position · sky warped · lavender fused · amber low · red unresolved")
        if kind == "confidence":
            return label(confidence_map(job, rid, t), "RELIABILITY", "red low -> lime high (uncalibrated score)")
        if kind == "sources":
            return label(source_map(job, rid, t), "TEMPORAL SOURCE", "blue = from the past · orange = from the future")
        if kind == "quad":
            a = label(o, "ORIGINAL")
            b = label(r, "X-RAY")
            c = label(reality_map(job, rid, t), "REALITY MAP")
            e = label(source_map(job, rid, t), "TEMPORAL SOURCE")
            return np.vstack([np.hstack([a, b]), np.hstack([c, e])])
        raise ValueError("unknown diagnostic")

    f0 = frame(0)
    size = (f0.shape[1] - f0.shape[1] % 2, f0.shape[0] - f0.shape[0] % 2)

    def gen():
        for t in range(T):
            if cancel():
                raise InterruptedError("cancelled")
            yield frame(t)[: size[1], : size[0]]

    video.encode(gen(), d / name, job.meta["fps"], size, None, crf=20, say=say, total=T)
    return name
