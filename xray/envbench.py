"""Environmental-impact benchmark (Phase III): controlled scenes with exact ground truth for what the removed people
did to their surroundings, not only for what was behind them.

    .venv/bin/python -m xray.envbench [--scenes s1,s3] [--engines v1,pure,hybrid,clean,clean_env] [--tag p3_env]

A stationary camera (sub-pixel shake, sensor noise, slight exposure drift) looks at a textured wall over a fabric mat
with soft folds. Real DAVIS people (pixel-accurate cutouts; dcomp.py) walk, stand or sit. Every person casts a soft
shadow; a SITTING person dents the mat (a darker footprint, radial creases that reach beyond their silhouette, and a
small displacement of the fabric texture) which settles after they leave, at once, after a delay, or never.

Ground truth = the same video without the removed people AND without their shadows and dents; protected people and
THEIR shadows stay. The working masks are exact person masks (alpha, dilated 2 px; exclusion of every person dilated
4 px): shadows and deformation are deliberately NOT in the masks, so only environmental restoration can remove them.

Measured separately: the person region (R), the removed people's shadows (SH, outside R), their surface deformation
(DF, outside R and SH), flicker over all affected pixels, protected subject + protected shadow preservation, a 4 px
boundary band, pixels modified away from every affected region, observed coverage, runtime.
Nothing is redistributed: frames are generated in memory (DAVIS cutouts: CC BY 4.0 sequences, local copy).
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C
from . import dcomp
from .synth import texture_rich

W0, H0, T0 = 640, 400, 72
MAT_Y = 0.56                    # mat starts at this fraction of the height


@dataclass
class P:
    role: str                   # remove | protect
    seq: str                    # DAVIS cutout sequence
    keys: list                  # [(t, x_frac)] feet x positions, linearly interpolated; outside the key range: absent
    height: float               # fraction of the frame height
    foot: float                 # foot line, fraction of the frame height
    sit: tuple = ()             # (t0, t1): sitting between these frames (frozen pose, dents the mat)
    settle: int = 0             # frames the dent takes to relax after the person stands up (-1 = never)
    hold: int = 0               # frames the dent stays at full strength after they stand up, before relaxing
    shadow: float = 0.42        # shadow darkening depth (0 = none)
    shadow_dir: float = 1.0     # shadow falls to the right (+1) or left (-1)
    flip: bool = False
    start: int = 0


SCENES = {
    "s1_sit_deform": dict(note="walks in, sits on the mat (dent + creases), leaves; the mat relaxes in 8 frames",
                          people=[P("remove", "lucia", [(0, -0.1), (14, 0.42), (50, 0.42), (66, 1.15)], 0.5, 0.86, sit=(15, 50), settle=8)]),
    "s2_leave_disturbed": dict(note="sits from the start, leaves at 28; the dent lingers to 52, relaxes by 60 (clean state only in the future)",
                               people=[P("remove", "hike", [(0, 0.4), (28, 0.4), (40, -0.2)], 0.48, 0.86, sit=(0, 28), hold=24, settle=8, flip=True)]),
    "s3_shadows": dict(note="one walker with a long soft cast shadow",
                       people=[P("remove", "lady-running", [(0, 0.05), (72, 0.95)], 0.6, 0.9, shadow=0.5, shadow_dir=1.0)]),
    "s4_overlap": dict(note="three walkers overlapping mid-clip, each with a shadow",
                       people=[P("remove", "lucia", [(0, 0.05), (72, 0.8)], 0.55, 0.88),
                               P("remove", "crossing", [(0, 0.95), (72, 0.2)], 0.5, 0.85, flip=True, shadow_dir=-1.0),
                               P("remove", "hike", [(10, 0.0), (72, 0.6)], 0.62, 0.92, start=5)]),
    "s5_protected_after": dict(note="two removed walkers leave by 30; the protected subject enters at 34 (their shadow must stay)",
                               people=[P("remove", "lucia", [(0, 0.3), (30, -0.15)], 0.55, 0.88, flip=True, shadow_dir=-1.0),
                                       P("remove", "crossing", [(0, 0.6), (30, 1.15)], 0.5, 0.86),
                                       P("protect", "lady-running", [(34, 1.1), (72, 0.35)], 0.62, 0.92, flip=True, shadow=0.45)]),
    "s6_future_only": dict(note="stands in place until 45 then leaves: the background is only visible in the future",
                           people=[P("remove", "hike", [(0, 0.5), (45, 0.52), (60, 1.2)], 0.6, 0.9, sit=(0, 45), settle=0)]),
    "s7_staggered": dict(note="two seated people leave at 20 and 50: their regions clear at different times",
                         people=[P("remove", "lucia", [(0, 0.25), (20, 0.25), (32, -0.2)], 0.46, 0.86, sit=(0, 20), settle=6),
                                 P("remove", "schoolgirls", [(0, 0.7), (50, 0.7), (62, 1.2)], 0.48, 0.86, sit=(0, 50), settle=6)]),
    "s8_no_clean": dict(note="sits for the whole clip: the mat under them is never observed",
                        people=[P("remove", "lucia", [(0, 0.5), (72, 0.5)], 0.5, 0.86, sit=(0, 72), settle=-1)]),
}


# ----------------------------------------------------------------------------------------------- the world
def _fabric(rng, h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = np.full((h, w), 196.0, np.float32)
    for _ in range(9):                                   # soft folds: oriented ridges
        a = rng.uniform(0, math.pi)
        c = rng.uniform(-0.3, 1.3) * w
        d = (xx * math.cos(a) + yy * math.sin(a) - c)
        wd = rng.uniform(6, 22)
        v += rng.uniform(-14, 14) * np.exp(-(d / wd) ** 2) * (1 + 0.5 * np.sin(d / wd))
    n = cv2.resize(rng.random((h // 6 + 2, w // 6 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    v += (n - 0.5) * 14 + rng.normal(0, 2.0, (h, w))
    img = np.stack([v * 0.98, v * 1.0, v * 1.02], -1)
    return np.clip(img, 0, 255)


def _dent(h, w, cx, cy, r, a):
    """Shading and displacement of a sitting contact (strength a in 0..1). Footprint ellipse rx = r, ry = 0.42 r;
    creases reach ~1.7 r. Returns (shade factor HxW, dx, dy)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ex, ey = (xx - cx) / r, (yy - cy) / (0.42 * r)
    rho = np.sqrt(ex ** 2 + ey ** 2) + 1e-6
    th = np.arctan2(ey, ex)
    shade = 1.0 - a * (0.16 * np.exp(-rho ** 2) + 0.10 * np.cos(7 * th) ** 2 * np.exp(-((rho - 1.25) / 0.32) ** 2))
    pull = a * 3.5 * np.exp(-((rho - 0.9) / 0.5) ** 2)
    return shade.astype(np.float32), (-pull * ex / rho).astype(np.float32), (-pull * ey / rho).astype(np.float32)


@dataclass
class EnvScene:
    name: str
    frames: list
    gt: list
    remove: list
    protect: list
    exclude: list
    person_rgb: list
    shadow_rm: list             # removed people's shadow region (outside R)
    deform_rm: list             # removed people's deformation region (outside R and shadows)
    shadow_pro: list            # protected people's shadow region (must be preserved)
    meta: dict = field(default_factory=dict)


def _x(keys, t):
    if t < keys[0][0] or t > keys[-1][0]:
        return None
    for (t0, x0), (t1, x1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            return x0 + (x1 - x0) * (t - t0) / max(1e-6, t1 - t0)
    return keys[-1][1]


def _strength(p: P, t):
    if not p.sit:
        return 0.0
    t0, t1 = p.sit
    if t0 <= t < t1:
        return min(1.0, (t - t0 + 1) / 4.0) if t0 > 0 else 1.0
    if t >= t1:
        if p.settle < 0:
            return 1.0
        u = t - t1
        if u < p.hold:
            return 1.0
        u -= p.hold
        return max(0.0, 1.0 - u / max(1, p.settle)) if p.settle else 0.0
    return 0.0


def build(name, T=T0, seed=11, cut=None) -> EnvScene:
    spec = SCENES[name]
    rng = np.random.default_rng(seed + sum(map(ord, name)))
    H, W = H0, W0
    cut = cut or dcomp.default_cutouts()
    wall = texture_rich(np.random.default_rng(seed), H, W).astype(np.float32) * 0.75 + 40
    mat = _fabric(rng, H, W)
    my = int(MAT_Y * H)
    base = wall.copy()
    base[my:] = mat[my:]
    # camera: smooth sub-pixel shake, exposure drift, sensor noise
    jx = np.cumsum(rng.normal(0, 0.12, T)); jx -= jx.mean()
    jy = np.cumsum(rng.normal(0, 0.12, T)); jy -= jy.mean()
    gain = 1.0 + 0.02 * np.sin(np.linspace(0, 2 * math.pi, T) + rng.uniform(0, 6))
    sit_pose = {}
    out = {k: [] for k in ("frames", "gt", "remove", "protect", "exclude", "person_rgb", "shadow_rm", "deform_rm", "shadow_pro")}
    for t in range(T):
        # environment state with all contacts (input) and with protected contacts only (ground truth)
        env_in = base.copy()
        env_gt = base.copy()
        dmask = np.zeros((H, W), bool)
        for p in spec["people"]:
            a = _strength(p, t)
            if a <= 0:
                continue
            xs = [x for _, x in p.keys]
            sx = _x(p.keys, min(max(t, p.sit[0]), p.sit[1] - 1)) if p.sit else None
            if sx is None:
                continue
            cx, cy = sx * W, p.foot * H - 0.03 * H
            r = 0.36 * p.height * H
            shade, dx, dy = _dent(H, W, cx, cy, r, a)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            tgt = env_in if p.role == "remove" else None
            for img in ([env_in] if p.role == "remove" else [env_in, env_gt]):
                warped = cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                img[my:] = (warped * shade[..., None])[my:]
            if p.role == "remove":
                dmask |= (np.abs(shade - 1) > 0.012) | (np.hypot(dx, dy) > 0.4)
        dmask[:my] = False
        # shadows and people
        comp = env_in.copy()
        gt = env_gt.copy()
        rem = np.zeros((H, W), bool)
        pro = np.zeros((H, W), bool)
        allp = np.zeros((H, W), bool)
        rgb = np.zeros((H, W, 3), np.float32)
        sh_rm = np.zeros((H, W), np.float32)
        sh_pro = np.zeros((H, W), np.float32)
        placed = []
        for k, p in enumerate(spec["people"]):
            x = _x(p.keys, t)
            if x is None:
                continue
            sitting = bool(p.sit) and p.sit[0] <= t < p.sit[1]
            if sitting:
                if k not in sit_pose:
                    sit_pose[k] = cut.get(p.seq, 1, p.start)
                c = sit_pose[k]
                hgt = p.height * 0.62                     # a seated person is shorter
            else:
                c = cut.get(p.seq, 1, p.start + t)
                hgt = p.height
            if c is None:
                continue
            img, m = c
            s = hgt * H / img.shape[0]
            nw, nh = max(2, int(round(img.shape[1] * s))), max(2, int(round(img.shape[0] * s)))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            al = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA), (3, 3), 0.7)
            if p.flip:
                img, al = img[:, ::-1], al[:, ::-1]
            fx, fy = x * W, p.foot * H
            X0, Y0 = int(round(fx - nw / 2)), int(round(fy - nh))
            placed.append((p, img, al, X0, Y0, nw, nh))
            if p.shadow > 0:
                shm = np.zeros((H, W), np.float32)
                ln = (0.55 if not sitting else 0.35) * hgt * H
                cv2.ellipse(shm, (int(fx + p.shadow_dir * ln * 0.55), int(fy - 2)), (int(ln * 0.6), max(3, int(0.05 * H))), 0, 0, 360, 1.0, -1)
                shm = cv2.GaussianBlur(shm, (0, 0), max(2.0, 0.045 * hgt * H))
                shm[: int(MAT_Y * H) - 4] *= 0.6               # weaker on the wall
                (sh_rm if p.role == "remove" else sh_pro)[...] = np.maximum((sh_rm if p.role == "remove" else sh_pro), shm * p.shadow)
        comp *= (1 - np.maximum(sh_rm, sh_pro))[..., None]
        gt *= (1 - sh_pro)[..., None]
        for p, img, al, X0, Y0, nw, nh in sorted(placed, key=lambda q: q[0].foot):
            xa, ya, xb, yb = max(0, X0), max(0, Y0), min(W, X0 + nw), min(H, Y0 + nh)
            if xa >= xb or ya >= yb:
                continue
            ai = al[ya - Y0:yb - Y0, xa - X0:xb - X0, None]
            ii = img[ya - Y0:yb - Y0, xa - X0:xb - X0].astype(np.float32)
            comp[ya:yb, xa:xb] = comp[ya:yb, xa:xb] * (1 - ai) + ii * ai
            on = np.zeros((H, W), bool)
            on[ya:yb, xa:xb] = ai[..., 0] > 0.02
            allp |= on
            if p.role == "remove":
                rem |= on
                rgb[ya:yb, xa:xb] = np.where(ai > 0.02, ii, rgb[ya:yb, xa:xb])
            else:
                gt[ya:yb, xa:xb] = gt[ya:yb, xa:xb] * (1 - ai) + ii * ai
                pro |= on
                rem &= ~on
        # camera
        M = np.float32([[1, 0, jx[t]], [0, 1, jy[t]]])
        cam = lambda im, fl=cv2.INTER_LINEAR: cv2.warpAffine(im, M, (W, H), flags=fl, borderMode=cv2.BORDER_REFLECT)
        noise = rng.normal(0, 1.6, (H, W, 3)).astype(np.float32)
        frame = np.clip(cam(comp) * gain[t] + noise, 0, 255).astype(np.uint8)
        gtf = np.clip(cam(gt) * gain[t] + noise, 0, 255).astype(np.uint8)    # same noise: only the content differs
        cm = lambda b: cam(b.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
        R, Pm = cm(rem), cm(pro)
        out["frames"].append(frame)
        out["gt"].append(gtf)
        out["remove"].append(R)
        out["protect"].append(Pm)
        out["exclude"].append(cm(allp))
        out["person_rgb"].append(cam(rgb))
        SH = cm(sh_rm > 0.04) & ~R & ~Pm
        out["shadow_rm"].append(SH)
        out["deform_rm"].append(cm(dmask) & ~R & ~SH & ~Pm)
        out["shadow_pro"].append(cm(sh_pro > 0.04) & ~Pm)
    return EnvScene(name, **out, meta={"note": spec["note"], "T": T})


def masks(sc: EnvScene, dil_remove=2, dil_excl=4):
    k1 = np.ones((2 * dil_remove + 1,) * 2, np.uint8)
    k2 = np.ones((2 * dil_excl + 1,) * 2, np.uint8)
    rem = [cv2.dilate(r.astype(np.uint8), k1).astype(bool) & ~p for r, p in zip(sc.remove, sc.protect)]
    exc = [cv2.dilate(e.astype(np.uint8), k2).astype(bool) for e in sc.exclude]
    return rem, exc, list(sc.protect)


# ----------------------------------------------------------------------------------------------- engines
def _prov_from(r):
    conf8 = np.where(np.isfinite(r.conf), np.clip(r.conf, 0, 1) * 254 + 1, 0).astype(np.uint8)
    return {"cat": r.cat, "conf": conf8, "src": r.src, "src2": r.src2, "w01": r.w01, "nobs": r.nobs,
            "sxy": np.nan_to_num(r.sxy, nan=-1).astype(np.float16)}


def run_engines(sc: EnvScene, engines, say=print):
    from .dynamic import motion_foreground
    from .geometry import Geometry, detect_cuts
    from .memory import MemoryConfig, MemoryEngine
    from .reconstruct import ReconConfig, Reconstructor
    rem, exc, pro = masks(sc)
    fr = sc.frames
    shots, _ = detect_cuts(fr)
    geo = Geometry(fr, exc, shots).build_chain()
    dyn = motion_foreground(fr, geo, exc)
    res = {}
    timing = {}
    pure = None
    need_pure = any(e in engines for e in ("pure", "hybrid", "clean", "clean_env"))
    if need_pure:
        t0 = time.perf_counter()
        eng = MemoryEngine(fr, rem, exc, shots, geo, MemoryConfig(direct=True), dynamic=dyn)
        pure = [eng.frame(t) for t in range(len(fr))]
        timing["pure"] = time.perf_counter() - t0
        if "pure" in engines:
            res["pure"] = ([r.out for r in pure], [r.cat for r in pure])
    if "hybrid" in engines:
        import copy
        from .plate import hybrid_complete
        t0 = time.perf_counter()
        hy = copy.deepcopy(pure)
        hybrid_complete(hy, fr, rem, exc, geo, shots, dynamic=dyn, method="lama")
        timing["hybrid"] = timing["pure"] + time.perf_counter() - t0
        res["hybrid"] = ([r.out for r in hy], [r.cat for r in hy])
    if "v1" in engines:
        t0 = time.perf_counter()
        rc = Reconstructor(fr, rem, exc, shots, geo, ReconConfig())
        v = [rc.frame(t) for t in range(len(fr))]
        timing["v1"] = time.perf_counter() - t0
        res["v1"] = ([r.out for r in v], [r.cat for r in v])
    for name, env in (("clean", False), ("clean_env", True)):
        if name not in engines:
            continue
        from .cleanplate import CleanPlateEngine, PlateConfig
        t0 = time.perf_counter()
        ce = CleanPlateEngine(fr, rem, exc, pro, dyn, geo, PlateConfig(env=env), base=lambda t: (pure[t].out, _prov_from(pure[t])))
        ce.run()
        outs, cats = [], []
        for t in range(len(fr)):
            o, p, _ = ce.frame(t)
            outs.append(o)
            cats.append(p["cat"])
        timing[name] = timing["pure"] + time.perf_counter() - t0
        res[name] = (outs, cats)
    return res, timing, rem


def evaluate(sc: EnvScene, outs, cats, remove_used):
    T = len(outs)
    lum = lambda x: x.astype(np.float32).mean(-1) + 1
    acc = {k: [0.0, 0] for k in ("R_se", "SH_se", "DF_se", "ENV_se", "B_se")}
    cnt = dict(R=0, R_obs=0, R_clean=0, R_unres=0, R_gen=0, leak=0, SH=0, SH_fixed=0, DF=0, DF_fixed=0, SH_resid=0.0,
               P=0, P_bad=0, PS=0, PS_bad=0, OUT=0, OUT_mod=0, OUT_harm=0, false_clean=0)
    fl, fl_n = 0.0, 0
    kb = np.ones((9, 9), np.uint8)
    for t in range(T):
        o = outs[t].astype(np.float32)
        g = sc.gt[t].astype(np.float32)
        f = sc.frames[t].astype(np.float32)
        err = np.abs(o - g)
        e1 = err.max(-1)
        cat = cats[t]
        R, SH, DF = sc.remove[t], sc.shadow_rm[t], sc.deform_rm[t]
        for key, m in (("R_se", R), ("SH_se", SH), ("DF_se", DF), ("ENV_se", SH | DF)):
            if m.any():
                acc[key][0] += float((err[m] ** 2).sum()) / 3
                acc[key][1] += int(m.sum())
        band = cv2.dilate(R.astype(np.uint8), kb).astype(bool) & ~cv2.erode(R.astype(np.uint8), kb).astype(bool) & ~SH & ~DF
        if band.any():
            acc["B_se"][0] += float((err[band] ** 2).sum()) / 3
            acc["B_se"][1] += int(band.sum())
        cnt["R"] += int(R.sum())
        cnt["R_obs"] += int((R & np.isin(cat, C.OBSERVED)).sum())
        cnt["R_clean"] += int((R & np.isin(cat, C.CLEAN)).sum())
        cnt["R_unres"] += int((R & np.isin(cat, C.UNRESOLVED)).sum())
        cnt["R_gen"] += int((R & np.isin(cat, C.FALLBACK)).sum())
        cnt["false_clean"] += int((R & np.isin(cat, C.CLEAN) & (e1 > 30)).sum())
        if R.any():
            pr = sc.person_rgb[t]
            sep = np.abs(pr - g).max(-1) > 30
            cnt["leak"] += int((R & sep & (np.abs(o - pr).max(-1) < e1)).sum())
        if SH.any():
            cnt["SH"] += int(SH.sum())
            cnt["SH_fixed"] += int((SH & (e1 < 10)).sum())
            cnt["SH_resid"] += float(np.clip((lum(g) - lum(o)) / lum(g), 0, 1)[SH].sum())
        if DF.any():
            cnt["DF"] += int(DF.sum())
            cnt["DF_fixed"] += int((DF & (e1 < 10)).sum())
        Pm = sc.protect[t]
        if Pm.any():
            cnt["P"] += int(Pm.sum())
            cnt["P_bad"] += int((np.abs(o - f).max(-1)[Pm] > 2).sum())
        PS = sc.shadow_pro[t] & ~R
        if PS.any():
            cnt["PS"] += int(PS.sum())
            cnt["PS_bad"] += int((np.abs(o - f).max(-1)[PS] > 4).sum())
        aff = cv2.dilate((R | SH | DF | remove_used[t]).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
        cnt["OUT"] += int((~aff).sum())
        cnt["OUT_mod"] += int((np.abs(o - f).max(-1)[~aff] > 3).sum())
        # harm: outside the known-affected area the output moved AWAY from the truth (beyond sensor-noise differences)
        cnt["OUT_harm"] += int(((e1 > np.abs(f - g).max(-1) + 8) & ~aff).sum())
        if t + 1 < T:
            U = R | SH | DF | sc.remove[t + 1] | sc.shadow_rm[t + 1] | sc.deform_rm[t + 1]
            if U.any():
                d1 = outs[t + 1].astype(np.float32) - o
                d0 = sc.gt[t + 1].astype(np.float32) - g
                fl += float(np.abs(d1 - d0)[U].mean())
                fl_n += 1
    psnr = lambda a: round(float(10 * np.log10(255 ** 2 / max(a[0] / a[1], 1e-10))), 2) if a[1] else None
    r = lambda a, b: round(a / b, 4) if b else None
    return {"person_psnr": psnr(acc["R_se"]), "person_observed": r(cnt["R_obs"], cnt["R"]), "person_clean_plate": r(cnt["R_clean"], cnt["R"]),
            "person_unresolved": r(cnt["R_unres"], cnt["R"]), "person_generated": r(cnt["R_gen"], cnt["R"]),
            "foreground_leakage": r(cnt["leak"], cnt["R"]), "false_clean_plate": r(cnt["false_clean"], cnt["R"]),
            "shadow_psnr": psnr(acc["SH_se"]), "shadow_restored": r(cnt["SH_fixed"], cnt["SH"]),
            "shadow_leakage": r(cnt["SH_resid"], cnt["SH"]),
            "surface_psnr": psnr(acc["DF_se"]), "surface_restored": r(cnt["DF_fixed"], cnt["DF"]),
            "environment_psnr": psnr(acc["ENV_se"]), "boundary_psnr": psnr(acc["B_se"]),
            "flicker": round(fl / max(fl_n, 1), 3),
            "protect_changed": r(cnt["P_bad"], cnt["P"]), "protect_shadow_changed": r(cnt["PS_bad"], cnt["PS"]),
            "unrelated_modified": r(cnt["OUT_mod"], cnt["OUT"]), "unrelated_harmed": r(cnt["OUT_harm"], cnt["OUT"]),
            "px": {"R": cnt["R"], "SH": cnt["SH"], "DF": cnt["DF"], "P": cnt["P"], "PS": cnt["PS"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--engines", default="v1,pure,hybrid,clean,clean_env")
    ap.add_argument("--tag", default="p3_env")
    ap.add_argument("--videos", action="store_true")
    a = ap.parse_args(argv)
    outd = C.BENCH / a.tag
    outd.mkdir(parents=True, exist_ok=True)
    engines = a.engines.split(",")
    results = {}
    cut = dcomp.default_cutouts()
    for name in a.scenes.split(","):
        t0 = time.perf_counter()
        sc = build(name, cut=cut)
        res, timing, rem = run_engines(sc, engines)
        results[name] = {"note": sc.meta["note"], "engines": {}}
        for e in engines:
            if e in res:
                m = evaluate(sc, res[e][0], res[e][1], rem)
                m["seconds"] = round(timing.get(e, float("nan")), 1)
                results[name]["engines"][e] = m
        print(name, f"{time.perf_counter() - t0:.0f}s", json.dumps({e: {k: v for k, v in m.items() if k in (
            "person_psnr", "shadow_restored", "surface_restored", "environment_psnr", "flicker", "person_observed", "protect_changed")}
            for e, m in results[name]["engines"].items()}), flush=True)
        mid = [8, 30, 55]
        rows = []
        for t in mid:
            tiles = [sc.frames[t], sc.gt[t]] + [res[e][0][t] for e in engines if e in res]
            rows.append(np.hstack([cv2.resize(x, (320, 200)) for x in tiles]))
        cv2.imwrite(str(outd / f"{name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if a.videos:
            from .video import encode
            fr = lambda t: np.hstack([cv2.resize(x, (320, 200)) for x in [sc.frames[t], sc.gt[t]] + [res[e][0][t] for e in engines if e in res]])
            f0 = fr(0)
            encode((fr(t) for t in range(len(sc.frames))), outd / f"{name}.mp4", 24.0, (f0.shape[1], f0.shape[0]), None, crf=20)
        json.dump(results, open(outd / "results.json", "w"), indent=1)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    results["_meta"] = {"engines": engines, "peak_rss_mb": round(peak, 1), "T": T0, "size": [W0, H0],
                        "columns_in_strips": ["input", "ground truth"] + engines}
    json.dump(results, open(outd / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
