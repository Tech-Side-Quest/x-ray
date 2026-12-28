"""DAVIS-composite benchmark: real camera motion, exact ground truth.

Real DAVIS 2017 background clips (pans, handheld follows, parallax) get real DAVIS people pasted in, using the
dataset's pixel-accurate annotations as alpha. The background under a pasted person is the untouched DAVIS frame, so
the clean answer is known exactly. Each pasted person has a role:
  remove  -> must disappear;  protect -> must stay pixel-identical;  other -> unselected passer-by that stays.
The clip's own annotated object (a car, a rider...) is a real dynamic object that also stays.

Several mask conditions separate the failure sources:
  gt      remove = exact pasted alpha (dilated 2 px); exclude = every dynamic thing, exact (oracle segmentation)
  sel     remove as gt; exclude = only removed + protected people (no knowledge of other dynamic objects)
Nothing here is redistributed: frames are composited in memory from the local DAVIS copy (CC BY 4.0 sequences,
CC BY-NC 4.0 release; see MODEL_LICENSES.md).
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config as C

DAVIS = Path(os.environ.get("XRAY_DAVIS", C.ROOT / "data" / "datasets" / "DAVIS"))


def davis_available() -> bool:
    """True when a local DAVIS 2017 copy (JPEGImages + Annotations, 480p) is present. Never downloaded automatically."""
    return (DAVIS / "JPEGImages" / "480p").is_dir() and (DAVIS / "Annotations" / "480p").is_dir()


@dataclass
class Person:
    seq: str
    oid: int
    role: str                   # remove | protect | other
    x0: float                   # screen-space path of the bbox centre, as fractions of the frame width
    x1: float
    height: float               # bbox height as a fraction of the frame height
    foot: float                 # foot line as a fraction of the frame height
    start: int = 0              # first frame used from the cutout sequence
    flip: bool = False


@dataclass
class Spec:
    bg: str
    people: list
    start: int = 0
    note: str = ""


# backgrounds chosen for their camera motion; people chosen as walking/running full bodies
SCENES = {
    "d01_pan_roundabout": Spec("car-roundabout", [Person("lucia", 1, "remove", 0.15, 0.75, 0.62, 0.95),
                                                  Person("stroller", 1, "other", 0.9, 0.55, 0.5, 0.88)], note="pan, one removed walker, one passer-by"),
    "d02_fastpan_drift": Spec("drift-straight", [Person("hike", 1, "remove", 0.8, 0.3, 0.55, 0.96)], note="fast pan"),
    "d03_handheld_parkour": Spec("parkour", [Person("lady-running", 1, "remove", 0.1, 0.8, 0.5, 0.95),
                                             Person("lucia", 1, "protect", 0.6, 0.45, 0.7, 0.98, start=20)], note="handheld follow, protected subject"),
    "d04_parallax_bmx": Spec("bmx-trees", [Person("stroller", 1, "remove", 0.85, 0.2, 0.6, 0.97)], note="strong parallax (trees in front)"),
    "d05_street_bus": Spec("bus", [Person("lucia", 1, "remove", 0.2, 0.7, 0.6, 0.97, flip=True),
                                   Person("hike", 1, "remove", 0.95, 0.5, 0.48, 0.9),
                                   Person("schoolgirls", 1, "other", 0.05, 0.35, 0.42, 0.85)], note="street, two removed, one passer-by"),
    "d06_follow_carshadow": Spec("car-shadow", [Person("lady-running", 1, "remove", 0.85, 0.25, 0.55, 0.97, flip=True),
                                                Person("crossing", 1, "other", 0.1, 0.3, 0.35, 0.8)], note="camera follows a car, buildings"),
    "d07_pan_rallye": Spec("rallye", [Person("stroller", 1, "remove", 0.2, 0.65, 0.55, 0.95)], note="pan with road"),
    "d08_pan_horsejump": Spec("horsejump-high", [Person("lucia", 1, "remove", 0.75, 0.25, 0.55, 0.96, start=10),
                                                 Person("hike", 1, "protect", 0.3, 0.45, 0.62, 0.98, start=30)], note="pan, protected subject overlapping path"),
    "d09_edge_left_roundabout": Spec("car-roundabout", [Person("lady-running", 1, "remove", 0.25, -0.25, 0.6, 0.96)], start=20, note="leaves through the left edge"),
    "d10_edge_right_bus": Spec("bus", [Person("lucia", 1, "remove", 1.25, 0.6, 0.62, 0.97)], start=10, note="enters through the right edge"),
    "d11_street_scooter": Spec("scooter-gray", [Person("crossing", 1, "remove", 0.3, 0.7, 0.5, 0.92),
                                                Person("crossing", 2, "remove", 0.75, 0.4, 0.48, 0.9, start=5),
                                                Person("schoolgirls", 1, "protect", 0.55, 0.6, 0.6, 0.97)], note="street pan, two removed crossing, protected subject"),
    "d12_pan_carturn": Spec("car-turn", [Person("schoolgirls", 1, "remove", 0.1, 0.6, 0.55, 0.95),
                                         Person("stroller", 1, "remove", 0.9, 0.45, 0.6, 0.97, flip=True)], note="pan, two removed"),
}


def _frames(seq):
    return sorted(glob.glob(str(DAVIS / "JPEGImages" / "480p" / seq / "*.jpg")))


def _annos(seq):
    return sorted(glob.glob(str(DAVIS / "Annotations" / "480p" / seq / "*.png")))


def _read_anno(p):
    from PIL import Image                          # palette PNGs: object ids are palette indices
    return np.array(Image.open(p))


class _Cutouts:
    def __init__(self):
        self.cache = {}

    def get(self, seq, oid, i):
        fs, an = _frames(seq), _annos(seq)
        if not fs or not an:
            raise FileNotFoundError(f"DAVIS sequence '{seq}' not found; set XRAY_DAVIS or see docs/BENCHMARKS.md")
        n = len(fs)
        k = i % (2 * n - 2) if n > 1 else 0         # ping-pong through the sequence
        k = k if k < n else 2 * n - 2 - k
        key = (seq, oid, k)
        if key not in self.cache:
            img = cv2.imread(fs[k])
            m = _read_anno(an[k]) == oid
            if not m.any():
                self.cache[key] = None
            else:
                ys, xs = np.nonzero(m)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                self.cache[key] = (img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1].copy())
        return self.cache[key]


class ProceduralCutouts:
    """Drop-in replacement for _Cutouts without DAVIS: a procedurally drawn, striped walking figure.

    Same interface: get(seq, oid, i) -> (BGR crop, bool mask). Colour and stripes depend on `seq`, the legs swing with
    `i`. Original procedural graphics (no dataset, no real person), so scenes built with it can be redistributed."""

    def __init__(self, h=240, w=110):
        self.h, self.w, self.cache = h, w, {}

    def get(self, seq, oid, i):
        k = i % 16
        key = (seq, k)
        if key not in self.cache:
            h, w = self.h, self.w
            r = np.random.default_rng(sum(map(ord, seq)) * 31 + oid)
            a, b = r.integers(40, 220, 3), r.integers(40, 220, 3)
            m = np.zeros((h, w), np.uint8)
            cx = w // 2
            cv2.circle(m, (cx, int(0.09 * h)), int(0.075 * h), 1, -1)                              # head
            cv2.ellipse(m, (cx, int(0.36 * h)), (int(0.2 * w * 1.6), int(0.2 * h)), 0, 0, 360, 1, -1)  # torso
            sw = np.sin(2 * np.pi * k / 16) * 0.18 * w                                               # gait
            for sgn in (-1, 1):
                hip, foot = (cx + sgn * int(0.12 * w), int(0.55 * h)), (int(cx + sgn * sw), h - 4)
                cv2.line(m, hip, foot, 1, max(3, int(0.13 * w)))
            img = np.empty((h, w, 3), np.uint8)
            stripe = (np.arange(h) // max(3, h // 18)) % 2 == 0
            img[stripe], img[~stripe] = a, b
            self.cache[key] = (img, m.astype(bool))
        return self.cache[key]


def default_cutouts():
    """DAVIS people when a local copy exists (and XRAY_CUTOUTS != procedural), otherwise the procedural figure."""
    if os.environ.get("XRAY_CUTOUTS", "").lower() != "procedural" and davis_available():
        return _Cutouts()
    return ProceduralCutouts()


@dataclass
class Scene:
    name: str
    frames: list
    gt: list                       # clean answer: background + people that stay
    remove: list                   # exact (alpha > 0) masks of people to remove, minus what a protected person covers
    protect: list
    others: list                   # unselected pasted people
    native: list                   # the clip's own annotated dynamic objects
    person_rgb: list               # colour of the removed people where they were pasted (for leakage)
    meta: dict = field(default_factory=dict)


def build(name, T=48, cut=None) -> Scene:
    sp = SCENES[name]
    cut = cut or _Cutouts()
    fs, an = _frames(sp.bg), _annos(sp.bg)
    T = min(T, len(fs) - sp.start)
    frames, gts, rems, pros, oths, nats, prgb = [], [], [], [], [], [], []
    for t in range(T):
        bg = cv2.imread(fs[sp.start + t])
        H, W = bg.shape[:2]
        nat = _read_anno(an[sp.start + t]) > 0 if sp.start + t < len(an) else np.zeros((H, W), bool)
        comp = bg.astype(np.float32)
        gt = bg.astype(np.float32)
        rem = np.zeros((H, W), bool)
        pro = np.zeros((H, W), bool)
        oth = np.zeros((H, W), bool)
        rgb = np.zeros((H, W, 3), np.float32)
        u = t / max(1, T - 1)
        for p in sorted(sp.people, key=lambda q: q.height):          # taller = nearer = drawn later
            c = cut.get(p.seq, p.oid, p.start + t)
            if c is None:
                continue
            img, m = c
            s = p.height * H / img.shape[0]
            nw, nh = max(2, int(round(img.shape[1] * s))), max(2, int(round(img.shape[0] * s)))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            a = cv2.resize(m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
            a = cv2.GaussianBlur(a, (3, 3), 0.7)                     # a soft edge like a real (slightly blurred) silhouette
            if p.flip:
                img, a = img[:, ::-1], a[:, ::-1]
            cx = (p.x0 + (p.x1 - p.x0) * u) * W
            X0, Y0 = int(round(cx - nw / 2)), int(round(p.foot * H - nh))
            xa, ya, xb, yb = max(0, X0), max(0, Y0), min(W, X0 + nw), min(H, Y0 + nh)
            if xa >= xb or ya >= yb:
                continue
            ai = a[ya - Y0:yb - Y0, xa - X0:xb - X0, None]
            ii = img[ya - Y0:yb - Y0, xa - X0:xb - X0].astype(np.float32)
            comp[ya:yb, xa:xb] = comp[ya:yb, xa:xb] * (1 - ai) + ii * ai
            on = np.zeros((H, W), bool)
            on[ya:yb, xa:xb] = ai[..., 0] > 0.02
            if p.role == "remove":
                rem |= on
                rgb[ya:yb, xa:xb] = np.where(ai > 0.02, ii, rgb[ya:yb, xa:xb])
            else:
                gt[ya:yb, xa:xb] = gt[ya:yb, xa:xb] * (1 - ai) + ii * ai
                (pro if p.role == "protect" else oth)[...] |= on
                rem &= ~on                                            # a nearer kept person covers the removed one
        frames.append(np.clip(np.rint(comp), 0, 255).astype(np.uint8))
        gts.append(np.clip(np.rint(gt), 0, 255).astype(np.uint8))
        rems.append(rem), pros.append(pro), oths.append(oth), nats.append(nat), prgb.append(rgb)
    return Scene(name, frames, gts, rems, pros, oths, nats, prgb, {"bg": sp.bg, "note": sp.note, "T": T})


def masks(scene: Scene, cond="gt", dil_remove=2, dil_excl=4):
    k1 = np.ones((2 * dil_remove + 1,) * 2, np.uint8)
    k2 = np.ones((2 * dil_excl + 1,) * 2, np.uint8)
    kp = np.ones((3, 3), np.uint8)
    remove, exclude = [], []
    for r, p, o, n in zip(scene.remove, scene.protect, scene.others, scene.native):
        pt = cv2.dilate(p.astype(np.uint8), kp).astype(bool)
        remove.append(cv2.dilate(r.astype(np.uint8), k1).astype(bool) & ~pt)
        ex = (r | p | o | n) if cond == "gt" else (r | p)
        exclude.append(cv2.dilate(ex.astype(np.uint8), k2).astype(bool))
    return remove, exclude


def evaluate(scene: Scene, outs, cats, remove_used, bad_err=30.0, confs=None):
    """Metrics inside the true removal region R (exact pasted alpha, NOT the dilated working mask).

    Pixels where the clean answer is itself dynamic (a kept passer-by or the clip's own object) are excluded from
    accuracy: no static-background method can know them.
    """
    from . import config as C
    T = len(outs)
    acc_px = cov_px = rec_px = bad_px = leak_px = 0
    se = ae = 0.0
    se_all = 0.0
    fl, fl_n = 0.0, 0
    prot_bad = prot_px = 0
    out_mod = out_px = 0
    unres_px = gen_px = 0
    flr, flr_n = 0.0, 0
    lv = {"HIGH": [0, 0], "MEDIUM": [0, 0], "LOW": [0, 0]}          # [pixels, pixels with error > bad_err]
    kd = np.ones((31, 31), np.uint8)
    ko = np.ones((15, 15), np.uint8)
    dyn = [cv2.dilate(n.astype(np.uint8), kd).astype(bool) | cv2.dilate(o.astype(np.uint8), ko).astype(bool)
           for n, o in zip(scene.native, scene.others)]
    dyn_px = 0
    for t in range(T):
        # the clean answer is itself dynamic near the clip's own object (incl. its shadow / blur) and kept people
        R = scene.remove[t] & ~dyn[t]
        dyn_px += int((scene.remove[t] & dyn[t]).sum())
        o = outs[t].astype(np.float32)
        g = scene.gt[t].astype(np.float32)
        err = np.abs(o - g).max(-1)
        cat = cats[t]
        recd = R & np.isin(cat, C.OBSERVED)
        acc_px += int(R.sum())
        cov_px += int(recd.sum())
        rec_px += int(recd.sum())
        unres_px += int((R & np.isin(cat, C.UNRESOLVED)).sum())
        gen_px += int((R & np.isin(cat, C.FALLBACK)).sum())
        conf = R & np.isin(cat, (C.DIRECT, C.WARPED, C.FUSED))
        bad_px += int((conf & (err > bad_err)).sum())
        if confs is not None and recd.any():
            cf = np.nan_to_num(confs[t], nan=-1)
            for name, lo, hi in (("HIGH", 0.6, 9), ("MEDIUM", 0.4, 0.6), ("LOW", -0.5, 0.4)):
                sel = recd & (cf >= lo) & (cf < hi)
                lv[name][0] += int(sel.sum())
                lv[name][1] += int((sel & (err > bad_err)).sum())
        if recd.any():
            d = (o - g)[recd]
            se += float((d ** 2).sum()) / 3
            ae += float(np.abs(d).sum()) / 3
        if R.any():
            se_all += float(((o - g)[R] ** 2).sum()) / 3
            # leakage: output still shows the removed person (closer to the person than to the background)
            pr = scene.person_rgb[t]
            dist_p = np.abs(o - pr).max(-1)
            sep = np.abs(pr - g).max(-1) > bad_err
            leak_px += int((R & sep & (dist_p < err)).sum())
        if t + 1 < T:
            R2 = (R | scene.remove[t + 1]) & ~dyn[t] & ~dyn[t + 1]
            if R2.any():
                d1 = outs[t + 1].astype(np.float32) - o
                d0 = scene.gt[t + 1].astype(np.float32) - g
                fl += float(np.abs(d1 - d0)[R2].mean())
                fl_n += 1
                both = R2 & np.isin(cat, C.OBSERVED) & np.isin(cats[t + 1], C.OBSERVED)
                if both.sum() > 50:
                    flr += float(np.abs(d1 - d0)[both].mean())
                    flr_n += 1
        P = scene.protect[t]
        if P.any():
            prot_px += int(P.sum())
            prot_bad += int((np.abs(o - scene.frames[t].astype(np.float32)).max(-1)[P] > 2).sum())
        outside = ~remove_used[t]
        out_px += int(outside.sum())
        out_mod += int((np.abs(o - scene.frames[t].astype(np.float32)).max(-1)[outside] > 0).sum())
    psnr = lambda s, n: float(10 * np.log10(255 ** 2 / max(s / max(n, 1), 1e-10))) if n else None
    return {
        "removal_px": acc_px,
        "excluded_dynamic_px": dyn_px,
        "coverage": round(cov_px / max(acc_px, 1), 4),
        "unresolved": round(unres_px / max(acc_px, 1), 4),
        "generated": round(gen_px / max(acc_px, 1), 4),
        "psnr_recovered": None if not rec_px else round(psnr(se, rec_px), 2),
        "mae_recovered": None if not rec_px else round(ae / rec_px, 2),
        "psnr_visible": round(psnr(se_all, acc_px), 2) if acc_px else None,   # what the viewer sees in R, all pixels
        "bad_confident": round(bad_px / max(rec_px, 1), 4),
        "leakage": round(leak_px / max(acc_px, 1), 4),
        "flicker": round(fl / max(fl_n, 1), 3),
        "flicker_recovered": round(flr / max(flr_n, 1), 3),
        **({f"err_rate_{k.lower()}": (round(v[1] / v[0], 4) if v[0] else None) for k, v in lv.items()} if confs is not None else {}),
        **({f"share_{k.lower()}": round(v[0] / max(acc_px, 1), 4) for k, v in lv.items()} if confs is not None else {}),
        "protect_changed": round(prot_bad / max(prot_px, 1), 5) if prot_px else None,
        "outside_modified": round(out_mod / max(out_px, 1), 6),
    }


def preview(name, path, T=48):
    sc = build(name, T)
    ts = [0, T // 3, 2 * T // 3, T - 1]
    rows = []
    for t in ts:
        a = sc.frames[t].copy()
        for m, c in ((sc.remove[t], (0, 0, 255)), (sc.protect[t], (0, 255, 0)), (sc.others[t], (255, 200, 0)), (sc.native[t], (255, 0, 255))):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(a, cs, -1, c, 2)
        rows.append(np.hstack([a, sc.gt[t]]))
    cv2.imwrite(str(path), cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
