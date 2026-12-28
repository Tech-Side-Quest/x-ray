"""Per-shot background plate: the persistent, frame-independent memory of what the background looks like.

Used for (a) X-RAY HYBRID completion and (b) the Time Machine "frozen background plate".

The plate lives in the shot's reference coordinates (the chain homographies map every frame there; identity for a
static camera), on a canvas large enough for the whole camera path. Each sampled frame is warped onto the canvas;
only valid observations count (inside the frame, outside exclusion and motion masks, away from their edges). The
plate is the per-pixel median of the valid observations, with an observation count per pixel.

HYBRID completion of the pixels the memory engine left unresolved in frame t:
  * if the plate saw that background point at some time: the plate value, labelled PLATE (an observation that the
    per-frame checks could not verify; never counted as recovered);
  * if no frame ever saw it: generated ONCE on the plate (LaMa, labelled GENERATED) and reprojected into every
    frame, so the invented content stays attached to the same surface instead of being re-invented per frame.
A boundary offset is diffused into each filled region so it matches the frame's local exposure.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .fill import push_pull
from .geometry import IDENTITY


class ShotPlate:
    def __init__(self, frames, exclude, geo, shot, dynamic=None, max_samples=48, max_canvas=2.2, erode=3):
        self.frames, self.exclude, self.geo, self.shot, self.dynamic = frames, exclude, geo, shot, dynamic
        a, b = shot
        h, w = frames[0].shape[:2]
        self.h, self.w = h, w
        static = geo is None or geo.shot_of(a) in geo.static_shots
        self.static = static
        ok = [s for s in range(a, b) if static or geo.chain_ok[s]]
        self.frames_ok = set(ok)
        if static:
            self.Tc = IDENTITY.copy()
            self.cw, self.ch = w, h
        else:
            cs = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
            pts = np.concatenate([cv2.perspectiveTransform(cs, geo.chain[s]).reshape(-1, 2) for s in ok])
            lo, hi = np.percentile(pts, 1, 0), np.percentile(pts, 99, 0)
            lo = np.maximum(lo, [-(max_canvas - 1) / 2 * w, -(max_canvas - 1) / 2 * h])
            hi = np.minimum(hi, [w + (max_canvas - 1) / 2 * w, h + (max_canvas - 1) / 2 * h])
            self.Tc = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], np.float64)
            self.cw, self.ch = int(np.ceil(hi[0] - lo[0])), int(np.ceil(hi[1] - lo[1]))
        self.samples = ok if len(ok) <= max_samples else [ok[int(round(i))] for i in np.linspace(0, len(ok) - 1, max_samples)]
        self.erode = erode
        self.plate = None
        self.count = None
        self.first_seen = None
        self.filled = None
        self.kind = None                 # per canvas pixel: 0 observed, 1 generated, 255 none

    def to_canvas(self, s):
        return self.Tc @ (IDENTITY if self.static else self.geo.chain[s])

    def build(self):
        K = len(self.samples)
        stack = np.zeros((K, self.ch, self.cw, 3), np.uint8)
        valid = np.zeros((K, self.ch, self.cw), bool)
        ke = np.ones((2 * self.erode + 1,) * 2, np.uint8)
        for i, s in enumerate(self.samples):
            M = self.to_canvas(s)
            bad = self.exclude[s] | (self.dynamic[s] if self.dynamic is not None else False)
            good = cv2.erode((~bad).astype(np.uint8) * 255, ke)
            good[:2], good[-2:], good[:, :2], good[:, -2:] = 0, 0, 0, 0
            stack[i] = cv2.warpPerspective(self.frames[s], M, (self.cw, self.ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            valid[i] = cv2.warpPerspective(good, M, (self.cw, self.ch), flags=cv2.INTER_NEAREST, borderValue=0) > 127
        self.count = valid.sum(0).astype(np.int32)
        plate = np.zeros((self.ch, self.cw, 3), np.uint8)
        rows = max(1, int(2e7 // max(1, K * self.cw * 3)))
        for y in range(0, self.ch, rows):
            st = stack[:, y:y + rows].astype(np.float32)
            v = valid[:, y:y + rows]
            st[~v] = np.nan
            with np.errstate(all="ignore"):
                med = np.nanmedian(st, axis=0)
            plate[y:y + rows] = np.clip(np.nan_to_num(med), 0, 255).astype(np.uint8)
        fs = np.where(valid.any(0), np.argmax(valid, 0), -1)
        self.first_seen = np.where(fs >= 0, np.array(self.samples)[np.maximum(fs, 0)], -1).astype(np.int32)
        self.plate = plate
        self.kind = np.where(self.count > 0, 0, 255).astype(np.uint8)
        del stack, valid
        return self

    def complete(self, need_canvas, method="lama"):
        """Fill canvas pixels in `need_canvas` that were never observed. Generated once, reused by every frame."""
        hole = need_canvas & (self.count == 0)
        filled = self.plate.copy()
        if hole.any():
            if method == "lama":
                from .fallback import lama_fill
                filled = lama_fill(filled, hole)
            else:
                filled = np.clip(push_pull(filled.astype(np.float32), self.count > 0), 0, 255).astype(np.uint8)
            self.kind[hole] = 1
        self.filled = filled
        return int(hole.sum())

    def reproject(self, t, img=None):
        """Plate (filled if available) and its kind map warped into frame t."""
        Minv = np.linalg.inv(self.to_canvas(t))
        src = self.filled if self.filled is not None else self.plate
        col = cv2.warpPerspective(src, Minv, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        kind = cv2.warpPerspective(self.kind, Minv, (self.w, self.h), flags=cv2.INTER_NEAREST, borderValue=255)
        return col, kind

    def unresolved_to_canvas(self, t, mask):
        return cv2.warpPerspective(mask.astype(np.uint8) * 255, self.to_canvas(t), (self.cw, self.ch), flags=cv2.INTER_NEAREST, borderValue=0) > 127


def hybrid_fill(frames, remove, exclude, geo, shots, get, put, dynamic=None, method="lama", say=lambda **k: None, cancel=lambda: False):
    """X-RAY HYBRID second pass. get(t) -> (out, cat, conf); put(t, out, cat, conf) stores the completed frame.
    Only pixels the evidence pass left UNRESOLVED inside the removal mask are touched."""
    stats = []
    T = len(frames)
    for a, b in shots:
        need = {}
        for t in range(a, b):
            if remove[t].any():
                _, cat, _ = get(t)
                n = np.isin(cat, C.UNRESOLVED) & remove[t]
                if n.any():
                    need[t] = n
        if not need:
            continue
        say(stage="hybrid: building background plate", done=a, total=T)
        P = ShotPlate(frames, exclude, geo, (a, b), dynamic).build()
        acc = np.zeros((P.ch, P.cw), bool)
        for t, n in need.items():
            if t in P.frames_ok:
                acc |= P.unresolved_to_canvas(t, n)
        acc = cv2.dilate(acc.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        say(stage="hybrid: completing the plate once", done=a, total=T)
        gen_px = P.complete(acc, method)
        n_plate = n_gen = 0
        for t, un in need.items():
            if cancel():
                raise InterruptedError("cancelled")
            if t not in P.frames_ok:
                continue
            out, cat, conf = get(t)
            col, kind = P.reproject(t)
            # exposure match: diffuse (frame - plate) offsets from the region's surroundings into it
            ring = cv2.dilate(un.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~un & ~exclude[t]
            colf = col.astype(np.float32)
            if ring.sum() > 30:
                off = np.zeros_like(colf)
                off[ring] = out[ring].astype(np.float32) - colf[ring]
                off = np.clip(push_pull(off, ring), -30, 30)
                colf = colf + off
            out = out.copy()
            cat = cat.copy()
            out[un] = np.clip(np.rint(colf[un]), 0, 255).astype(np.uint8)
            # kind: 0 observed on the plate, 1 completed on the plate, 255 outside the plate canvas (border replication)
            gen_cat = C.GENERATED if method == "lama" else C.INTERPOLATED
            cat[un & (kind == 0)] = C.PLATE
            cat[un & (kind == 1)] = gen_cat
            cat[un & (kind == 255)] = C.INTERPOLATED
            n_plate += int((un & (kind == 0)).sum())
            n_gen += int((un & (kind != 0)).sum())
            if conf is not None:
                conf = conf.copy()
                conf[un] = 0.0
            put(t, out, cat, conf)
            if t % 10 == 0:
                say(stage="hybrid: reprojecting", done=t, total=T)
        stats.append({"shot": [a, b], "canvas": [P.cw, P.ch], "samples": len(P.samples), "generated_canvas_px": gen_px,
                      "plate_px": n_plate, "generated_px": n_gen})
        del P
    return stats


def hybrid_complete(results, frames, remove, exclude, geo, shots, dynamic=None, method="lama", say=lambda **k: None):
    """In-memory variant for benchmarks: fills FrameResult objects in place."""
    def get(t):
        r = results[t]
        return r.out, r.cat, r.conf

    def put(t, out, cat, conf):
        results[t].out, results[t].cat = out, cat
        if conf is not None:
            results[t].conf = conf
    return hybrid_fill(frames, remove, exclude, geo, shots, get, put, dynamic=dynamic, method=method, say=say)
