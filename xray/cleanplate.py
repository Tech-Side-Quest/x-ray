"""CLEAN PLATE engine and Environmental Impact Restoration (Phase III).

PURE and HYBRID solve the removal region pixel by pixel: every hole pixel searches for frames in which the background at
that point was visible and fuses what it finds. CLEAN PLATE asks a different question, suited to a stationary or slightly
shaking camera: at which moments was the WHOLE affected region visible, undisturbed and settled, and in the same scene
state as the target frame? It then copies one coherent patch from one such moment (several moments only when no single
one covers the region), registered by the shot's homography chain and colour-matched on a ring around the region.

Discovery (PlateAnalysis): every frame is registered onto a shot canvas at 1/q resolution and cut into cells. A cell is
a clean candidate at moment s when
  - no foreground of any kind (removed, protected, detected person, motion-foreground) or its influence zone
    (dilated by `influence` x the removed people's height: shadows, contact deformation) touches it,
  - it is settled: its appearance changes by less than `stable_tau` over +-`stable_k` valid frames,
  - at least `settle_frames` have passed since a removed person's influence zone last touched it.
Selection (per target frame, per connected affected region, bidirectional over the whole shot): candidates are
ranked by STATE agreement, the colour difference on a ring of undisturbed cells around the region between the target
and the candidate (after a per-channel gain), plus coverage and a small time-distance term. Hysteresis keeps the
same source while it stays acceptable, so a stationary shot gets a fill that does not flicker.

Environmental restoration (env=True): the plate is assembled over the removed people's influence zone too. Pixels
there that differ from the plate (colour, after gain) are disturbance; a disturbance component is attributed to a
removed person only when it touches them, or continues a component that did (lingering disturbance, tracked until it
settles back to the plate). Components touching a protected subject or another moving object are never attributed.
Each restored pixel records its layer (person, shadow, surface, lingering, manual) in prov["env"].

Honesty: a clean plate is a genuine observation of the background, but of a different moment. It shows what the region
looked like then, verified against the target's surroundings; it does not prove that the region would have looked
exactly like that at the target time. Pixels with no verified plate come from the temporal engine (a PURE/HYBRID run
of the same masks, labelled with its own categories) or stay UNRESOLVED; nothing is generated in this module.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import asdict, dataclass, field

import cv2

import numpy as np

from . import config as C
from .fill import push_pull
from .geometry import corner_disp


@dataclass
class PlateConfig:
    q: int = 4                      # analysis downscale
    cell: int = 2                   # analysis cell, in 1/q px (8 processing px at q=4)
    stable_k: int = 3               # settled = stable over +-k frames
    stable_tau: float = 5.0         # max mean abs change (levels, 1/q res) of a settled cell
    settle_frames: int = 4          # frames after the last contact with a removed person's zone before a cell counts
    influence: float = 0.22         # influence zone radius, fraction of the removed people's median height
    influence_min: int = 10
    influence_max: int = 40
    ring_cells: int = 2             # state ring width around a region (cells)
    state_tau: float = 7.0          # max ring error (levels) for an acceptable plate
    coverage_w: float = 2.0         # score weight of uncovered cells (x state_tau)
    time_w: float = 1.0             # score weight of the time distance (levels per whole shot)
    post_contact_w: float = 1.0     # small preference for observations made before any contact (levels)
    switch: float = 12.0            # cost of changing the plate moment between consecutive frames (levels)
    max_sources: int = 3            # plate levels per frame (region-specific multi-moment plates)
    feather: float = 16.0           # px over which a later-level moment fades into an earlier one
    min_cover: float = 0.08         # a further moment must cover at least this share of the remaining cells
    direct_px: float = 0.25         # |H_s->t - I| corner displacement below which the patch is copied, not resampled
    env: bool = False               # environmental restoration
    impact_tau: float = 16.0        # disturbance seed threshold (levels, blurred max-channel difference)
    impact_grow: float = 0.55       # grow seeds down to this fraction of impact_tau
    impact_area: float = 2.5        # a disturbance component may be at most this x the removed area of the frame
    impact_min_px: int = 30
    transient_tau: float = 6.0      # env: a candidate whose cell later changes by more than this (levels, exposure-
                                    # corrected) with nobody touching it in between was still settling (a relaxing dent)
    impact_reach: float = 0.8       # env: x person height around the CURRENT person searched for their impact (cast
                                    # shadows reach well past the influence zone); earlier positions use the zone only
    linger_frames: int = 45         # env: the region a removed person covered in the last N frames is checked too
    shadow_ratio: float = 0.92      # luminance ratio below which a disturbance with unchanged hue is a shadow
    shadow_reach: float = 1.5       # x person height: a cell this close to any person that is darker than its usual
                                    # state with unchanged hue is a cast shadow, never a clean-plate candidate (0 = off)
    manual_sources: list = field(default_factory=list)   # user-approved source frames: if set, only these are used
    max_canvas: float = 4.0         # shots whose canvas exceeds this x the frame area get no clean plate (strong motion)

    def dict(self):
        return asdict(self)


def _disk(r):
    r = int(max(1, r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _grow(m, r):
    """Binary dilation by radius r (distance transform: fast for large r)."""
    if r <= 0 or not m.any():
        return m.copy()
    return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) <= r


def influence_radius(remove, cfg: PlateConfig):
    hs = []
    for t in range(0, len(remove), max(1, len(remove) // 60)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(remove[t].astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if st[i, 4] > 200:
                hs.append(st[i, 3])
    h = float(np.median(hs)) if hs else 100.0
    return int(np.clip(cfg.influence * h, cfg.influence_min, cfg.influence_max)), h


class PlateAnalysis:
    """Clean-plate discovery for every shot of a clip (registered 1/q canvas, cell candidates, settledness)."""

    def __init__(self, frames, remove, exclude, protect, dynamic, geo, cfg: PlateConfig, say=lambda **k: None):
        self.frames, self.remove, self.exclude, self.protect = frames, remove, exclude, protect
        self.dynamic = dynamic if dynamic is not None else [np.zeros_like(r) for r in remove]
        self.geo, self.cfg = geo, cfg
        self.T = len(frames)
        self.H, self.W = frames[0].shape[:2]
        self.r_inf, self.person_h = influence_radius(remove, cfg)
        self.cand_key = "cand"                     # which candidate set plan() uses ("cand_all": incl. still settling)
        self.shots = {}
        self.shot_idx = np.full(self.T, -1, int)
        t0 = time.perf_counter()
        for si, (a, b) in enumerate(geo.shots):
            self.shot_idx[a:b] = si
            self.shots[si] = self._shot(si, a, b, say)
        self.seconds = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------------------------------------ discovery
    def _shot(self, si, a, b, say):
        cfg, q, cs = self.cfg, self.cfg.q, self.cfg.cell
        W, H = self.W, self.H
        ok = [t for t in range(a, b) if self.geo.chain_ok[t]]
        info = {"a": a, "b": b, "ok": False, "frames": ok}
        if len(ok) < 2:
            info["reason"] = "no registered frames"
            return info
        c = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32).reshape(-1, 1, 2)
        pts = np.concatenate([cv2.perspectiveTransform(c, self.geo.chain[t]).reshape(-1, 2) for t in ok])
        x0, y0 = np.floor(pts.min(0)) - 2
        x1, y1 = np.ceil(pts.max(0)) + 2
        if (x1 - x0) * (y1 - y0) > cfg.max_canvas * W * H:
            info["reason"] = "camera moves too much for a clean plate (canvas %.1fx the frame)" % ((x1 - x0) * (y1 - y0) / (W * H))
            return info
        O = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        S = np.diag([1.0 / q, 1.0 / q, 1.0])
        cw = int(math.ceil((x1 - x0) / q / cs) * cs)
        ch = int(math.ceil((y1 - y0) / q / cs) * cs)
        ny, nx = ch // cs, cw // cs
        n = b - a
        reg = np.zeros((n, ch, cw, 3), np.float32)
        val = np.zeros((n, ny, nx), bool)          # cell fully valid (in frame, no foreground or influence zone)
        rzone = np.zeros((n, ny, nx), bool)        # cell touched by a REMOVED person's influence zone
        near = np.zeros((n, ny, nx), bool)         # cell within cast-shadow reach of any person
        reach = int(np.clip(cfg.shadow_reach * self.person_h, 0, 0.6 * max(H, W)))
        ones = np.ones((H, W), np.uint8)
        for t in range(a, b):
            i = t - a
            if not self.geo.chain_ok[t]:
                continue
            M = S @ O @ self.geo.chain[t]                                   # processing px of frame t -> canvas (1/q)
            small_M = M @ np.diag([q, q, 1.0])                              # 1/q px of frame t -> canvas
            sm = cv2.resize(self.frames[t], (W // q, H // q), interpolation=cv2.INTER_AREA)
            reg[i] = cv2.warpPerspective(sm.astype(np.float32), small_M, (cw, ch), flags=cv2.INTER_LINEAR)
            fg = self.exclude[t] | self.dynamic[t]
            bad = _grow(fg, self.r_inf)
            inb = cv2.warpPerspective(ones, M, (cw, ch), flags=cv2.INTER_NEAREST) > 0
            badq = cv2.warpPerspective(bad.astype(np.uint8), M, (cw, ch), flags=cv2.INTER_LINEAR) > 0
            good = inb & ~badq
            val[i] = good.reshape(ny, cs, nx, cs).all(axis=(1, 3))
            rz = _grow(self.remove[t], self.r_inf)
            rzq = cv2.warpPerspective(rz.astype(np.uint8), M, (cw, ch), flags=cv2.INTER_LINEAR) > 0
            rzone[i] = rzq.reshape(ny, cs, nx, cs).any(axis=(1, 3))
            if reach > self.r_inf:
                nr = cv2.warpPerspective(_grow(fg, reach).astype(np.uint8), M, (cw, ch), flags=cv2.INTER_LINEAR) > 0
                near[i] = nr.reshape(ny, cs, nx, cs).any(axis=(1, 3))
            if t % 40 == 0:
                say(stage="clean plate discovery", done=t + 1, total=self.T)
        # per-frame exposure (auto-exposure / gain drift is global in a near-static shot): each frame's per-channel
        # median ratio to the per-pixel temporal median, on background cells that are valid in most frames
        freq = val.mean(0)
        bgc = freq >= 0.9
        if bgc.sum() < 50:
            bgc = freq >= 0.6
        expo = np.ones((n, 3), np.float32)
        if bgc.sum() >= 20:
            cy, cx = np.nonzero(bgc)
            rng = np.random.default_rng(0)
            pick = rng.choice(len(cy), min(len(cy), 1500), replace=False)
            py = cy[pick] * cs + rng.integers(0, cs, len(pick))
            px = cx[pick] * cs + rng.integers(0, cs, len(pick))
            X = reg[:, py, px]                                                   # n, m, 3
            V = val[:, cy[pick], cx[pick]]                                       # n, m
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                Xv = np.where(V[..., None], X, np.nan)
                ref = np.nanmedian(Xv, axis=0)                                   # m, 3
                e = np.nanmedian(Xv / np.maximum(ref[None], 1.0), axis=1)        # n, 3
            expo = np.where(np.isfinite(e), e, 1.0).astype(np.float32)
        info["expo"] = expo
        # settledness: cell mean abs change to the frames +-1..k away (both valid)
        k = cfg.stable_k
        cellmean = lambda img: img.reshape(ny, cs, nx, cs).mean(axis=(1, 3))
        worst = np.zeros((n, ny, nx), np.float32)
        cnt = np.zeros((n, ny, nx), np.int16)
        for d in range(1, k + 1):
            for i in range(n - d):
                both = val[i] & val[i + d]
                if not both.any():
                    continue
                dd = cellmean(np.abs(reg[i] - reg[i + d]).mean(-1))
                worst[i] = np.where(both, np.maximum(worst[i], dd), worst[i])
                worst[i + d] = np.where(both, np.maximum(worst[i + d], dd), worst[i + d])
                cnt[i] += both
                cnt[i + d] += both
        stable = (worst <= cfg.stable_tau) & (cnt >= min(k, max(1, n - 1)))
        # contact history with removed people's zones
        since = np.full((n, ny, nx), 10 ** 6, np.int32)
        contacted = np.zeros((n, ny, nx), bool)   # a removed person's zone has touched the cell at or before i
        last = np.full((ny, nx), -10 ** 6, np.int32)
        seen = np.zeros((ny, nx), bool)
        for i in range(n):
            last = np.where(rzone[i], i, last)
            seen |= rzone[i]
            since[i] = i - last
            contacted[i] = seen
        # cast shadows reach far beyond the influence zone and move slowly, so they can look clean and settled:
        # near a person, a cell darker than its usual (bright-side) state with unchanged chromaticity is rejected
        shadowed = np.zeros((n, ny, nx), bool)
        if reach > self.r_inf and near.any():
            cm = reg.reshape(n, ny, cs, nx, cs, 3).mean(axis=(2, 4))                       # n, ny, nx, 3
            L = cm.mean(-1) + 1.0
            Lv = np.where(val, L, np.nan)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # cells never valid: all-NaN slices
                ref = np.nanpercentile(Lv, 75, axis=0)                                     # usual lit state per cell
                chrom = cm / (cm.sum(-1, keepdims=True) + 3.0)
                cref = np.nanmedian(np.where(val[..., None], chrom, np.nan), axis=0)
                g = np.nanmedian(np.where(val & ~near, L / ref, np.nan).reshape(n, -1), axis=1)   # exposure drift
            g = np.where(np.isfinite(g), g, 1.0)
            ratio = L / (ref[None] * g[:, None, None])
            dch = np.abs(chrom - cref[None]).sum(-1)
            shadowed = near & val & np.isfinite(ratio) & (ratio < cfg.shadow_ratio) & (dch < 0.06)
        info["shadow_rejected"] = int(shadowed.sum())
        cand = val & stable & (since >= cfg.settle_frames) & ~shadowed
        if cfg.env:
            # still settling: within each contact-free interval of a cell, its LAST candidate is the settled state; an
            # earlier candidate that differs from it was a lingering disturbance (a dent relaxing, a fold sliding back)
            cmn = reg.reshape(n, ny, cs, nx, cs, 3).mean(axis=(2, 4)) / np.maximum(expo[:, None, None, :], 1e-3)
            last = np.full((ny, nx, 3), np.nan, np.float32)
            trans = np.zeros((n, ny, nx), bool)
            for i in range(n - 1, -1, -1):
                # any person near the cell (removed or protected) or the cell leaving the frame ends the interval:
                # only a change nobody caused counts as still settling
                last = np.where((rzone[i] | ~val[i])[..., None], np.nan, last)
                c = cand[i]
                d = np.abs(cmn[i] - last).mean(-1)
                trans[i] = c & np.isfinite(d) & (d > cfg.transient_tau)
                last = np.where((c & ~trans[i])[..., None] & np.isnan(last), cmn[i], last)
            info["transient_rejected"] = int(trans.sum())
            info["cand_all"] = cand.copy()             # for cells where only still-settling views exist (3rd pass)
            cand &= ~trans
        if cfg.manual_sources:
            keep = np.zeros(n, bool)
            for s in cfg.manual_sources:
                if a <= int(s) < b:
                    keep[int(s) - a] = True
            cand &= keep[:, None, None]
        # stable run length (frames of the same candidate run) for the Inspector
        run = np.zeros((n, ny, nx), np.int16)
        for i in range(n):
            run[i] = np.where(cand[i], (run[i - 1] + 1) if i else 1, 0)
        for i in range(n - 2, -1, -1):
            run[i] = np.where(cand[i] & cand[i + 1], np.maximum(run[i], run[i + 1]), run[i])
        info.update(ok=True, O=O, S=S, cw=cw, ch=ch, ny=ny, nx=nx, reg=reg, val=val, cand=cand, rzone=rzone,
                    contacted=contacted, run=run, n=n)
        return info

    # ------------------------------------------------------------------------------------------------ helpers
    def to_canvas(self, t):
        sh = self.shots[self.shot_idx[t]]
        return sh["S"] @ sh["O"] @ self.geo.chain[t]

    def cells_of(self, t, region):
        sh = self.shots[self.shot_idx[t]]
        cs = self.cfg.cell
        rq = cv2.warpPerspective(region.astype(np.uint8), self.to_canvas(t), (sh["cw"], sh["ch"]), flags=cv2.INTER_LINEAR) > 0
        return rq.reshape(sh["ny"], cs, sh["nx"], cs).any(axis=(1, 3))

    def cells_to_frame(self, t, cells):
        """Cell grid (canvas) -> bool mask in processing px of frame t."""
        sh = self.shots[self.shot_idx[t]]
        cs = self.cfg.cell
        up = np.kron(cells.astype(np.uint8), np.ones((cs, cs), np.uint8))
        return cv2.warpPerspective(up, np.linalg.inv(self.to_canvas(t)), (self.W, self.H), flags=cv2.INTER_NEAREST) > 0

    def H_st(self, s, t):
        return np.linalg.inv(self.geo.chain[t]) @ self.geo.chain[s]

    def expo_gain(self, s, t):
        """Per-channel exposure ratio frame s -> frame t (same shot)."""
        sh = self.shots[self.shot_idx[t]]
        e = sh["expo"]
        return np.clip(e[t - sh["a"]] / np.maximum(e[s - sh["a"]], 1e-3), 0.8, 1.25).astype(np.float32)

    def timeline(self, region_cells=None):
        """Per frame: share of the clip's affected cells that are clean, settled candidates (the plate timeline)."""
        out = []
        for si, sh in self.shots.items():
            if not sh.get("ok"):
                out += [None] * (sh["b"] - sh["a"])
                continue
            U = sh["rzone"].any(0) if region_cells is None else region_cells
            nU = max(1, int(U.sum()))
            out += [round(float((sh["cand"][i] & U).sum() / nU), 4) for i in range(sh["n"])]
        return out

    # ------------------------------------------------------------------------------------------------ selection
    def scores(self, t, K, rem=None):
        """Score every moment of t's shot as the plate for cells `rem` (default K) of target frame t.
        Returns dict(err, gain, cov, post, score) arrays over the shot's frames (inf score = not acceptable)."""
        cfg = self.cfg
        sh = self.shots[self.shot_idx[t]]
        a, n, cs = sh["a"], sh["n"], cfg.cell
        i = t - a
        reg, val, cand = sh["reg"], sh["val"], sh.get(self.cand_key, sh["cand"])
        rem = K if rem is None else rem
        ring = None
        for rc in (cfg.ring_cells, cfg.ring_cells + 1, cfg.ring_cells + 3):
            rg = cv2.dilate(rem.astype(np.uint8), np.ones((2 * rc + 1,) * 2, np.uint8)).astype(bool) & ~K & val[i]
            if rg.sum() >= 6:
                ring = rg
                break
        err = np.full(n, np.nan, np.float32)
        gains = np.clip(sh["expo"][i][None] / np.maximum(sh["expo"], 1e-3), 0.8, 1.25).astype(np.float32)
        if ring is not None:
            ry, rx = np.nonzero(ring)
            oy, ox = np.meshgrid(np.arange(cs), np.arange(cs), indexing="ij")
            py = (ry[:, None] * cs + oy.ravel()[None]).ravel()
            px = (rx[:, None] * cs + ox.ravel()[None]).ravel()
            Xt = reg[i, py, px]
            Xs = reg[:, py, px]
            Vs = np.repeat(val[:, ry, rx], cs * cs, axis=1)
            wsum = Vs.sum(1)
            good = wsum >= max(16, 0.3 * len(py))
            # exposure only (global per frame): a local gain would absorb state differences such as a shadow on the
            # ring, hiding them from the state error and later tinting the plate
            g = np.clip(sh["expo"][i][None] / np.maximum(sh["expo"], 1e-3), 0.8, 1.25)
            d = np.minimum(np.abs(Xt[None] - g[:, None] * Xs).mean(-1), 40.0)
            e = (d * Vs).sum(1) / np.maximum(wsum, 1)
            err = np.where(good, e, np.nan).astype(np.float32)
            gains = g.astype(np.float32)
        nrem = max(1, int(rem.sum()))
        cov = cand[:, rem].sum(1) / nrem
        post = sh["contacted"][:, rem].mean(1)
        ok = (cov > 0) & (cov >= min(cfg.min_cover, 1.0)) & ~np.isnan(err) & (err <= cfg.state_tau)
        ok[i] = False
        score = (np.nan_to_num(err, nan=99) + cfg.coverage_w * cfg.state_tau * (1 - cov)
                 + cfg.time_w * np.abs(np.arange(n) - i) / max(1, n) + cfg.post_contact_w * post)
        score = np.where(ok, score, np.inf).astype(np.float32)
        return {"err": err, "gain": gains, "cov": cov, "post": post, "score": score, "ring": int(0 if ring is None else ring.sum())}

    def plan(self, regions, say=lambda **k: None, cancel=lambda: False):
        """Temporally coherent plate plan for a whole clip. regions[t]: affected region of frame t (processing px).
        Level 1 picks one moment per frame for the whole region, by dynamic programming over each shot (Viterbi):
        cost = ring state error + coverage penalty + time distance, plus `switch` levels whenever the moment changes,
        so the fill stays the same moment while it remains acceptable. Levels 2..max_sources do the same for the
        cells the earlier levels could not cover. Returns per frame: (assign grid or None, [level infos], reason)."""
        cfg = self.cfg
        T = self.T
        plans = [None] * T
        Ks = [None] * T
        for t in range(T):
            sh = self.shots.get(self.shot_idx[t])
            if sh is None or not sh.get("ok") or not self.geo.chain_ok[t]:
                plans[t] = (None, [], (sh or {}).get("reason", "frame not registered"))
                continue
            if regions[t] is None or not regions[t].any():
                plans[t] = (np.full((sh["ny"], sh["nx"]), -1, np.int32), [], "nothing to restore")
                continue
            Ks[t] = self.cells_of(t, regions[t])
        assign = {t: np.full(Ks[t].shape, -1, np.int32) for t in range(T) if Ks[t] is not None}
        levels = {t: [] for t in assign}
        for lv in range(cfg.max_sources):
            for si, sh in self.shots.items():
                if not sh.get("ok"):
                    continue
                a, b, n = sh["a"], sh["b"], sh["n"]
                ts = [t for t in range(a, b) if t in assign]
                if not ts:
                    continue
                NONE = n                                       # extra state: no source at this level
                U = np.zeros((b - a, n + 1), np.float32)
                info = {}
                for t in ts:
                    if cancel():
                        raise InterruptedError("cancelled")
                    rem = Ks[t] & (assign[t] < 0)
                    if not rem.any():
                        U[t - a, :n] = 0.0                     # nothing left: any state is free (no switch pressure)
                        U[t - a, NONE] = 0.0
                        continue
                    sc = self.scores(t, Ks[t], rem)
                    info[t] = sc
                    U[t - a, :n] = sc["score"]
                    U[t - a, NONE] = cfg.coverage_w * cfg.state_tau + cfg.state_tau
                lam = cfg.switch
                D = np.zeros_like(U)
                back = np.zeros(U.shape, np.int32)
                D[0] = U[0]
                for k in range(1, b - a):
                    p = D[k - 1]
                    j = int(np.argmin(p))
                    stay = p
                    move = p[j] + lam
                    better = move < stay
                    D[k] = np.where(better, move, stay) + U[k]
                    back[k] = np.where(better, j, np.arange(n + 1))
                    D[k] = np.where(np.isfinite(D[k]), D[k], np.inf)
                path = np.zeros(b - a, np.int32)
                path[-1] = int(np.argmin(D[-1]))
                for k in range(b - a - 1, 0, -1):
                    path[k - 1] = back[k, path[k]]
                for t in ts:
                    j = int(path[t - a])
                    if t not in info or j == NONE or not np.isfinite(U[t - a, j]):
                        continue
                    sc = info[t]
                    rem = Ks[t] & (assign[t] < 0)
                    got = rem & sh.get(self.cand_key, sh["cand"])[j]
                    if not got.any():
                        continue
                    assign[t][got] = a + j
                    runs = sh["run"][j][got]
                    levels[t].append({"s": a + j, "level": lv + 1, "cells": int(got.sum()), "err": round(float(sc["err"][j]), 2),
                                      "gain": [round(float(v), 4) for v in sc["gain"][j]], "cover": round(float(sc["cov"][j]), 3),
                                      "post_contact": round(float(sc["post"][j]), 2),
                                      "stable_run": int(np.median(runs)) if runs.size else 0, "dt": a + j - t})
            say(stage="clean plate planning", done=lv + 1, total=cfg.max_sources)
        # residual pass: what is still uncovered is solved per connected region with its OWN state ring (a leftover on
        # a rigid wall must not be judged by the mat next to another leftover), preferring the previous frame's
        # moment for the same cells (hysteresis) so small leftovers do not flicker either
        prev = None
        for t in range(T):
            if t not in assign:
                prev = None
                continue
            sh = self.shots[self.shot_idx[t]]
            a = sh["a"]
            rem = Ks[t] & (assign[t] < 0)
            if rem.any():
                nl, lab = cv2.connectedComponents(rem.astype(np.uint8), connectivity=8)
                for k in range(1, nl):
                    comp = lab == k
                    sc = self.scores(t, Ks[t], comp)
                    if not np.isfinite(sc["score"]).any():
                        continue
                    j = int(np.argmin(sc["score"]))
                    if prev is not None and prev.shape == comp.shape:
                        pv = prev[comp]
                        pv = pv[pv >= 0]
                        if pv.size:
                            ps = int(np.bincount(pv).argmax()) - a
                            if 0 <= ps < sh["n"] and np.isfinite(sc["score"][ps]) and sc["score"][ps] <= sc["score"][j] + cfg.switch / 2:
                                j = ps
                    got = comp & sh.get(self.cand_key, sh["cand"])[j]
                    if not got.any():
                        continue
                    assign[t][got] = a + j
                    old = next((p for p in levels[t] if p["s"] == a + j), None)
                    if old is None:
                        runs = sh["run"][j][got]
                        levels[t].append({"s": a + j, "level": cfg.max_sources + 1, "cells": int(got.sum()),
                                          "err": round(float(sc["err"][j]), 2), "gain": [round(float(v), 4) for v in sc["gain"][j]],
                                          "cover": round(float(sc["cov"][j]), 3), "post_contact": round(float(sc["post"][j]), 2),
                                          "stable_run": int(np.median(runs)) if runs.size else 0, "dt": a + j - t, "residual": True})
                    else:
                        old["cells"] += int(got.sum())
            prev = assign[t]
        for t in assign:
            plans[t] = (assign[t], levels[t], None)
        return plans


# ---------------------------------------------------------------------------------------------------- compositing
def _ring_band(Q, valid, r0, r1):
    d = cv2.distanceTransform((~Q).astype(np.uint8), cv2.DIST_L2, 3)
    return (d > r0) & (d <= r1) & valid


def robust_gain(F, P, rg, hint, tol=24.0):
    """Per-channel gain P -> F on ring pixels rg, from pixels where the plate (with the selection-time gain `hint`)
    already agrees with the frame: a shadow, halo or other disturbance on the ring must not set the exposure."""
    Ff, Pf = F[rg].astype(np.float32), P[rg].astype(np.float32)
    h = np.asarray(hint if hint is not None else [1, 1, 1], np.float32)
    ok = np.abs(Ff - Pf * h).max(-1) < tol
    if ok.sum() < 40:
        return None
    return np.median(Ff[ok], 0) / np.maximum(np.median(Pf[ok], 0), 1.0)


def compose(F_t, layers, Q, valid_t, cfg: PlateConfig, gains_hint=None, fixed=None):
    """Composite plate layers into frame t over Q. layers: [(s, image of s in frame-t coords, weight map)], weights sum
    to 1 where any layer covers. Per source: per-channel gain from the ring around Q (median ratio), then a seam offset
    diffused from agreeing margin pixels (push-pull, clipped +-12). Returns (out, gain-only plate P0, gains)."""
    F = F_t.astype(np.float32)
    acc = np.zeros_like(F)
    acc0 = np.zeros_like(F)
    wsum = np.zeros(F.shape[:2], np.float32)
    used_g = {}
    ring = _ring_band(Q, valid_t, 2, 14)
    band = _ring_band(Q, valid_t, 0, 4)
    for s, P, w in layers:
        A = w > 0
        if not A.any():
            continue
        Pf = P.astype(np.float32)
        near = _grow(A, 28)
        rg = ring & near
        if fixed is not None and s in fixed:
            g = np.asarray(fixed[s], np.float32)
        else:
            hint = (gains_hint or {}).get(s, [1, 1, 1])
            g = robust_gain(F, Pf, rg, hint) if rg.sum() >= 40 else None
            if g is None:
                g = np.array(hint, np.float32)
        g = np.clip(g, 0.8, 1.25).astype(np.float32)
        used_g[s] = g
        G0 = Pf * g
        G = G0
        kn = band & near & (np.abs(F - G0).max(-1) < 2 * cfg.state_tau)
        if kn.sum() > 20:
            off = np.zeros_like(F)
            off[kn] = (F - G0)[kn]
            off = np.clip(push_pull(off, kn), -12, 12)
            off = cv2.GaussianBlur(off, (0, 0), 3.0)
            G = G0 + off
        acc += G * w[..., None]
        acc0 += G0 * w[..., None]
        wsum += w
    cov = wsum > 1e-6
    out = F.copy()
    out[cov] = acc[cov] / wsum[cov, None]
    P0 = np.zeros_like(F)
    P0[cov] = acc0[cov] / wsum[cov, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), P0, used_g, cov


def disturbance(F_t, P0):
    """Blurred max-channel colour difference between the frame and the (gain-corrected) plate, tolerant to +-1 px of
    misregistration: the frame is compared to the min..max range of the plate over a 3x3 neighbourhood, so texture
    edges that moved by a sub-pixel camera shake do not read as a change while shadows and dents (smooth, wide) do."""
    F = F_t.astype(np.float32)
    P = P0.astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    hi, lo = cv2.dilate(P, k), cv2.erode(P, k)
    d = np.maximum(np.maximum(F - hi, lo - F), 0).max(-1)
    return cv2.GaussianBlur(d, (0, 0), 1.5)


def classify_impact(F_t, P0, comp, ratio_max=0.92):
    """Shadow (darker, same hue) vs surface disturbance, per pixel of a disturbance component."""
    f = F_t.astype(np.float32) + 1
    p = P0 + 1
    lf, lp = f.mean(-1), p.mean(-1)
    ratio = lf / lp
    chroma = np.abs(f / lf[..., None] - p / lp[..., None]).max(-1)
    return comp & (ratio < ratio_max) & (chroma < 0.10)


def _merge_plans(core, env):
    """Core plan first; the env plan fills only cells the core left unassigned (its moments become further levels)."""
    ac, lc, rc = core
    ae, le, re_ = env
    if ae is None:
        return core
    if ac is None:
        return env
    assign = np.where(ac >= 0, ac, ae)
    out, seen = [], set()
    top = max([p["level"] for p in lc], default=0)
    for p in lc + [dict(q, level=q["level"] + top) for q in le]:
        if p["s"] in seen:
            continue
        n = int((assign == p["s"]).sum())
        if n:
            seen.add(p["s"])
            out.append(dict(p, cells=n))
    return assign, out, (rc if rc and re_ else None)


class CleanPlateEngine:
    """Pass 1: affected selection regions; plan (Viterbi, all levels); raw disturbance with lingering tracking (env).
    Pass 2 (frame()): temporally stabilised affected region (2-of-3 vote), feathered plate composite, provenance."""

    def __init__(self, frames, remove, exclude, protect, dynamic, geo, cfg: PlateConfig, base=None, manual=None,
                 say=lambda **k: None, cancel=lambda: False):
        self.frames, self.remove, self.exclude, self.protect = frames, remove, exclude, protect
        self.dynamic = dynamic if dynamic is not None else [np.zeros_like(r) for r in remove]
        self.geo, self.cfg, self.base = geo, cfg, base      # base(t) -> (out, prov dict) of a temporal run, or None
        self.manual = manual                                 # manual(t) -> bool mask or None (user-drawn affected region)
        self.say, self.cancel = say, cancel
        self.T = len(frames)
        self.H, self.W = frames[0].shape[:2]
        say(stage="clean plate discovery", done=0, total=self.T)
        self.an = PlateAnalysis(frames, remove, exclude, protect, dynamic, geo, cfg, say=say)
        self.r_inf = self.an.r_inf

    def _other(self, t):
        """Never attributed or touched: protected subjects (dilated) and other excluded / moving things away from the
        removed people (the protected subject's chalk bag, a passer-by)."""
        R = self.remove[t]
        near_r = _grow(R, self.r_inf)
        far_ex = self.exclude[t] & ~_grow(R, 14)
        # motion connected to a removed person (their moving shadow, a dragged mat) is theirs; only motion blobs that
        # never reach their influence zone belong to someone or something else
        dyn = self.dynamic[t] & ~near_r
        if dyn.any():
            n, lab = cv2.connectedComponents(self.dynamic[t].astype(np.uint8), connectivity=8)
            own = np.unique(lab[near_r & self.dynamic[t]])
            dyn &= ~np.isin(lab, own[own > 0])
        return _grow(self.protect[t], 6) | _grow(far_ex, 4) | dyn

    def _bg(self, s):
        """Pixels of frame s that show background (not foreground, not motion, 6 px margin)."""
        c = self.__dict__.setdefault("_bgc", {})
        if s not in c:
            if len(c) > 64:
                c.pop(next(iter(c)))
            c[s] = ~_grow(self.exclude[s] | self.dynamic[s], 6)
        return c[s]

    def _layers(self, t, assign, levels, need=None):
        """Plate layers with soft transitions at pixel level: each moment's cell mask is blurred (sigma feather/2) and
        gated by the moment's own pixel-level background (it must show background there), then the weights are
        normalised, so moments meet in a soft band that follows the occluders instead of the cell grid."""
        cfg = self.cfg
        out, direct = [], {}
        order = [p["s"] for p in sorted(levels, key=lambda p: p["level"])]
        raw = {}
        union = np.zeros((self.H, self.W), bool)
        for s in order:
            Hs = self.an.H_st(s, t)
            if corner_disp(Hs, self.W, self.H) < cfg.direct_px:
                img, direct[s], pv = self.frames[s], True, self._bg(s)
            else:
                img = cv2.warpPerspective(self.frames[s], Hs, (self.W, self.H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                direct[s] = False
                pv = cv2.warpPerspective(self._bg(s).astype(np.uint8), Hs, (self.W, self.H), flags=cv2.INTER_NEAREST) > 0
            m = self.an.cells_to_frame(t, assign == s)
            union |= m
            raw[s] = (img, m, pv)
        tot = np.zeros((self.H, self.W), np.float32)
        ws = {}
        for s in order:
            img, m, pv = raw[s]
            w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), cfg.feather / 2) if len(order) > 1 else m.astype(np.float32)
            w = np.where(pv | m, w, 0).astype(np.float32)
            w = np.where(m, np.maximum(w, 1e-3), w)            # inside its own cells a moment always counts
            ws[s] = w
            tot += w
        extra = {}
        if need is not None:
            # person pixels just outside every chosen moment's cells: the first moment (by level) of THIS frame that
            # shows background there supplies them, instead of dropping them to the fallback
            gap = need & ~union
            for s in order:
                if not gap.any():
                    break
                take = gap & raw[s][2]
                if take.any():
                    extra[s] = take
                    gap &= ~take
        self._gap_px = int(sum(int(v.sum()) for v in extra.values()))
        self._gap = np.logical_or.reduce(list(extra.values())) if extra else None
        for s in order:
            w = np.where(union, ws[s] / np.maximum(tot, 1e-6), 0).astype(np.float32)
            if s in extra:
                w[extra[s]] = 1.0
            out.append((s, raw[s][0], w))
        return out, direct

    def run(self):
        cfg, T, H, W = self.cfg, self.T, self.H, self.W
        t0 = time.perf_counter()
        # selection regions
        regions = []
        self._zone_only = [None] * T                # env extension of each region (outside person + drawn areas)
        zones = [_grow(self.remove[t], self.r_inf) if cfg.env else None for t in range(T)]
        for t in range(T):
            R = self.remove[t]
            region = R.copy()
            man = self.manual(t) if self.manual else None
            if man is not None:
                region |= man & ~_grow(self.protect[t], 1)
            if cfg.env:
                rec = np.zeros((H, W), bool)
                for u in range(max(0, t - cfg.linger_frames), t + 1):
                    if self.an.shot_idx[u] == self.an.shot_idx[t]:
                        rec |= zones[u]
                reach = int(np.clip(cfg.impact_reach * self.an.person_h, self.r_inf, 0.35 * max(H, W)))
                if R.any() and reach > self.r_inf:
                    rec |= _grow(R, reach)
                ext = rec & ~_grow(self.protect[t], 3) & ~region
                self._zone_only[t] = ext
                region |= ext
            regions.append(region)
        self.regions = regions
        if cfg.env:
            # the person (and drawn) area is planned first, exactly as without restoration, so the larger impact
            # search area can never pull the person's plate towards a moment that suits the surroundings better;
            # the surroundings are then planned and fill only the cells the core plan left open
            core = [self.remove[t] | (regions[t] & ~self._zone_only[t]) if self._zone_only[t] is not None else self.remove[t]
                    for t in range(T)]
            pc = self.an.plan(core, say=self.say, cancel=self.cancel)
            pe = self.an.plan(regions, say=self.say, cancel=self.cancel)
            self.plans = [_merge_plans(a, b) for a, b in zip(pc, pe)]
            # person cells that only ever had still-settling views: a settling view of the floor is still better than
            # no observation, so the person (never the surroundings) may use one; reported like any other level
            left = []
            for t in range(T):
                a_ = self.plans[t][0]
                if a_ is None or not self.remove[t].any():
                    left.append(None)
                    continue
                rc = self.an.cells_of(t, self.remove[t]) & (a_ < 0)
                left.append(self.an.cells_to_frame(t, rc) & self.remove[t] if rc.any() else None)
            if any(x is not None for x in left):
                self.an.cand_key = "cand_all"
                try:
                    pl = self.an.plan(left, say=self.say, cancel=self.cancel)
                finally:
                    self.an.cand_key = "cand"
                self.plans = [_merge_plans(a, b) if b[0] is not None and l is not None else a for a, b, l in zip(self.plans, pl, left)]
        else:
            self.plans = self.an.plan(regions, say=self.say, cancel=self.cancel)
        self.gains = self._gain_pass()
        raw = [None] * T
        layer_hint = [None] * T
        persist = np.zeros((H, W), bool)
        if cfg.env:
            for t in range(T):
                if self.cancel():
                    raise InterruptedError("cancelled")
                assign, levels, _ = self.plans[t]
                R = self.remove[t]
                if assign is None or not (assign >= 0).any():
                    persist[:] = False
                    continue
                layers, _ = self._layers(t, assign, levels)
                valid_t = ~(self.exclude[t] | self.dynamic[t])
                hint = {p["s"]: p["gain"] for p in levels}
                _, P0, _, covered = compose(self.frames[t], layers, regions[t], valid_t, cfg, hint, fixed=self.gains[t])
                d = disturbance(self.frames[t], P0)
                other = self._other(t)
                allowed = regions[t] & covered & ~R & ~other
                grow = allowed & (d > cfg.impact_tau * cfg.impact_grow)
                seeds = allowed & (d > cfg.impact_tau)
                n, lab, st, _ = cv2.connectedComponentsWithStats(grow.astype(np.uint8), connectivity=8)
                imp = np.zeros((H, W), bool)
                pers = np.zeros((H, W), bool)
                # attributed by proximity, not contact: a soft cast shadow or a crease often detaches from the feet
                # by a few px under the threshold; the person-scaled influence radius decides what is "next to" them
                touch_r = _grow(R, max(3, self.r_inf // 2))
                dR = cv2.distanceTransform((~R).astype(np.uint8), cv2.DIST_L2, 3)
                touch_o = _grow(other, 2)
                cap = cfg.impact_area * max(int(R.sum()), 1)
                for c in range(1, n):
                    if st[c, 4] < cfg.impact_min_px:
                        continue
                    comp = lab == c
                    if not (comp & seeds).any():
                        continue
                    nr, no = int((comp & touch_r).sum()), int((comp & touch_o).sum())
                    if no and nr <= 4 * no:            # touches a protected subject / other mover: never attributed
                        continue
                    if nr:
                        if st[c, 4] > cap:
                            # oversized (merged with unrelated change): keep only the part nearest the person
                            dc = dR[comp]
                            comp = comp & (dR <= np.partition(dc, int(cap) - 1)[int(cap) - 1])
                        imp |= comp
                    elif (comp & persist).any():
                        pers |= comp
                raw[t] = imp | pers
                layer_hint[t] = pers
                persist = imp | pers
                if t % 20 == 0:
                    self.say(stage="environmental impact", done=t + 1, total=T)
        self.raw, self.layer_hint = raw, layer_hint
        self.seconds_pass1 = round(time.perf_counter() - t0, 1)

    def _gain_pass(self):
        """Per-channel gain of each plate moment against frame t (median ratio on a 2..14 px ring of valid target
        pixels near the moment's patch), then smoothed over time per moment (median over +-6 frames where the same
        moment is used): the ring changes as people move around it, the true exposure difference does not."""
        T = self.T
        raw = [dict() for _ in range(T)]
        for t in range(T):
            assign, levels, _ = self.plans[t]
            if assign is None or not levels:
                continue
            Q = self.regions[t]
            # exposure is measured outside every person's influence zone (their shadow, halo and contact live there)
            # and only where the plate already agrees with the frame
            r = self.an.r_inf
            valid_t = ~_grow(self.exclude[t] | self.dynamic[t], r) & ~Q
            ring = _ring_band(Q, valid_t, 2, 14 + r)
            F = self.frames[t].astype(np.float32)
            for p in levels:
                s = p["s"]
                A = self.an.cells_to_frame(t, assign == s)
                G = self.an.expo_gain(s, t)
                raw[t][s] = G
                rg = ring & _grow(A, 28 + r)
                if rg.sum() < 40:
                    continue
                Hs = self.an.H_st(s, t)
                P = cv2.warpPerspective(self.frames[s], Hs, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                g = robust_gain(F, P, rg, G)
                if g is not None:                       # local refinement is allowed +-3 % around the exposure ratio
                    raw[t][s] = G * np.clip(g / G, 0.97, 1.03)
            if t % 40 == 0:
                self.say(stage="clean plate exposure", done=t + 1, total=T)
        out = [dict() for _ in range(T)]
        for t in range(T):
            for s in {p["s"] for p in (self.plans[t][1] or [])}:
                vals = [raw[u][s] for u in range(max(0, t - 6), min(T, t + 7)) if s in raw[u]]
                if vals:
                    out[t][s] = np.clip(np.median(np.stack(vals), 0), 0.8, 1.25)
        return out

    def affected(self, t):
        """Final affected region of frame t and its env layer map."""
        R = self.remove[t]
        H, W = self.H, self.W
        layer = np.zeros((H, W), np.uint8)
        Q = R.copy()
        layer[R] = C.ENV_PERSON
        if self.manual:
            man = self.manual(t)
            if man is not None:
                m = man & ~_grow(self.protect[t], 1) & ~R
                Q |= m
                layer[m] = C.ENV_MANUAL
        if self.cfg.env and self.raw[t] is not None:
            nbrs = [self.raw[u] for u in (t - 1, t + 1) if 0 <= u < self.T and self.raw[u] is not None]
            votes = self.raw[t].astype(np.uint8) + sum(x.astype(np.uint8) for x in nbrs) if nbrs else self.raw[t].astype(np.uint8)
            imp = votes >= (2 if nbrs else 1)
            imp = cv2.morphologyEx(imp.astype(np.uint8), cv2.MORPH_CLOSE, _disk(2)).astype(bool)
            imp = _grow(imp, 2) & ~_grow(self.protect[t], 2) & ~R
            Q |= imp
            pers = (self.layer_hint[t] if self.layer_hint[t] is not None else np.zeros_like(imp))
            pers = _grow(pers, 2) & imp
            layer[imp] = C.ENV_SURFACE
            layer[pers] = C.ENV_PERSIST
        return Q, layer

    def frame(self, t):
        """(out, prov dict, info) for frame t. Call run() first."""
        cfg, H, W = self.cfg, self.H, self.W
        F = self.frames[t]
        Q, layer = self.affected(t)
        cat = np.zeros((H, W), np.uint8)
        conf = np.zeros((H, W), np.uint8)
        src = np.full((H, W), -1, np.int16)
        src2 = np.full((H, W), -1, np.int16)
        w01 = np.zeros((H, W, 2), np.uint8)
        nobs = np.zeros((H, W), np.uint8)
        sxy = np.full((H, W, 2), -1, np.float16)
        out = F.copy()
        assign, levels, reason = self.plans[t]
        info = {"plates": [dict(p) for p in levels]}
        if reason:
            info["reason"] = reason
        plated = np.zeros((H, W), bool)
        if Q.any() and assign is not None and (assign >= 0).any():
            layers, direct = self._layers(t, assign, levels, need=self.remove[t])
            # person pixels next to the chosen cells, filled by a moment whose state was verified on those cells only
            info["gap_fill_px"] = self._gap_px
            covered = np.zeros((H, W), bool)
            for _, _, w in layers:
                covered |= w > 0
            # restored environment must be fully plated; the person region may fall back to the temporal engine
            Q = Q & (covered | self.remove[t])
            layer[~Q] = 0
            alpha = None
            if cfg.env and (layer >= C.ENV_SHADOW).any():
                # soft outer edge for restored ENVIRONMENT only: the disturbance boundary is a threshold contour, so
                # plate and original nearly agree there; a 1.6 px sigma ramp hides the step. Inside the person mask
                # alpha stays 1 (the removed person is never blended back); protected / other movers are not touched.
                band = _grow(Q & ~self.remove[t], 4) & ~Q & covered & ~self._other(t)
                a = cv2.GaussianBlur(Q.astype(np.float32), (0, 0), 1.6)
                alpha = np.where(self.remove[t], 1.0, np.where(Q | band, a, 0)).astype(np.float32)
                bandx = band & (alpha > 0.02)
                lay_d = cv2.dilate(layer, np.ones((9, 9), np.uint8))
                layer[bandx] = np.where(lay_d[bandx] >= C.ENV_SHADOW, lay_d[bandx], C.ENV_SURFACE)
                Q = Q | bandx
            valid_t = ~(self.exclude[t] | self.dynamic[t]) & ~Q
            hint = {p["s"]: p["gain"] for p in levels}
            layers = [(s, img, np.where(Q, w, 0).astype(np.float32)) for s, img, w in layers]
            comp, P0, gains, cov = compose(F, layers, Q & covered, valid_t, cfg, hint, fixed=self.gains[t])
            if cfg.env:
                sh_ = classify_impact(F, P0, (layer == C.ENV_SURFACE) & cov, cfg.shadow_ratio)
                layer[sh_] = C.ENV_SHADOW
            m = Q & cov
            if alpha is None:
                out[m] = comp[m]
            else:
                a3 = alpha[m][:, None]
                out[m] = np.clip(np.rint(a3 * comp[m] + (1 - a3) * F[m]), 0, 255).astype(np.uint8)
            plated = m
            byS = {p["s"]: p for p in info["plates"]}
            stack = np.stack([w for _, _, w in layers], 0)
            ids = np.array([s for s, _, _ in layers])
            order = np.argsort(-stack, axis=0)
            top = ids[order[0]]
            sec = ids[order[1]] if len(ids) > 1 else np.full((H, W), -1)
            wt = np.take_along_axis(stack, order[:1], 0)[0]
            w2 = np.take_along_axis(stack, order[1:2], 0)[0] if len(ids) > 1 else np.zeros((H, W), np.float32)
            src[m] = top[m]
            has2 = m & (w2 > 0.02)
            src2[has2] = sec[has2]
            w01[m, 0] = np.clip(wt[m] * 255, 0, 255).astype(np.uint8)
            w01[has2, 1] = np.clip(w2[has2] * 255, 0, 255).astype(np.uint8)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            for s, _, _ in layers:
                ms = m & (src == s)
                if not ms.any():
                    continue
                cat[ms] = C.CLEAN_DIRECT if (direct[s] and not has2[ms].any()) else C.CLEAN_WARPED
                if direct[s]:
                    cat[ms & has2] = C.CLEAN_WARPED          # a blend of two moments is resampled content
                p = byS.get(s, {})
                e = p.get("err", cfg.state_tau)
                conf[ms] = int(round(float(np.clip(1.0 - 0.5 * e / cfg.state_tau, 0.05, 1.0)) * 254 + 1))
                nobs[ms] = min(255, int(p.get("stable_run", 1)))
                Hi = np.linalg.inv(self.an.H_st(s, t))
                pts = np.stack([xx[ms], yy[ms], np.ones(int(ms.sum()), np.float32)], 0)
                qq = Hi @ pts
                sxy[ms] = np.stack([qq[0] / qq[2], qq[1] / qq[2]], -1).astype(np.float16)
                if s in byS:
                    byS[s]["applied_gain"] = [round(float(v), 4) for v in gains.get(s, [1, 1, 1])]
                    byS[s]["px"] = int(ms.sum())
                    byS[s]["direct"] = bool(direct[s])
            if self._gap is not None:
                # gap-filled person pixels: a real clean observation, but its state was verified on adjacent cells
                # only, so it is never better than LOW reliability
                g_ = self._gap & m
                conf[g_] = np.minimum(conf[g_], int(round(0.35 * 254 + 1)))
        rest = Q & ~plated
        if rest.any():
            if self.base is not None:
                bo, bp = self.base(t)
                out[rest] = bo[rest]
                for k_, arr in (("cat", cat), ("conf", conf), ("src", src), ("src2", src2), ("w01", w01), ("nobs", nobs), ("sxy", sxy)):
                    arr[rest] = bp[k_][rest]
                info["fallback_px"] = int(rest.sum())
                info["fallback_observed_px"] = int(np.isin(bp["cat"][rest], C.TEMPORAL).sum())
            else:
                cat[rest] = C.UNOBSERVED
                info["fallback_px"] = int(rest.sum())
                info["fallback_observed_px"] = 0
            outside = rest & ~self.remove[t]       # the temporal engine solved the person mask only
            cat[outside] = C.ORIGINAL
            out[outside] = F[outside]
            layer[outside] = 0
        info["affected_px"] = int((layer > 0).sum())
        info["layers"] = {C.ENV_NAMES[k]: int((layer == k).sum()) for k in (1, 2, 3, 4, 5)}
        prov = {"cat": cat, "conf": conf, "src": src, "src2": src2, "w01": w01, "nobs": nobs, "sxy": sxy, "env": layer}
        return out, prov, info
