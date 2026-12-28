"""X-RAY TEMPORAL MEMORY ENGINE (Phase II reconstruction engine).

V1 reconstructed every frame independently: a greedy, per-frame choice of a handful of source frames, a per-frame
consensus, per-frame flow refinement. Consecutive frames therefore often used different evidence for the same
wall pixel, which shows up as flicker, blinking fragments and broken structures (see docs/phase2/ROOT_CAUSE.md).

The memory engine treats the background as one persistent thing:

* **One coordinate system per shot.** Every frame is related to every other frame of the shot by the composed
  chain of consecutive homographies (identity for a static camera). Because frame t+1's mapping is frame t's
  mapping times one step, the same physical surface lands on consistent coordinates in consecutive frames.
* **Validated observations only.** An observation of a background point is usable only if, in its own frame, it is
  inside the image, outside every exclusion mask (removed, protected and detected people), outside the motion-based
  dynamic mask (undetected people, shadows, cars), and not right at a mask edge. Invalid observations are not
  down-weighted, they are dropped.
* **Temporally local, temporally smooth estimate.** For every hidden point the engine gathers the valid
  observations nearest in time (both directions), weights them with a smooth kernel of the time distance and takes
  a robust mode (largest agreeing cluster, then its weighted mean). As t advances, the pool changes one observation
  at a time and the weights change smoothly, so the estimate cannot jump between unrelated sources. Nearest-in-time
  also minimises parallax and chain drift, which both grow with the time distance.
* **Explicit memory states** per pixel: never observed, observed once, observed repeatedly (agreeing), observations
  that disagree (temporally inconsistent), alignment rejected (geometrically uncertain).

Output: the same FrameResult as V1 (so the dashboard, exports and provenance tools keep working).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import config as C
from .fill import push_pull
from .geometry import IDENTITY
from .reconstruct import FrameResult, _roi, _weighted_mode


@dataclass
class MemoryConfig:
    method: str = "memory"
    pool: int = 10                  # valid observations per hidden pixel (nearest in time, both directions)
    tau: float = 12.0               # temporal kernel (frames): weight = exp(-|s-t| / tau)
    batch: int = 16                 # frames gathered per round (nearest first)
    max_frames: int = 160           # cap on frames examined per target
    thin_far: bool = False          # FAST: examine every frame within 24, every 2nd to 64, every 4th beyond (fewer agreeing views -> less coverage)
    probe_px: float = 3.0           # chain residual up to which the chain is trusted without alternatives
    near_chain: int = 6             # within this many frames the chain is trusted as is (no direct fit, no match check)
    stall_batches: int = 2          # stop once this many consecutive batches add (almost) nothing to the pixels still short of evidence
    bridge: bool = False            # post-pass: fill a pixel unresolved for ONE frame from the agreeing recoveries of t-1 and t+1 (LOW)
    bridge_agree: float = 18.0      # max colour difference between the two neighbours' recoveries
    regions: bool = True            # solve spatially separate holes independently (own ROI, ring, alignment, geometric check)
    region_gap: int = 40            # holes closer than this (px) share a region
    max_regions: int = 8            # above this the gap grows until the holes form at most this many regions
    agree_tau: float = 20.0         # colour distance for two observations to agree
    edge_px: float = 3.0            # drop observations this close to their own frame's exclusion edge
    ring: int = 16
    reject_err: float = 26.0        # median ring error above which a source is not trusted for this target
    photometric: bool = True
    seam: bool = True
    high: float = 0.6               # confidence levels (see CONFIDENCE ENGINE in frame()): >= high HIGH,
    medium: float = 0.5             # >= medium MEDIUM (0.4 -> 0.5 after E24: 0.4-0.5 fills were confident too often), >= reject_below LOW (shown, labelled), below: not used
    reject_below: float = 0.15
    direct: bool = False            # also try the direct pairwise homography (accurate, but chosen per frame)
    local: bool = False             # APAP moving-DLT local alignment from rigid (epipolar-consistent) matches
    switch_ratio: float = 0.85      # an alternative alignment must cut the ring error by >= 15 % to replace the chain
    local_min_matches: int = 40
    geo_check: bool = True          # verify each alignment against rigid (epipolar-consistent) feature matches near the hole
    geo_reject: float = 6.0         # 75th-percentile match residual (px) above which a source is geometrically unreliable
    geo_soft: float = 1.5           # residual (px) that costs nothing; above it the alignment score decays (scale 3 px)
    geo_min_matches: int = 8
    geo_hard: bool = True           # reject sources above geo_reject (else only down-weight them)
    geo_dyn_filter: bool = True     # ignore matches that fall on the motion-foreground mask (unexcluded movers)
    interp: str = "cubic"           # source resampling: cubic (default, +0.1-0.7 dB on synthetic pans) | linear
    refine: bool = False            # DIS optical-flow refinement on top of the chosen alignment (kept only if it helps the ring)
    flow_skip_err: float = 4.0      # ring error below which refinement is not attempted
    fuse_top: int = 0               # 0: mean of the whole agreeing cluster; k: mean of the k strongest agreeing observations
    fallback: str = "none"          # none | interpolate | lama (unresolved only, labelled separately)

    def dict(self):
        return asdict(self)


class MemoryEngine:
    def __init__(self, frames, remove, exclude, shots, geo, cfg: MemoryConfig, dynamic=None, fps: float = 30.0):
        self.frames, self.remove, self.exclude = frames, remove, exclude
        self.dynamic = dynamic
        self.shots, self.geo, self.cfg, self.fps = shots, geo, cfg, fps
        self.T = len(frames)
        self.h, self.w = frames[0].shape[:2]
        self._valid_cache: dict = {}
        self._kinds: dict = {}
        self._gray: dict = {}

    def shot(self, t):
        for a, b in self.shots:
            if a <= t < b:
                return a, b
        return 0, self.T

    def gray(self, t):
        if t not in self._gray:
            if len(self._gray) > 48:
                self._gray.pop(next(iter(self._gray)))
            self._gray[t] = cv2.cvtColor(self.frames[t], cv2.COLOR_BGR2GRAY)
        return self._gray[t]

    def valid_map(self, s):
        """uint8 distance (px, capped) to the nearest invalid pixel of frame s; 0 = invalid."""
        if s not in self._valid_cache:
            if len(self._valid_cache) > 96:
                self._valid_cache.pop(next(iter(self._valid_cache)))
            bad = self.exclude[s].copy()
            if self.dynamic is not None:
                bad |= self.dynamic[s]
            d = cv2.distanceTransform((~bad).astype(np.uint8), cv2.DIST_L2, 3)
            self._valid_cache[s] = np.minimum(d, 250).astype(np.uint8)
        return self._valid_cache[s]

    def H(self, s, t):
        """s -> t through the composed chain (consistent across consecutive targets); None if unavailable."""
        geo = self.geo
        if geo is None or geo.shot_of(t) in geo.static_shots:
            return IDENTITY
        if not (geo.chain_ok[s] and geo.chain_ok[t]):
            return None
        H = np.linalg.inv(geo.chain[t]) @ geo.chain[s]
        return H / H[2, 2]

    def _warp(self, s, roi, mx, my):
        flag = cv2.INTER_CUBIC if self.cfg.interp == "cubic" else cv2.INTER_LINEAR
        col = cv2.remap(self.frames[s], mx, my, flag, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        dist = cv2.remap(self.valid_map(s), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        # out of bounds (incl. a 1 px safety band at the source frame border) is invalid, never "black evidence"
        inb = (mx >= 1) & (my >= 1) & (mx <= self.w - 2) & (my <= self.h - 2)
        dist[~inb] = 0
        return col, dist, np.stack([mx, my], -1)

    def _candidates(self, s, t, roi, Hst, grid, full=True):
        """Alternative alignments of source s to target t inside the ROI: (name, colour, edge distance, coords).
        The composed chain is always first (temporally coherent); a direct pairwise homography and an APAP local warp
        are added when enabled and available. The caller keeps the one that best explains the visible ring."""
        y0, y1, x0, x1 = roi
        xx, yy = grid
        if Hst is IDENTITY or np.allclose(Hst, IDENTITY):
            col = self.frames[s][y0:y1, x0:x1].astype(np.float32)
            dist = self.valid_map(s)[y0:y1, x0:x1].astype(np.float32)
            yield "identity", col, dist, np.stack([xx, yy], -1), None
            return
        pts = np.stack([xx, yy], -1).reshape(-1, 1, 2)

        def by_h(H):
            q = cv2.perspectiveTransform(pts, np.linalg.inv(H)).reshape(xx.shape + (2,))
            return self._warp(s, roi, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32))
        yield ("chain", *by_h(Hst), Hst)
        if not full:                                   # chain verified (or neighbouring frame): no alternatives needed
            return
        if self.cfg.direct and self.geo is not None:
            d = self.geo.direct(s, t)
            if d.ok:
                yield ("direct", *by_h(d.H), d.H)
        if self.cfg.local and self.geo is not None:
            from .geometry import apap_map, rigid_matches
            rm = rigid_matches(self.geo, s, t)
            if rm is not None and len(rm[0]) >= self.cfg.local_min_matches:
                mx, my = apap_map(rm[1], rm[0], roi, Hst, img_wh=(self.w, self.h))
                yield ("local", *self._warp(s, roi, mx, my), None)

    def _refine(self, t, s, roi, q, col_roi, known_t, pidx, tgt_P, rmask, gain):
        """Local optical-flow correction of an alignment (as in V1): DIS flow between the target and the warped source on
        the visible ring, diffused into the hole, applied to the source sampling map. Returns (ring_err, colP, distP, q) or None."""
        y0, y1, x0, x1 = roi
        tg = np.ascontiguousarray(self.gray(t)[y0:y1, x0:x1])
        wg = cv2.cvtColor(np.clip(col_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        est = known_t & (cv2.remap(self.valid_map(s), q[..., 0], q[..., 1], cv2.INTER_NEAREST, borderValue=0) >= self.cfg.edge_px)
        if est.sum() < 400 or min(tg.shape) < 16:
            return None
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f = dis.calc(tg, wg, None)                                   # tg(x) ~ wg(x + f(x))
        k = cv2.erode(est.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if k.sum() < 200:
            return None
        f = cv2.GaussianBlur(push_pull(f, k), (0, 0), 2.0)
        gx, gy = np.meshgrid(np.arange(x1 - x0, dtype=np.float32), np.arange(y1 - y0, dtype=np.float32))
        mx = cv2.remap(np.ascontiguousarray(q[..., 0]), gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my = cv2.remap(np.ascontiguousarray(q[..., 1]), gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        col2, dist2, q2 = self._warp(s, roi, mx, my)
        colP = col2[pidx] * gain
        distP = dist2[pidx]
        rm = rmask & (distP >= self.cfg.edge_px)
        if rm.sum() < 30:
            return None
        err = float(np.median(np.abs(colP[rm] - tgt_P[rm])))
        return err, colP, distP, q2

    def _geo_residual(self, s, t, roi, H, q, margin=48):
        """75th-percentile distance (px) between where an alignment puts rigid feature matches near the hole and where
        they really are. Ring colour error cannot tell alignments apart on textureless surroundings (white walls); this
        can. Returns nan when there are too few matches to judge."""
        if self.geo is None:
            return float("nan")
        from .geometry import rigid_matches
        rm = rigid_matches(self.geo, s, t)
        if rm is None:
            return float("nan")
        ps, pt = rm
        if self.cfg.geo_dyn_filter and self.dynamic is not None:
            def on(m, p):
                xi = np.clip(np.rint(p[:, 0]).astype(int), 0, self.w - 1)
                yi = np.clip(np.rint(p[:, 1]).astype(int), 0, self.h - 1)
                return m[yi, xi]
            keep = ~on(self.dynamic[t], pt) & ~on(self.dynamic[s], ps)
            ps, pt = ps[keep], pt[keep]
        y0, y1, x0, x1 = roi
        if H is not None:
            sel = (pt[:, 0] >= x0 - margin) & (pt[:, 0] < x1 + margin) & (pt[:, 1] >= y0 - margin) & (pt[:, 1] < y1 + margin)
            if sel.sum() < self.cfg.geo_min_matches:
                return float("nan")
            Hi = np.linalg.inv(H)
            qq = cv2.perspectiveTransform(pt[sel].reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2)
        else:                                     # local warp: sample its map at the matches inside the ROI
            sel = (pt[:, 0] >= x0) & (pt[:, 0] < x1 - 1) & (pt[:, 1] >= y0) & (pt[:, 1] < y1 - 1)
            if sel.sum() < self.cfg.geo_min_matches:
                return float("nan")
            m = pt[sel].astype(np.float32)
            u = (m[:, 0] - np.float32(x0)).reshape(-1, 1).astype(np.float32)     # remap needs float32 maps
            v = (m[:, 1] - np.float32(y0)).reshape(-1, 1).astype(np.float32)
            mx = cv2.remap(np.ascontiguousarray(q[..., 0], np.float32), u, v, cv2.INTER_LINEAR)
            my = cv2.remap(np.ascontiguousarray(q[..., 1], np.float32), u, v, cv2.INTER_LINEAR)
            qq = np.concatenate([mx, my], 1)
        r = np.linalg.norm(qq - ps[sel], axis=1)
        return float(np.percentile(r, 75))

    def _regions(self, hole):
        """Spatially separate groups of hidden pixels. One region spanning a scattered crowd would force one alignment
        (and one geometric verdict) on near and far surfaces at once: a source that fits one person's surroundings
        would be rejected because of another's."""
        cfg = self.cfg
        if not cfg.regions:
            return [hole]
        gap = cfg.region_gap
        u8 = hole.astype(np.uint8)
        while True:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap | 1, gap | 1))
            n, lab = cv2.connectedComponents(cv2.dilate(u8, k), connectivity=8)
            if n - 1 <= cfg.max_regions or gap > max(self.h, self.w):
                break
            gap *= 2
        if n <= 2:
            return [hole]
        regs = [hole & (lab == i) for i in range(1, n)]
        return sorted((r for r in regs if r.any()), key=lambda r: -int(r.sum()))

    def frame(self, t, trace=False) -> FrameResult:
        hole = self.remove[t]
        regs = self._regions(hole) if hole.any() else [hole]
        if len(regs) == 1:
            return self._fallback(t, self._solve(t, hole))
        t0 = time.perf_counter()
        res = None
        infos = []
        for k, rh in enumerate(regs):
            r = self._solve(t, rh)
            for src_rec in r.info.get("sources", []):
                src_rec["region"] = k
            if res is None:
                res = r
            else:
                for a, b in zip((res.out, res.cat, res.conf, res.src, res.src2, res.w01, res.nobs, res.sxy),
                                (r.out, r.cat, r.conf, r.src, r.src2, r.w01, r.nobs, r.sxy)):
                    a[rh] = b[rh]
            infos.append(r.info)
        info = {"t": t, "method": "memory", "hole_px": int(hole.sum()), "sources": [x for i in infos for x in i.get("sources", [])],
                "regions": [{"roi": [int(v) for v in i.get("roi", (0, 0, 0, 0))], "hole_px": i["hole_px"], "used": i.get("used", 0),
                             "rejected": i.get("rejected", 0), "examined": i.get("examined", 0),
                             "unresolved_reason": i.get("unresolved_reason")} for i in infos]}
        for key in ("examined", "used", "rejected", "no_geometry"):
            info[key] = int(sum(i.get(key, 0) for i in infos))
        mem = {}
        for i in infos:
            for key, v in (i.get("memory") or {}).items():
                mem[key] = mem.get(key, 0) + v
        info["memory"] = mem
        big = infos[0]                          # regions are sorted by size: report the largest one's scan
        for key in ("batches", "chain_trusted", "chain_drifting", "stopped"):
            if key in big:
                info[key] = big[key]
        info["recon_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        res.info = info
        return self._fallback(t, res)

    def _solve(self, t, hole) -> FrameResult:
        cfg = self.cfg
        h, w = self.h, self.w
        target = self.frames[t]
        out = target.copy()
        cat = np.zeros((h, w), np.uint8)
        conf = np.full((h, w), np.nan, np.float32)
        src = np.full((h, w), -1, np.int16)
        src2 = np.full((h, w), -1, np.int16)
        w01 = np.zeros((h, w, 2), np.uint8)
        nobs = np.zeros((h, w), np.uint8)
        sxy = np.full((h, w, 2), np.nan, np.float32)
        info = {"t": t, "method": "memory", "hole_px": int(hole.sum()), "sources": []}
        if not hole.any():
            return FrameResult(out, cat, conf, src, src2, w01, nobs, sxy, info)
        t0 = time.perf_counter()
        roi = _roi(hole, cfg.ring + 8, h, w)
        y0, y1, x0, x1 = roi
        hole_r = hole[y0:y1, x0:x1]
        bad_t = self.exclude[t][y0:y1, x0:x1] | (self.remove[t][y0:y1, x0:x1] & ~hole_r)   # other regions' holes are not ring
        if self.dynamic is not None:
            bad_t |= self.dynamic[t][y0:y1, x0:x1]
        info["roi"] = [int(v) for v in roi]
        known_t = ~bad_t & ~hole_r
        ring_r = cv2.dilate(hole_r.astype(np.uint8), np.ones((2 * cfg.ring + 1,) * 2, np.uint8)).astype(bool) & known_t
        P = hole_r | ring_r
        pidx = np.nonzero(P)
        is_hole = hole_r[pidx]
        N = len(pidx[0])
        tgt_P = target[y0:y1, x0:x1][pidx].astype(np.float32)
        grid = np.mgrid[y0:y1, x0:x1].astype(np.float32)[::-1]       # (xx, yy)
        grid = (grid[0], grid[1])
        a, b = self.shot(t)
        def keep(s):
            d = abs(s - t)
            return not cfg.thin_far or d <= 24 or (d <= 64 and d % 2 == 0) or d % 4 == 0
        cands = sorted((s for s in range(a, b) if s != t), key=lambda s: (abs(s - t), s))[:cfg.max_frames]
        cands = [s for s in cands if keep(s)]
        # per-pixel pool of the valid observations nearest in time: fixed slots, filled nearest first
        Kp = cfg.pool
        pc = np.zeros((Kp, N, 3), np.float32)
        pw = np.zeros((Kp, N), np.float32)
        ps = np.full((Kp, N), -1, np.int16)
        pq = np.full((Kp, N, 2), np.nan, np.float32)
        pa = np.zeros((Kp, N), np.float32)                 # alignment score of each observation (ring fit)
        have = np.zeros(N, np.int32)
        seen_rej = np.zeros(N, bool)                      # had a valid observation that was rejected as unreliable
        need_hole = lambda: (is_hole & (have < Kp)).any()
        n_rej = n_fail = n_used = 0
        i = 0
        stall = 0
        # adaptive verification, per direction in time: probe the chain at growing distances; while it fits the rigid
        # matches near the hole (<= probe_px) nearer sources use it as is, once it fails every further source gets
        # the full treatment (direct fit, local warp, geometric check)
        trusted = {1: cfg.near_chain, -1: cfg.near_chain}
        drifting = {1: False, -1: False}
        need_alt = cfg.direct or cfg.local or cfg.geo_check
        while i < len(cands) and need_hole():
            short_m = is_hole & (have < min(3, Kp))          # pixels still short of evidence (< 3 observations)
            before = have[short_m].copy()
            short = int(short_m.sum())
            for s in cands[i:i + cfg.batch]:
                Hst = self.H(s, t)
                if Hst is None:
                    n_fail += 1
                    info["sources"].append({"s": s, "dt": s - t, "status": "no geometry"})
                    continue
                sg, d = (1 if s > t else -1), abs(s - t)
                probe = float("nan")
                if not need_alt or Hst is IDENTITY or d <= cfg.near_chain:
                    full = False
                elif drifting[sg]:
                    full = True
                elif d <= trusted[sg]:
                    full = False
                else:
                    probe = self._geo_residual(s, t, roi, Hst, None) if cfg.geo_check else float("nan")
                    if math.isnan(probe) or probe <= cfg.probe_px:
                        trusted[sg] = int(d * 1.5) + 4
                        full = False
                    else:
                        drifting[sg] = True
                        full = True
                best = None
                for kind, col, dist, q, Hc in self._candidates(s, t, roi, Hst, grid, full=full):
                    distP = dist[pidx]
                    validP = distP >= cfg.edge_px
                    colP = col[pidx]
                    rmask = validP & ~is_hole
                    gain = np.ones(3, np.float32)
                    if cfg.photometric and rmask.sum() > 60:
                        mt = np.median(tgt_P[rmask], 0)
                        ms = np.median(colP[rmask], 0)
                        gain = np.clip((mt + 4) / (ms + 4), 0.75, 1.35).astype(np.float32)
                        colP = colP * gain
                    err = float(np.median(np.abs(colP[rmask] - tgt_P[rmask]))) if rmask.sum() > 30 else float("nan")
                    if kind == "chain" and not math.isnan(probe):
                        gres = probe
                    elif full and cfg.geo_check and kind != "identity":
                        gres = self._geo_residual(s, t, roi, Hc, q)
                    else:
                        gres = float("nan")
                    # the chain is preferred (temporal coherence). Another alignment replaces it when it fits the rigid
                    # matches clearly better or, without enough matches, explains the visible ring clearly better.
                    if best is None:
                        better = True
                    elif not math.isnan(gres) and not math.isnan(best[8]):
                        better = gres < 0.8 * best[8] - 0.5
                    elif not math.isnan(gres) and math.isnan(best[8]):
                        better = False
                    else:
                        better = not math.isnan(err) and (math.isnan(best[1]) or err < cfg.switch_ratio * best[1])
                    if better:
                        best = (kind, err, colP, distP, validP, rmask, gain, q, gres, col)
                kind, ring_err, colP, distP, validP, rmask, gain, q, gres, col_roi = best
                if cfg.refine and kind != "identity" and not math.isnan(ring_err) and ring_err >= cfg.flow_skip_err:
                    r = self._refine(t, s, roi, q, col_roi, known_t, pidx, tgt_P, rmask, gain)
                    if r is not None and r[0] < 0.92 * ring_err:
                        ring_err, colP, distP, q = r
                        validP = distP >= cfg.edge_px
                        kind = kind + "+flow"
                take = validP & (have < Kp)
                if not take.any():
                    continue
                if not math.isnan(ring_err) and ring_err > cfg.reject_err:
                    n_rej += 1
                    seen_rej |= validP & is_hole
                    info["sources"].append({"s": s, "dt": s - t, "status": "rejected: surroundings do not match", "ring_err": round(ring_err, 2)})
                    continue
                if cfg.geo_hard and not math.isnan(gres) and gres > cfg.geo_reject:
                    n_rej += 1
                    seen_rej |= validP & is_hole
                    info["sources"].append({"s": s, "dt": s - t, "status": "rejected: geometry does not fit (parallax or drift)",
                                            "align": kind, "geo_px": round(gres, 2)})
                    continue
                s_align = 0.6 if math.isnan(ring_err) else math.exp(-ring_err / 14.0)
                if not math.isnan(gres):
                    s_align *= math.exp(-max(0.0, gres - cfg.geo_soft) / 3.0)
                ti = np.nonzero(take)[0]
                slot = have[ti]
                pc[slot, ti] = colP[ti]
                pw[slot, ti] = math.exp(-abs(s - t) / cfg.tau) * s_align * np.clip(distP[ti] / (cfg.edge_px * 3), 0.4, 1.0)
                ps[slot, ti] = s
                pq[slot, ti] = q[pidx][ti]
                pa[slot, ti] = s_align
                have[ti] += 1
                n_used += 1
                self._kinds[kind] = self._kinds.get(kind, 0) + 1
                info["sources"].append({"s": s, "dt": s - t, "status": "used", "align": kind, "ring_err": None if math.isnan(ring_err) else round(ring_err, 2),
                                        "gain": [round(float(g), 3) for g in gain], "px": int((take & is_hole).sum()),
                                        "geo_px": None if math.isnan(gres) else round(gres, 2)})
            i += cfg.batch
            gained = int((have[short_m] > before).sum())         # short pixels that received a new observation
            info.setdefault("batches", []).append({"upto": min(i, len(cands)), "short": short, "gained": gained})
            stall = stall + 1 if gained < max(20, 0.005 * short) else 0
            if cfg.stall_batches and stall >= cfg.stall_batches:
                info["stopped"] = "no new evidence in the last batches"
                break
        info.update(examined=min(i, len(cands)), used=n_used, rejected=n_rej, no_geometry=n_fail,
                    chain_trusted={"past": trusted[-1], "future": trusted[1]}, chain_drifting={"past": drifting[-1], "future": drifting[1]})
        if n_used == 0:
            cat[hole] = C.UNOBSERVED if (n_rej == 0 and n_fail == 0) else C.UNRELIABLE
            info["unresolved_reason"] = "no valid observation anywhere in the shot"
            return FrameResult(out, cat, conf, src, src2, w01, nobs, sxy, info)
        V = pw > 0
        anyv = V.any(0)
        center, margin = _weighted_mode(pc, pw + 1e-9 * V, cfg.agree_tau)
        dist = np.abs(pc - center[None]).max(2)
        agree = V & (dist < cfg.agree_tau)
        Wa = pw * agree
        if cfg.fuse_top and Kp > cfg.fuse_top:
            kth = -np.sort(-Wa, 0)[cfg.fuse_top - 1]          # keep the k strongest agreeing observations per pixel
            Wf = np.where(Wa >= kth[None] - 1e-12, Wa, 0)
        else:
            Wf = Wa
        sw = Wa.sum(0)
        swf = Wf.sum(0)
        fused = np.where(swf[:, None] > 0, (Wf[..., None] * pc).sum(0) / np.maximum(swf[:, None], 1e-12), center)
        n_agree = agree.sum(0)
        n_valid = V.sum(0)
        if cfg.seam:
            ring_known = ~is_hole & anyv
            if ring_known.sum() > 30:
                off = np.zeros(P.shape + (3,), np.float32)
                kn = np.zeros(P.shape, bool)
                off[pidx[0][ring_known], pidx[1][ring_known]] = tgt_P[ring_known] - fused[ring_known]
                kn[pidx[0][ring_known], pidx[1][ring_known]] = True
                off = np.clip(push_pull(off, kn), -24, 24)
                fused = fused + off[pidx]
        # CONFIDENCE ENGINE (an interpretable heuristic, NOT a calibrated probability):
        #   support     1 - 0.5^n   independent agreeing observations (1 -> 0.5, 2 -> 0.75, 3 -> 0.875)
        #   consistency share of the valid observations that agree x how clearly the winning cluster beats the next
        #   alignment   weighted ring fit of the agreeing observations (how well their warp explains the visible ring)
        align = (Wa * pa).sum(0) / np.maximum(sw, 1e-12)
        support = 1 - 0.5 ** n_agree
        consistency = np.where(n_valid > 0, n_agree / np.maximum(n_valid, 1), 0) * (0.5 + 0.5 * margin)
        rel = support * consistency * (0.4 + 0.6 * align)
        hp = np.nonzero(is_hole)[0]
        gy, gx = pidx[0][hp] + y0, pidx[1][hp] + x0
        ok = anyv[hp] & (n_agree[hp] >= 1)
        conflict = anyv[hp] & (margin[hp] < 0.2) & (n_valid[hp] >= 3)       # disagreeing observations, no clear winner
        weak = ok & (rel[hp] < cfg.reject_below)                              # available is not the same as correct
        filled = ok & ~conflict & ~weak
        vals = np.clip(np.rint(fused[hp]), 0, 255).astype(np.uint8)
        out[gy[filled], gx[filled]] = vals[filled]
        kdom = np.argmax(Wa, 0)
        neff = sw ** 2 / np.maximum((Wa ** 2).sum(0), 1e-12)
        relh = rel[hp]
        static = self.geo is None or self.geo.shot_of(t) in self.geo.static_shots
        c = np.where(neff[hp] > 1.35, C.FUSED, C.DIRECT if static else C.WARPED)
        c = np.where(relh < cfg.medium, C.LOW_CONF, c)
        c = np.where(conflict | weak, C.UNRELIABLE, c)
        c = np.where(~anyv[hp], np.where(seen_rej[hp], C.UNRELIABLE, C.UNOBSERVED), c)
        cat[gy, gx] = c.astype(np.uint8)
        conf[gy, gx] = np.where(filled, relh, 0)
        ar = np.arange(N)
        src[gy[filled], gx[filled]] = ps[kdom, ar][hp][filled]
        wn = Wa / np.maximum(sw, 1e-12)
        k2 = np.argsort(-Wa, 0)[1] if Kp > 1 else kdom
        sec = filled & (wn[k2, ar][hp] > 0.05)
        src2[gy[sec], gx[sec]] = ps[k2, ar][hp][sec]
        w01[gy, gx, 0] = (np.clip(wn[kdom, ar][hp], 0, 1) * 255).astype(np.uint8)
        w01[gy, gx, 1] = (np.clip(wn[k2, ar][hp], 0, 1) * 255).astype(np.uint8)
        nobs[gy, gx] = np.clip(n_agree[hp], 0, 255).astype(np.uint8)
        sxy[gy[filled], gx[filled]] = pq[kdom, ar][hp][filled]
        info["recon_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        info["memory"] = {"never_observed": int((~anyv[hp]).sum()), "observed_once": int((n_valid[hp] == 1).sum()),
                          "agreeing_2plus": int((n_agree[hp] >= 2).sum()), "conflict": int(conflict.sum())}
        return FrameResult(out, cat, conf, src, src2, w01, nobs, sxy, info)

    def _fallback(self, t, res):
        mode = self.cfg.fallback
        if mode == "none":
            return res
        un = np.isin(res.cat, C.UNRESOLVED) & self.remove[t]
        if not un.any():
            return res
        if mode == "interpolate":
            known = ~un & ~self.exclude[t] | np.isin(res.cat, C.OBSERVED)
            vals = push_pull(res.out.astype(np.float32), known)
            res.out[un] = np.clip(vals[un], 0, 255).astype(np.uint8)
            res.cat[un] = C.INTERPOLATED
        elif mode == "lama":
            from .fallback import lama_fill
            res.out = lama_fill(res.out, un)
            res.cat[un] = C.GENERATED
        res.conf[un] = 0.0
        res.info["fallback_px"] = int(un.sum())
        return res


def bridge_gaps(T, remove, geo, shots, get, put, agree=18.0):
    """Temporal bridge (bidirectional propagation of results, one frame): a hidden pixel left unresolved at t, while the
    same background point was confidently recovered at BOTH t-1 and t+1 and the two recoveries agree once aligned into t,
    is filled with their mean. This removes one-frame holes that blink in and out. It is second-hand evidence, so it is
    always labelled RECOVERED · LOW RELIABILITY (never a confident category), and bridged pixels are never used to bridge
    others. get(t) -> (out, cat); put(t, out, cat, bridged_mask). Returns the number of bridged pixels."""
    confident = (C.DIRECT, C.WARPED, C.FUSED)
    shot_of = {t: (a, b) for a, b in shots for t in range(a, b)}
    static = set() if geo is None else {i for i, _ in enumerate(shots) if i in getattr(geo, "static_shots", ())}

    def Hmap(s, t):
        if geo is None:
            return IDENTITY
        si = next((i for i, (a, b) in enumerate(shots) if a <= t < b), None)
        if si in static:
            return IDENTITY
        if not (geo.chain_ok[s] and geo.chain_ok[t]):
            return None
        H = np.linalg.inv(geo.chain[t]) @ geo.chain[s]
        return H / H[2, 2]

    orig = {}
    def get0(t):                                       # categories as the evidence pass left them (no chaining)
        if t not in orig:
            orig[t] = get(t)
        return orig[t]

    total = 0
    for t in range(1, T - 1):
        if not remove[t].any() or shot_of.get(t - 1) != shot_of.get(t) or shot_of.get(t + 1) != shot_of.get(t):
            continue
        out, cat = get0(t)
        un = np.isin(cat, C.UNRESOLVED) & remove[t]
        if not un.any():
            continue
        h, w = cat.shape
        cols, oks = [], []
        for n in (t - 1, t + 1):
            H = Hmap(n, t)
            if H is None:
                break
            on, cn = get0(n)
            good = np.isin(cn, confident).astype(np.uint8)
            if H is IDENTITY:
                col, ok = on.astype(np.float32), good.astype(bool)
            else:
                col = cv2.warpPerspective(on, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
                ok = cv2.warpPerspective(good, H, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                ok &= cv2.erode(cv2.warpPerspective(np.ones((h, w), np.uint8), H, (w, h), flags=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)).astype(bool)
            cols.append(col); oks.append(ok)
        if len(cols) < 2:
            continue
        fill = un & oks[0] & oks[1] & (np.abs(cols[0] - cols[1]).max(2) < agree)
        if not fill.any():
            continue
        out = out.copy(); cat = cat.copy()
        out[fill] = np.clip(np.rint((cols[0][fill] + cols[1][fill]) / 2), 0, 255).astype(np.uint8)
        cat[fill] = C.LOW_CONF
        put(t, out, cat, fill)
        total += int(fill.sum())
    return total
