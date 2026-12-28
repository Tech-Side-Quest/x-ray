"""Temporal evidence-based background reconstruction.

For every target frame, missing (removed) pixels are searched for in earlier and later frames of the same shot.
Each candidate source frame is registered to the target (identity for static shots, validated homography otherwise,
optionally refined by a local flow field that is estimated on the visible background around the hole and
interpolated into it). A source pixel is usable only if it was not covered by any excluded object in its own
frame. Candidates are photometrically matched to the target, scored, checked for agreement with each other and
fused. Every output pixel gets a provenance record and an (uncalibrated, interpretable) reliability score.

Baselines in the same interface: naive temporal median, mask-aware temporal median, global-homography nearest.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import config as C
from .fill import push_pull
from .geometry import IDENTITY, Geometry


@dataclass
class ReconConfig:
    method: str = "xray"            # xray | nearest | masked_median | naive_median
    max_sources: int = 14           # registered frames used per target (adaptive search stops earlier when covered)
    min_sources: int = 6
    target_support: int = 3         # stop searching when every hole pixel has this many usable observations
    window: int = 0                 # max |s - t| in frames (0 = whole shot)
    flow_refine: bool = True        # local alignment on top of the homography (moving cameras)
    consensus: bool = True          # reject observations that disagree with the robust consensus
    photometric: bool = True        # per-source gain matching on the ring around the hole
    seam: bool = True               # diffuse the boundary offset into the hole (membrane-style seam correction)
    agree_tau: float = 22.0         # colour distance (0-255) for an observation to agree with the consensus
    reject_err: float = 28.0        # ring error above which a source is rejected outright
    low_conf: float = 0.45          # below: LOW_CONF (still filled)
    reject_below: float = 0.18      # below: UNRELIABLE (left unresolved)
    ring: int = 12
    layers: int = 3                 # max planes per frame pair (piecewise-planar alignment); 1 = single homography
    flow_skip_err: float = 4.0     # homography ring error (0-255) below which flow refinement is skipped
    diversity: int = -1           # retrieval spacing in frames; -1 = auto (shot length / 12, 2..12), 0 = off
    edge_px: float = 4.0            # observations closer than this to their own frame's exclusion edge are down-weighted
    fallback: str = "none"          # none | interpolate | lama   (unresolved pixels only, labelled separately)

    def dict(self):
        return asdict(self)


@dataclass
class FrameResult:
    out: np.ndarray
    cat: np.ndarray                 # uint8 category per pixel
    conf: np.ndarray                # float32 reliability (0..1), nan outside the removal region
    src: np.ndarray                 # int16 dominant source frame (-1 none)
    src2: np.ndarray                # int16 second source (-1 none)
    w01: np.ndarray                 # uint8 x2 weights of the two leading sources (0..255)
    nobs: np.ndarray                # uint8 number of agreeing observations
    sxy: np.ndarray                 # float32 (H,W,2) dominant source pixel coordinate (nan where none)
    info: dict = field(default_factory=dict)
    trace: list | None = None


def _roi(mask, pad, h, w):
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    return y0, y1, x0, x1


def _sharp(gray, m):
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap[m].var()) if m.sum() > 50 else float("nan")


def _weighted_median(vals, w):
    """vals (K,N,3), w (K,N) >= 0 -> (N,3) per-channel weighted median."""
    K, N, Cc = vals.shape
    out = np.empty((N, Cc), np.float32)
    tot = w.sum(0) + 1e-9
    for c in range(Cc):
        order = np.argsort(vals[:, :, c], axis=0)
        sv = np.take_along_axis(vals[:, :, c], order, 0)
        sw = np.take_along_axis(w, order, 0)
        cum = np.cumsum(sw, 0)
        idx = np.argmax(cum >= 0.5 * tot[None], axis=0)
        out[:, c] = sv[idx, np.arange(N)]
    return out


def _weighted_mode(vals, w, tau, near=None, chunk=16384):
    """Robust consensus that tolerates > 50 % outliers when outliers disagree with each other.

    support_i = total weight of candidates within `tau` of candidate i; the best-supported candidate is the centre,
    refined to the weighted mean of its agreeing set. Z-buffer rule: `near` marks candidates warped by a plane that
    moves significantly faster than the dominant plane (nearer). A self-consistent near cluster (support from at
    least two candidates) occludes whatever is behind it, so it wins over a larger far cluster.
    """
    K, N, _ = vals.shape
    out = np.empty((N, 3), np.float32)
    margin = np.ones(N, np.float32)
    nz = near if near is not None and near.any() else None
    for a in range(0, N, chunk):
        v = vals[:, a:a + chunk]
        ww = w[:, a:a + chunk]
        close = (np.abs(v[:, None] - v[None, :]).max(-1) < tau)         # (K,K,n)
        sup = (close * ww[None, :, :]).sum(1) * (ww > 0)                 # (K,n)
        if nz is not None:
            cnt_near = (close & nz[None, :, None] & (ww[None] > 0)).sum(1)  # agreeing near candidates
            elig = nz[:, None] & (cnt_near >= 2) & (ww > 0)
            sup = sup + elig * 1e3
        best = np.argmax(sup, 0)
        idx = np.arange(v.shape[1])
        c = v[best, idx]
        ag = (np.abs(v - c[None]).max(-1) < tau) & (ww > 0)
        raw = (close * ww[None, :, :]).sum(1) * (ww > 0)
        best_sup = raw[best, idx]
        comp = np.where(ag, 0, raw).max(0)                                # strongest competing (disagreeing) cluster
        margin[a:a + chunk] = np.clip((best_sup - comp) / np.maximum(best_sup, 1e-9), 0, 1)
        wa = ww * ag
        out[a:a + chunk] = np.where(wa.sum(0)[:, None] > 0, (wa[..., None] * v).sum(0) / np.maximum(wa.sum(0)[:, None], 1e-9), c)
    return out, margin


class Reconstructor:
    def __init__(self, frames, remove, exclude, shots, geo: Geometry | None, cfg: ReconConfig, fps: float = 30.0):
        self.frames, self.remove, self.exclude = frames, remove, exclude
        self.shots, self.geo, self.cfg, self.fps = shots, geo, cfg, fps
        self.T = len(frames)
        self.h, self.w = frames[0].shape[:2]
        self._plates: dict = {}
        self._gray = {}

    def gray(self, t):
        if t not in self._gray:
            if len(self._gray) > 64:
                self._gray.pop(next(iter(self._gray)))
            self._gray[t] = cv2.cvtColor(self.frames[t], cv2.COLOR_BGR2GRAY)
        return self._gray[t]

    def shot(self, t):
        for a, b in self.shots:
            if a <= t < b:
                return a, b
        return 0, self.T

    # ---------------------------------------------------------------------------------------------- baselines
    def _plate(self, t, masked):
        a, b = self.shot(t)
        key = (a, b, masked)
        if key not in self._plates:
            stack = np.stack(self.frames[a:b]).astype(np.float32)
            if masked:
                ex = np.stack(self.exclude[a:b])
                stack[ex] = np.nan
                with np.errstate(all="ignore"):
                    plate = np.nanmedian(stack, axis=0)
                cnt = (~ex).sum(0)
            else:
                plate = np.median(stack, axis=0)
                cnt = np.full((self.h, self.w), b - a)
            self._plates[key] = (plate, cnt)
        return self._plates[key]

    def _baseline_median(self, t, masked):
        hole = self.remove[t]
        out = self.frames[t].copy()
        cat = np.zeros((self.h, self.w), np.uint8)
        plate, cnt = self._plate(t, masked)
        ok = hole & (cnt > 0) & np.isfinite(plate[..., 0])
        out[ok] = np.clip(plate[ok], 0, 255).astype(np.uint8)
        cat[ok] = C.FUSED
        cat[hole & ~ok] = C.UNOBSERVED
        conf = np.full((self.h, self.w), np.nan, np.float32)
        neg = np.full((self.h, self.w), -1, np.int16)
        return FrameResult(out, cat, conf, neg, neg.copy(), np.zeros((self.h, self.w, 2), np.uint8),
                           np.zeros((self.h, self.w), np.uint8), np.full((self.h, self.w, 2), np.nan, np.float32),
                           {"method": "masked_median" if masked else "naive_median"})

    # ---------------------------------------------------------------------------------------------- candidates
    def _order(self, t):
        a, b = self.shot(t)
        win = self.cfg.window or 10 ** 9
        back = [s for s in range(t - 1, a - 1, -1) if t - s <= win]
        fwd = [s for s in range(t + 1, b) if s - t <= win]
        return back, fwd

    def _retrieve(self, t, hole, skip=(), strict=False):
        """Evidence-driven candidate retrieval: which frames would reveal the hidden background of frame t?

        Every frame of the shot is scored with a cheap low-resolution visibility test (its exclusion mask warped into
        the target with the chained homography), then sources are chosen greedily to cover every hole pixel
        `target_support` times, nearest frames first on ties. Frames without a chain estimate are appended after.
        """
        cfg = self.cfg
        a, b = self.shot(t)
        win = cfg.window or 10 ** 9
        cands = [s for s in range(a, b) if s != t and abs(s - t) <= win and s not in skip]
        if not cands:
            return [], []
        f = 0.25
        h, w = self.h, self.w
        lw, lh = max(8, int(w * f)), max(8, int(h * f))
        hl = cv2.resize(hole.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_AREA) > 0
        S = np.diag([f, f, 1.0])
        geo = self.geo
        static = geo is None or geo.shot_of(t) in geo.static_shots
        if not static and not geo.chain_ok[t]:
            return [], sorted(cands, key=lambda s: abs(s - t))
        vis, ok_c, rest = [], [], []
        hi = np.nonzero(hl)
        for s in cands:
            if not static and not geo.chain_ok[s]:
                rest.append(s)
                continue
            src_ok = cv2.resize((~self.exclude[s]).astype(np.uint8) * 255, (lw, lh), interpolation=cv2.INTER_AREA)
            if static:
                v = src_ok >= 250
            else:
                H = S @ (np.linalg.inv(geo.chain[t]) @ geo.chain[s]) @ np.linalg.inv(S)
                v = cv2.warpPerspective(src_ok, H, (lw, lh), flags=cv2.INTER_LINEAR, borderValue=0) >= 250
            vis.append(v[hi])
            ok_c.append(s)
        if not ok_c:
            return [], sorted(rest, key=lambda s: abs(s - t))
        V = np.stack(vis)
        cnt = np.zeros(V.shape[1], np.int32)
        order, used = [], np.zeros(len(ok_c), bool)
        prox = np.array([1.0 / (1.0 + abs(s - t) / 30.0) for s in ok_c])
        # temporal diversity: frames right next to an already chosen source mostly repeat its transient content
        # (an unselected passer-by, a slow walker), so they lose most of their proximity bonus; consensus then votes
        # over observations that are actually independent.
        gap = cfg.diversity if cfg.diversity >= 0 else int(np.clip((b - a) // 12, 2, 12))
        sarr = np.array(ok_c)
        div = np.ones(len(ok_c))
        while len(order) < cfg.max_sources * 2:
            need = (cfg.target_support - cnt) > 0
            wgt = np.where(cnt == 0, 2.0, 1.0) * need
            gain = (V * wgt[None]).sum(1).astype(np.float32)
            if gain[~used].max(initial=0) <= 0:
                if strict or len(order) >= cfg.min_sources:
                    break
                gain = np.zeros_like(gain)
            score = gain + 0.05 * max(1, V.shape[1]) * prox * div
            score[used] = -1
            k = int(np.argmax(score))
            if score[k] < 0:
                break
            used[k] = True
            order.append(ok_c[k])
            cnt += V[k]
            if gap > 0:
                div[np.abs(sarr - ok_c[k]) <= gap] *= 0.25
        return order, sorted(rest, key=lambda s: abs(s - t))

    def _warp_source(self, s, t, roi, pair, refine, hole_roi, known_t):
        """Return warped colour, validity, source coordinates and alignment stats inside the ROI."""
        y0, y1, x0, x1 = roi
        rh, rw = y1 - y0, x1 - x0
        stats = {"s": s, "method": pair.method, "inliers": pair.inliers, "rms": None if not np.isfinite(pair.rms) else round(pair.rms, 3)}
        src_valid_full = (~self.exclude[s]).astype(np.uint8) * 255
        if pair.method == "identity":
            col = self.frames[s][y0:y1, x0:x1].astype(np.float32)
            valid = src_valid_full[y0:y1, x0:x1] > 0
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            sxy = np.stack([xx, yy], -1)
            stats["refined"] = False
            return col, valid, sxy, stats, False
        Hinv = np.linalg.inv(pair.H)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

        def sample(fx, fy):
            pts = np.stack([fx, fy], -1).reshape(-1, 1, 2)
            q = cv2.perspectiveTransform(pts, Hinv).reshape(rh, rw, 2)
            mx, my = q[..., 0].astype(np.float32), q[..., 1].astype(np.float32)
            col = cv2.remap(self.frames[s], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
            v = cv2.remap(src_valid_full, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= 250
            return col, v, q

        col, valid, q = sample(xx, yy)
        refined = False
        if refine:
            # only pay for local alignment when the homography leaves a visible residual on the known ring
            ring0 = known_t & valid
            if ring0.sum() > 100:
                e0 = float(np.median(np.abs(col[ring0] - self.frames[t][y0:y1, x0:x1][ring0])))
                stats["h_ring_err"] = round(e0, 2)
                if e0 < self.cfg.flow_skip_err:
                    refine = False
        if refine:
            tg = np.ascontiguousarray(self.gray(t)[y0:y1, x0:x1])
            wg = cv2.cvtColor(np.clip(col, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            est = known_t & valid
            if est.sum() > 400:
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
                f = dis.calc(tg, wg, None)                                   # tg(x) ~ wg(x + f(x))
                k = cv2.erode(est.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                if k.sum() > 200:
                    f_med = np.median(f[k], axis=0)
                    f = push_pull(f, k)
                    f = cv2.GaussianBlur(f, (0, 0), 2.0)
                    col2, valid2, q2 = sample(xx + f[..., 0], yy + f[..., 1])
                    ring = known_t & valid & valid2
                    if ring.sum() > 100:
                        e1 = float(np.median(np.abs(col[ring] - self.frames[t][y0:y1, x0:x1][ring])))
                        e2 = float(np.median(np.abs(col2[ring] - self.frames[t][y0:y1, x0:x1][ring])))
                        stats["flow_err_before"], stats["flow_err_after"] = round(e1, 2), round(e2, 2)
                        if e2 < 0.92 * e1:                                   # keep only if it measurably helps
                            col, valid, q, refined = col2, valid2, q2, True
                            stats["flow_median_px"] = [round(float(v), 2) for v in f_med]
        stats["refined"] = refined
        return col, valid, q, stats, True

    # ---------------------------------------------------------------------------------------------- xray
    def frame(self, t, trace=False) -> FrameResult:
        cfg = self.cfg
        if cfg.method in ("naive_median", "masked_median"):
            return self._baseline_median(t, cfg.method == "masked_median")
        h, w = self.h, self.w
        target = self.frames[t]
        hole = self.remove[t]
        out = target.copy()
        cat = np.zeros((h, w), np.uint8)
        conf = np.full((h, w), np.nan, np.float32)
        src = np.full((h, w), -1, np.int16)
        src2 = np.full((h, w), -1, np.int16)
        w01 = np.zeros((h, w, 2), np.uint8)
        nobs = np.zeros((h, w), np.uint8)
        sxy = np.full((h, w, 2), np.nan, np.float32)
        info = {"t": t, "method": cfg.method, "hole_px": int(hole.sum()), "sources": []}
        if not hole.any():
            return FrameResult(out, cat, conf, src, src2, w01, nobs, sxy, info)
        t0 = time.perf_counter()
        roi = _roi(hole, cfg.ring + 8, h, w)
        y0, y1, x0, x1 = roi
        hole_r = hole[y0:y1, x0:x1]
        ex_t = self.exclude[t][y0:y1, x0:x1]
        known_t = ~ex_t & ~hole_r
        ring_r = cv2.dilate(hole_r.astype(np.uint8), np.ones((2 * cfg.ring + 1,) * 2, np.uint8)).astype(bool) & known_t
        P = hole_r | ring_r                                      # pixels we estimate: hole + ring (ring for seams)
        pidx = np.nonzero(P)
        is_hole = hole_r[pidx]
        tgt_P = target[y0:y1, x0:x1][pidx].astype(np.float32)
        N = len(pidx[0])
        tg_sharp = _sharp(self.gray(t)[y0:y1, x0:x1], known_t)
        cols, scores, valids, srcs, coords, methods, depth_rank, relcs = [], [], [], [], [], [], [], []
        support = np.zeros(N, np.int32)
        order, rest = self._retrieve(t, hole)
        queue_ = order + rest
        info["retrieval"] = {"planned": order[:40], "unregistered": len(rest)}
        tried, n_fail, n_rej, turn = 0, 0, 0, 0
        traces = [] if trace else None
        a_s, b_s = self.shot(t)
        n_src_used = 0
        tried_set, replans = set(), 0
        while n_src_used < cfg.max_sources and tried < 3 * cfg.max_sources:
            if turn >= len(queue_):
                # planned sources exhausted (some may have been rejected or failed alignment): plan again for the
                # hole pixels that still have no observation, skipping every frame already tried
                need = is_hole & (support == 0)
                if cfg.method != "xray" or replans >= 2 or not need.any():
                    break
                un = np.zeros((h, w), bool)
                un[pidx[0][need] + y0, pidx[1][need] + x0] = True
                o2, _ = self._retrieve(t, un, skip=tried_set | {t}, strict=True)
                replans += 1
                extra = [x for x in o2 if x not in tried_set]
                if not extra:
                    break
                queue_ = queue_ + extra
                info["retrieval"]["replanned"] = info["retrieval"].get("replanned", 0) + len(extra)
                continue
            s = queue_[turn]
            turn += 1
            if s in tried_set:
                continue
            tried_set.add(s)
            tried += 1
            if self.geo is None:
                from .geometry import PairResult
                plist = [PairResult(IDENTITY.copy(), True, method="identity", rms=0.0)]
            elif cfg.layers > 1 and cfg.method == "xray":
                plist = self.geo.layers(s, t, cfg.layers) or [self.geo.pair(s, t)]
            else:
                plist = [self.geo.pair(s, t)]
            if not plist[0].ok:
                n_fail += 1
                info["sources"].append({"s": s, "dt": s - t, "status": "alignment failed", "reason": plist[0].reason})
                continue
            multi = len(plist) > 1
            src_valid_any = np.zeros(N, bool)
            any_used = False
            new_cov = 0
            for li, pair in enumerate(plist):
                rec = {"s": s, "dt": s - t, "layer": li, "layers": len(plist)}
                refine = cfg.flow_refine and cfg.method == "xray" and not multi
                col, valid, coord, st, warped = self._warp_source(s, t, roi, pair, refine, hole_r, known_t)
                rec.update(st)
                colP, validP, coordP = col[pidx], valid[pidx], coord[pidx]
                rmask = validP & ~is_hole
                if multi and rmask.sum() > 60:
                    # a plane only explains part of the ring: judge it on the part it explains
                    e = np.abs(colP[rmask] - tgt_P[rmask]).max(1)
                    sub = np.zeros_like(rmask)
                    sub[np.nonzero(rmask)[0][e <= np.quantile(e, 0.4)]] = True
                    rmask = sub
                gain = np.ones(3, np.float32)
                if cfg.photometric and cfg.method == "xray" and rmask.sum() > 60:
                    mt = np.median(tgt_P[rmask], 0)
                    ms = np.median(colP[rmask], 0)
                    gain = np.clip((mt + 4) / (ms + 4), 0.7, 1.45).astype(np.float32)
                    colP = colP * gain
                ring_err = float(np.median(np.abs(colP[rmask] - tgt_P[rmask]))) if rmask.sum() > 30 else float("nan")
                rec["gain"] = [round(float(g), 3) for g in gain]
                rec["ring_err"] = None if math.isnan(ring_err) else round(ring_err, 2)
                if cfg.method == "xray" and not math.isnan(ring_err) and ring_err > cfg.reject_err:
                    n_rej += 1
                    rec["status"] = "rejected: background around the hole does not match"
                    info["sources"].append(rec)
                    continue
                s_align = 0.55 if math.isnan(ring_err) else math.exp(-ring_err / 14.0)
                if li > 0:
                    s_align *= 0.9                                # secondary planes start slightly less trusted
                w_time = 1.0 / (1.0 + abs(s - t) / 45.0)
                sh = _sharp(self.gray(s)[y0:y1, x0:x1], ~self.exclude[s][y0:y1, x0:x1])
                w_sharp = float(np.clip(sh / tg_sharp, 0.35, 1.0)) if (tg_sharp and not math.isnan(sh) and not math.isnan(tg_sharp) and tg_sharp > 0) else 1.0
                dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)[pidx]
                w_edge = np.clip(dist / cfg.edge_px, 0.25, 1.0)
                score = (s_align * w_time * w_sharp) * w_edge * validP     # fusion weight (prefers nearer frames)
                relc_k = (s_align * w_sharp) * w_edge * validP            # reliability: no temporal-distance penalty
                new_cov = max(new_cov, int(((support == 0) & validP & is_hole).sum()))
                src_valid_any |= validP
                rec.update(status="used", s_align=round(s_align, 3), w_time=round(w_time, 3), w_sharp=round(w_sharp, 3),
                           usable_hole_px=int((validP & is_hole).sum()), disp=round(getattr(pair, "disp", 0.0), 2))
                info["sources"].append(rec)
                cols.append(colP.astype(np.float32))
                scores.append(score.astype(np.float32))
                relcs.append(relc_k.astype(np.float32))
                valids.append(validP)
                srcs.append(s)
                coords.append(coordP.astype(np.float32))
                mname = pair.method if not (pair.method != "identity" and rec.get("refined")) else pair.method + "+flow"
                methods.append(mname)
                depth_rank.append(getattr(pair, "disp", 0.0))
                any_used = True
                if trace:
                    traces.append({"s": s, "layer": li, "col": col, "valid": valid, "new": new_cov})
            if not any_used:
                continue
            n_src_used += 1
            support += src_valid_any
            if n_src_used >= cfg.min_sources and support[is_hole].min(initial=10 ** 6) >= cfg.target_support:
                break
            if cfg.method == "nearest" and support[is_hole].min(initial=10 ** 6) >= 1:
                break
        info.update(tried=tried, used=n_src_used, candidates=len(cols), alignment_failed=n_fail, rejected=n_rej)
        K = len(cols)
        if K == 0:
            cat[hole] = C.UNOBSERVED if n_fail == 0 else C.UNRELIABLE
            info["unresolved_reason"] = "no usable source frame"
            res = FrameResult(out, cat, conf, src, src2, w01, nobs, sxy, info, traces)
            return self._fallback(t, res)
        V = np.stack(valids)                                     # (K,N)
        Cv = np.stack(cols)                                      # (K,N,3)
        S = np.stack(scores)                                     # (K,N)
        anyv = V.any(0)
        if cfg.method == "nearest":
            # global-alignment baseline: nearest-in-time valid frame, no consensus, no photometric match
            order = np.argsort([abs(s - t) for s in srcs])
            pick = np.full(N, -1, np.int64)
            for k in order[::-1]:
                pick[V[k]] = k
            k_idx = np.where(pick >= 0, pick, 0)
            fused = Cv[k_idx, np.arange(N)]
            wn = np.zeros((K, N), np.float32)
            wn[k_idx, np.arange(N)] = 1.0
            rel = np.where(anyv, np.nan, 0).astype(np.float32)
            agree = V.copy()
        else:
            if cfg.consensus:
                rate = np.array(depth_rank, np.float32) / np.maximum(1, np.abs(np.array(srcs) - t))
                lay = np.array([m.startswith("layer") for m in methods])
                near = None
                if lay.any():
                    # planes are ordered by how fast they move per frame; the slowest is the farthest
                    base_rate = float(np.percentile(rate, 15))
                    near = rate > 1.5 * max(base_rate, 0.5)
                    info["near_candidates"] = int(near.sum())
                center, margin = _weighted_mode(Cv, S * V + 1e-6 * V, cfg.agree_tau, near)
                dist = np.abs(Cv - center[None]).max(2)
                agree = V & (dist < cfg.agree_tau)
            else:
                agree = V.copy()
                margin = np.ones(N, np.float32)
            # spatially coherent soft selection: smooth each source's score over the ROI before picking
            Wk = np.zeros((K, N), np.float32)
            for k in range(K):
                m = np.zeros(P.shape, np.float32)
                m[pidx] = S[k] * agree[k]
                m = cv2.boxFilter(m, -1, (9, 9))
                Wk[k] = m[pidx] * agree[k]
            none_agree = anyv & ~agree.any(0)
            if none_agree.any():                                 # ambiguous: fall back to the best single observation
                kbest = np.argmax(S * V, 0)
                Wk[kbest[none_agree], np.nonzero(none_agree)[0]] = 1.0
            Wg = Wk ** 4
            wn = Wg / np.maximum(Wg.sum(0, keepdims=True), 1e-12)
            fused = (wn[..., None] * Cv).sum(0)
            n_agree = agree.sum(0)
            n_valid = V.sum(0)
            ratio = np.where(n_valid > 0, n_agree / np.maximum(n_valid, 1), 0)
            kdom = np.argmax(wn, 0)
            sdom = np.stack(relcs)[kdom, np.arange(N)]
            rel = sdom * (0.5 + 0.5 * ratio) * (1 - 0.4 ** np.maximum(n_agree, 1)) * (0.5 + 0.5 * margin)
            rel = np.where(none_agree, rel * 0.3, rel)
            rel = np.where(anyv, rel, 0).astype(np.float32)
        # seam correction: diffuse (target - estimate) offsets from the ring into the hole
        if cfg.seam and cfg.method == "xray":
            ring_known = ~is_hole & anyv
            if ring_known.sum() > 30:
                off = np.zeros(P.shape + (3,), np.float32)
                kn = np.zeros(P.shape, bool)
                off[pidx[0][ring_known], pidx[1][ring_known]] = tgt_P[ring_known] - fused[ring_known]
                kn[pidx[0][ring_known], pidx[1][ring_known]] = True
                off = push_pull(off, kn)
                off = np.clip(off, -30, 30)
                fused = fused + off[pidx]
                info["seam_offset_mean"] = round(float(np.abs(off[hole_r]).mean()), 2)
        # write results for hole pixels
        hp = np.nonzero(is_hole)[0]
        gy, gx = pidx[0][hp] + y0, pidx[1][hp] + x0
        kdom = np.argmax(wn, 0)
        order2 = np.argsort(-wn, 0)
        k2 = order2[1] if K > 1 else np.full(N, -1)
        srcs_arr = np.array(srcs, np.int16)
        ok = anyv[hp]
        relh = rel[hp]
        filled = ok & ((relh >= cfg.reject_below) | np.isnan(relh))
        vals = np.clip(np.rint(fused[hp]), 0, 255).astype(np.uint8)
        out[gy[filled], gx[filled]] = vals[filled]
        neff = 1.0 / np.maximum((wn[:, hp] ** 2).sum(0), 1e-9)
        dom_method = np.array(methods)[kdom[hp]]
        single_cat = np.where(dom_method == "identity", C.DIRECT, C.WARPED)
        c = np.where(neff > 1.35, C.FUSED, single_cat).astype(np.uint8)
        c = np.where(~np.isnan(relh) & (relh < cfg.low_conf), C.LOW_CONF, c)
        c = np.where(ok & ~filled, C.UNRELIABLE, c)
        c = np.where(~ok, C.UNOBSERVED if n_fail == 0 else C.UNRELIABLE, c)
        cat[gy, gx] = c
        conf[gy, gx] = np.where(ok, relh, 0)
        src[gy[ok], gx[ok]] = srcs_arr[kdom[hp][ok]]
        if K > 1:
            sec = ok & (wn[k2[hp], hp] > 0.05)
            src2[gy[sec], gx[sec]] = srcs_arr[k2[hp][sec]]
            w01[gy, gx, 1] = (np.clip(wn[k2[hp], hp], 0, 1) * 255).astype(np.uint8)
        w01[gy, gx, 0] = (np.clip(wn[kdom[hp], hp], 0, 1) * 255).astype(np.uint8)
        nobs[gy, gx] = np.clip(agree[:, hp].sum(0), 0, 255).astype(np.uint8)
        co = np.stack(coords)                                     # (K,N,2)
        sxy[gy[ok], gx[ok]] = co[kdom[hp][ok], hp[ok]]
        info["recon_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        res = FrameResult(out, cat, conf, src, src2, w01, nobs, sxy, info, traces)
        if trace:
            res.info["trace_meta"] = {"roi": roi, "srcs": srcs, "kdom": [int(srcs[k]) for k in np.unique(kdom[hp][ok])] if ok.any() else []}
            res.info["_dom"] = (gy, gx, srcs_arr[kdom[hp]], ok)
        return self._fallback(t, res)

    # ---------------------------------------------------------------------------------------------- fallback
    def _fallback(self, t, res: FrameResult) -> FrameResult:
        mode = self.cfg.fallback
        if mode == "none":
            return res
        un = np.isin(res.cat, C.UNRESOLVED) & self.remove[t]
        if not un.any():
            return res
        if mode == "interpolate":
            known = ~un & ~self.exclude[t] | (np.isin(res.cat, C.OBSERVED))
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
