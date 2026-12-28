"""Background geometry: features, validated homographies, scene cuts and shot classification.

Correspondences are only taken from pixels that are NOT excluded (removal objects, protected subjects and any
other detected people are masked out before feature detection). Every estimated transform is validated; a failed
estimate is recorded as failed, never replaced by a made-up transform.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

IDENTITY = np.eye(3)


@dataclass
class PairResult:
    H: np.ndarray | None           # maps source pixel coords -> target pixel coords
    ok: bool
    inliers: int = 0
    matches: int = 0
    rms: float = float("inf")
    reason: str = ""
    method: str = "direct"         # direct | chain | identity
    pts_s: np.ndarray | None = None
    pts_t: np.ndarray | None = None
    inlier_mask: np.ndarray | None = None
    disp: float = 0.0


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def corner_disp(H, w, h):
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    d = cv2.perspectiveTransform(c, H).reshape(-1, 2) - c.reshape(-1, 2)
    return float(np.abs(d).max())


def sane(H, w, h):
    """Reject degenerate / implausible homographies (flips, extreme scale or perspective)."""
    if H is None or not np.all(np.isfinite(H)):
        return False, "non-finite"
    Hn = H / H[2, 2]
    A = Hn[:2, :2]
    det = float(np.linalg.det(A))
    if not 0.4 < det < 2.5:
        return False, f"scale {det:.2f}"
    if abs(Hn[2, 0]) * w > 0.6 or abs(Hn[2, 1]) * h > 0.6:
        return False, "perspective"
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(c, Hn).reshape(-1, 2)
    if not cv2.isContourConvex(q.astype(np.float32)):
        return False, "non-convex"
    return True, ""


class Geometry:
    """Lazy, cached pairwise background registration for one clip."""

    def __init__(self, frames, exclude, shots=None, n_features=2500, ratio=0.78, min_inliers=24, max_rms=2.5):
        self.frames = frames
        self.exclude = exclude
        self.T = len(frames)
        self.h, self.w = frames[0].shape[:2]
        self.shots = shots or [(0, self.T)]
        self.sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.02)
        self.ratio, self.min_inliers, self.max_rms = ratio, min_inliers, max_rms
        self._feat: dict[int, tuple] = {}
        self._pair: dict[tuple, PairResult] = {}
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.static_shots: set[int] = set()
        self.chain: list[np.ndarray | None] = [None] * self.T     # frame t -> shot reference frame
        self.chain_ok = [False] * self.T
        self.stats: dict = {}

    def shot_of(self, t):
        for i, (a, b) in enumerate(self.shots):
            if a <= t < b:
                return i
        return -1

    def features(self, t):
        if t not in self._feat:
            m = None
            if self.exclude is not None:
                ex = cv2.dilate(self.exclude[t].astype(np.uint8), np.ones((9, 9), np.uint8))
                m = (ex == 0).astype(np.uint8) * 255
                b = 6
                m[:b], m[-b:], m[:, :b], m[:, -b:] = 0, 0, 0, 0
            kp, des = self.sift.detectAndCompute(_gray(self.frames[t]), m)
            pts = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
            self._feat[t] = (pts, des)
        return self._feat[t]

    def match(self, s, t):
        """Ratio-test matches s -> t, cached (small LRU; the direct homography and the rigid-match check share them)."""
        if s > t:                                  # canonical direction: the ratio test is asymmetric, so matching
            b, a = self.match(t, s)                # t->s is not the reverse of s->t; results must not depend on call order
            return a, b
        mc = self.__dict__.setdefault("_match_cache", {})
        if (s, t) in mc:
            return mc[(s, t)]
        r = self._match(s, t)
        mc[(s, t)] = r
        if len(mc) > 3000:
            mc.pop(next(iter(mc)))
        return r

    def _match(self, s, t):
        ps, ds = self.features(s)
        pt, dt = self.features(t)
        if ds is None or dt is None or len(ps) < 8 or len(pt) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        knn = self.matcher.knnMatch(ds, dt, k=2)
        good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < self.ratio * n.distance]
        a = np.array([ps[m.queryIdx] for m in good], np.float32).reshape(-1, 2)
        b = np.array([pt[m.trainIdx] for m in good], np.float32).reshape(-1, 2)
        return a, b

    def direct(self, s, t) -> PairResult:
        key = (s, t)
        if key in self._pair:
            return self._pair[key]
        if s > t:                                  # fitted once, in the canonical direction (order-independent)
            r = self.direct(t, s)
            if r.ok:
                res = PairResult(np.linalg.inv(r.H), True, r.inliers, r.matches, r.rms, "", r.method)
            else:
                res = PairResult(None, False, r.inliers, r.matches, reason=r.reason)
            self._pair[key] = res
            return res
        a, b = self.match(s, t)
        cv2.setRNGSeed(1000003 * s + t)            # RANSAC sampling must not depend on earlier calls
        res = PairResult(None, False, 0, len(a), reason="too few matches")
        if len(a) >= self.min_inliers:
            H, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.0, maxIters=4000, confidence=0.999)
            if H is not None:
                inl = inl.ravel().astype(bool)
                proj = cv2.perspectiveTransform(a[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
                rms = float(np.sqrt(np.mean(np.sum((proj - b[inl]) ** 2, 1)))) if inl.any() else float("inf")
                ok, why = sane(H, self.w, self.h)
                n_in = int(inl.sum())
                if ok and n_in < self.min_inliers:
                    ok, why = False, f"{n_in} inliers"
                if ok and n_in / max(1, len(a)) < 0.25:
                    ok, why = False, f"inlier ratio {n_in / len(a):.2f}"
                if ok and rms > self.max_rms:
                    ok, why = False, f"rms {rms:.2f}px"
                res = PairResult(H / H[2, 2], ok, n_in, len(a), rms, why, "direct", a, b, inl)
            else:
                res.reason = "RANSAC failed"
        self._pair[key] = res
        return res

    # ------------------------------------------------------------------------------------------ chain
    def build_chain(self, say=lambda **k: None):
        """Consecutive registration inside each shot; composes frame->reference transforms (reference = shot middle)."""
        nxt: list[PairResult | None] = [None] * self.T
        for si, (a, b) in enumerate(self.shots):
            for t in range(a, b - 1):
                nxt[t] = self.direct(t, t + 1)
                if (t - a) % 10 == 0:
                    say(stage="geometry", done=t + 1, total=self.T)
            r = (a + b) // 2
            self.chain[r], self.chain_ok[r] = IDENTITY.copy(), True
            for t in range(r - 1, a - 1, -1):           # t -> t+1 -> ... -> r
                p = nxt[t]
                if p is not None and p.ok and self.chain_ok[t + 1]:
                    self.chain[t] = self.chain[t + 1] @ p.H
                    self.chain_ok[t] = True
                else:
                    break
            for t in range(r + 1, b):                   # t -> t-1 -> ... -> r
                p = nxt[t - 1]
                if p is not None and p.ok and self.chain_ok[t - 1]:
                    self.chain[t] = self.chain[t - 1] @ np.linalg.inv(p.H)
                    self.chain_ok[t] = True
                else:
                    break
            disp = [corner_disp(self.chain[t], self.w, self.h) for t in range(a, b) if self.chain_ok[t]]
            pair_disp = [corner_disp(nxt[t].H, self.w, self.h) for t in range(a, b - 1) if nxt[t] is not None and nxt[t].ok]
            # a static shot: every consecutive transform is (sub-)pixel and the accumulated motion stays tiny
            if disp and all(self.chain_ok[a:b]) and max(disp) < 1.0 and (not pair_disp or max(pair_disp) < 0.6):
                self.static_shots.add(si)
        self.next = nxt
        return self

    def layers(self, s, t, max_layers=3) -> list[PairResult]:
        """Piecewise-planar alignment: the dominant homography plus further planes found by sequential RANSAC on
        the matches the previous planes did not explain. Extra planes must be well supported and genuinely
        different from the planes already found; otherwise only the dominant plane is returned."""
        key = ("L", s, t, max_layers)
        if key in self._pair:
            return self._pair[key]
        base = self.pair(s, t)
        out = [base] if base.ok else []
        if base.ok and base.method == "direct" and max_layers > 1 and base.pts_s is not None:
            a, b, used = base.pts_s, base.pts_t, base.inlier_mask.copy()
            n0 = int(used.sum())
            for _ in range(max_layers - 1):
                ra, rb = a[~used], b[~used]
                if len(ra) < max(24, int(0.08 * n0)):
                    break
                cv2.setRNGSeed(1000003 * s + t + 7 * (_ + 1))
                H, inl = cv2.findHomography(ra, rb, cv2.USAC_MAGSAC, 1.5, maxIters=3000, confidence=0.999)
                if H is None:
                    break
                inl = inl.ravel().astype(bool)
                n = int(inl.sum())
                ok, _ = sane(H, self.w, self.h)
                if not ok or n < max(18, int(0.08 * n0)):
                    break
                H = H / H[2, 2]
                # must differ from every plane already found by > 2 px somewhere in the frame
                c = np.array([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h], [self.w / 2, self.h / 2]], np.float32).reshape(-1, 1, 2)
                q = cv2.perspectiveTransform(c, H)
                if min(float(np.abs(cv2.perspectiveTransform(c, L.H) - q).max()) for L in out) < 2.0:
                    break
                proj = cv2.perspectiveTransform(ra[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
                rms = float(np.sqrt(np.mean(np.sum((proj - rb[inl]) ** 2, 1))))
                out.append(PairResult(H, True, n, len(ra), rms, "", "layer", ra[inl], rb[inl], None))
                idx = np.nonzero(~used)[0][inl]
                used[idx] = True
        # depth order heuristic: larger image displacement of a plane's inliers = nearer (parallax)
        for L in out:
            if L.pts_s is not None and L.method in ("direct", "layer"):
                src_pts = L.pts_s[L.inlier_mask] if L.inlier_mask is not None else L.pts_s
                d = cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), L.H).reshape(-1, 2) - src_pts
                L.disp = float(np.median(np.linalg.norm(d, axis=1))) if len(d) else 0.0
            else:
                L.disp = 0.0
        self._pair[key] = out
        return out

    def pair(self, s, t) -> PairResult:
        """Best available transform s->t: identity for static shots, else direct match, else validated chain."""
        si = self.shot_of(s)
        if si != self.shot_of(t):
            return PairResult(None, False, reason="different shot")
        if si in self.static_shots:
            return PairResult(IDENTITY.copy(), True, method="identity", rms=0.0)
        d = self.direct(s, t)
        if d.ok:
            return d
        if self.chain_ok[s] and self.chain_ok[t]:
            H = np.linalg.inv(self.chain[t]) @ self.chain[s]
            ok, why = sane(H, self.w, self.h)
            if ok:
                return PairResult(H / H[2, 2], True, method="chain", rms=float("nan"), reason=d.reason)
        return PairResult(None, False, reason=d.reason or "no chain")


# ------------------------------------------------------------------------------------------------ scene cuts
def roll_scale(H, w, h):
    """In-plane rotation (deg) and scale of the best similarity fitting the warped frame corners.
    Reading the angle straight off H mixes in perspective (forward motion, yaw) and gives nonsense such as 129 deg."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]])
    dst = cv2.perspectiveTransform(src[None], H)[0]
    if not np.isfinite(dst).all():
        return float("nan"), float("nan")
    a, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if a is None:
        return float("nan"), float("nan")
    return math.degrees(math.atan2(a[1, 0], a[0, 0])), math.hypot(a[0, 0], a[1, 0])


def detect_cuts(frames, thresh=0.45, min_len=6):
    """Hard cuts from colour-histogram changes. Returns shot list [(start, end_exclusive)]."""
    hs = []
    for f in frames:
        small = cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        hs.append(cv2.normalize(h, h).flatten())
    d = [0.0] + [float(cv2.compareHist(hs[i - 1], hs[i], cv2.HISTCMP_BHATTACHARYYA)) for i in range(1, len(hs))]
    cuts = [0]
    med = float(np.median(d[1:])) if len(d) > 2 else 0.0
    for i in range(1, len(d)):
        if d[i] > max(thresh, 4 * med) and i - cuts[-1] >= min_len:
            cuts.append(i)
    cuts.append(len(frames))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)], d


# ------------------------------------------------------------------------------------------------ classification
def residual_flow(a, b, valid):
    """Median magnitude of dense flow between two already-aligned frames on valid background pixels."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(_gray(a), _gray(b), None)
    mag = np.linalg.norm(f, axis=2)
    v = valid & (mag < 50)
    return float(np.median(mag[v])) if v.sum() > 200 else float("nan"), f


def classify(geo: Geometry, k=6):
    """Approximate shot labels from measured quantities (all numbers are returned, labels are heuristics)."""
    out = []
    for si, (a, b) in enumerate(geo.shots):
        n = b - a
        disp = [corner_disp(geo.chain[t], geo.w, geo.h) if geo.chain_ok[t] else float("nan") for t in range(a, b)]
        ang = [roll_scale(geo.chain[t], geo.w, geo.h)[0] if geo.chain_ok[t] else float("nan") for t in range(a, b)]
        pair_ok = [geo.next[t].ok for t in range(a, b - 1) if geo.next[t] is not None]
        pair_d = [corner_disp(geo.next[t].H, geo.w, geo.h) for t in range(a, b - 1) if geo.next[t] is not None and geo.next[t].ok]
        excl = float(np.mean([geo.exclude[t].mean() for t in range(a, b)])) if geo.exclude is not None else 0.0
        # parallax / dynamics probe: align frame pairs k apart by homography and measure what is left
        res, dyn = [], []
        for t in range(a, b - k, max(1, (n - k) // 6)):
            p = geo.pair(t, t + k)
            if not p.ok:
                continue
            wa = cv2.warpPerspective(geo.frames[t], p.H, (geo.w, geo.h))
            va = cv2.warpPerspective((~geo.exclude[t]).astype(np.uint8), p.H, (geo.w, geo.h)) > 0 if geo.exclude is not None else np.ones((geo.h, geo.w), bool)
            valid = va & (~geo.exclude[t + k] if geo.exclude is not None else True)
            valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            r, f = residual_flow(wa, geo.frames[t + k], valid)
            if not math.isnan(r):
                res.append(r)
                diff = np.abs(wa.astype(np.int16) - geo.frames[t + k].astype(np.int16)).max(2)
                mag = np.linalg.norm(f, axis=2)
                dyn.append(float(((diff > 40) & (mag < 1.0) & valid).sum() / max(1, valid.sum())))
        maxd = float(np.nanmax(disp)) if any(not math.isnan(x) for x in disp) else float("nan")
        mean_step = float(np.mean(pair_d)) if pair_d else float("nan")
        diag = math.hypot(geo.w, geo.h)
        resid = float(np.median(res)) if res else float("nan")
        labels = []
        if si in geo.static_shots:
            labels.append("static camera")
        elif not math.isnan(maxd) and maxd < 0.02 * diag:
            labels.append("minor camera shake")
        else:
            rng = (np.nanmax(ang) - np.nanmin(ang)) if any(not math.isnan(x) for x in ang) else 0
            labels.append("camera rotation" if rng > 3 else "camera pan / translation")
        if not math.isnan(resid) and resid > 0.9 and si not in geo.static_shots:
            labels.append("significant parallax")
        if dyn and np.median(dyn) > 0.02:
            labels.append("dynamic background")
        if excl > 0.45:
            labels.append("insufficient background visibility")
        if pair_ok and np.mean(pair_ok) < 0.8:
            labels.append("unreliable registration")
        out.append({"shot": si, "start": a, "end": b, "labels": labels,
                    "max_corner_displacement_px": round(maxd, 2), "mean_step_px": round(mean_step, 3) if not math.isnan(mean_step) else None,
                    "rotation_range_deg": round(float(np.nanmax(ang) - np.nanmin(ang)), 2) if any(not math.isnan(x) for x in ang) else None,
                    "residual_flow_px": round(resid, 3) if not math.isnan(resid) else None,
                    "dynamic_fraction": round(float(np.median(dyn)), 4) if dyn else None,
                    "excluded_fraction": round(excl, 4),
                    "registration_success": round(float(np.mean(pair_ok)), 3) if pair_ok else None,
                    "chain_coverage": round(float(np.mean(geo.chain_ok[a:b])), 3)})
    return out


# ------------------------------------------------------------------------------------------------ local alignment
def _normalise(p):
    c = p.mean(0)
    d = np.sqrt(((p - c) ** 2).sum(1)).mean() + 1e-9
    s = np.sqrt(2) / d
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]], np.float64)
    return (p - c) * s, T


def rigid_matches(geo: "Geometry", s, t, thresh=1.5):
    """Matches s->t consistent with ONE rigid scene (fundamental-matrix RANSAC), i.e. points on every static surface,
    not just the dominant plane. Moving people/cars violate the epipolar constraint and drop out.
    Returns (pts_s, pts_t) or None. Cached on the Geometry object."""
    cache = geo.__dict__.setdefault("_rigid", {})
    key = (s, t)
    if key in cache:
        return cache[key]
    if s > t:                                      # computed once, in the canonical direction
        r = rigid_matches(geo, t, s, thresh)
        cache[key] = None if r is None else (r[1], r[0])
        return cache[key]
    a, b = geo.match(s, t)
    cv2.setRNGSeed(1000003 * s + t)
    res = None
    if len(a) >= 40:
        F, inl = None, None
        for method in (cv2.USAC_MAGSAC, cv2.FM_RANSAC):
            try:                                   # a planar scene makes F degenerate; USAC then asserts
                F, inl = cv2.findFundamentalMat(a, b, method, thresh, 0.999, 4000)
                break
            except cv2.error:
                F, inl = None, None
        if F is None or inl is None:               # planar / degenerate: inliers of a loose homography instead
            try:
                F, inl = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
            except cv2.error:
                F, inl = None, None
        if F is not None and inl is not None:
            inl = inl.ravel().astype(bool)
            if inl.sum() >= 30:
                res = (a[inl], b[inl])
    cache[key] = res
    if len(cache) > 4000:
        cache.pop(next(iter(cache)))
    return res


def apap_map(pts_t, pts_s, roi, H_global, step=20, sigma_frac=0.15, gamma=0.02, img_wh=None):
    """As-projective-as-possible inverse map for a target ROI (Zaragoza et al., CVPR 2013, moving DLT).

    For every node of a grid over the ROI (target coordinates) a homography t->s is fitted to all matches with
    Gaussian weights of their distance to the node (floor `gamma`, which blends towards the global fit far from any
    match). Node positions are mapped by their own homography and the map is interpolated bilinearly over the ROI,
    giving a smooth, locally projective warp that follows surfaces at different depths. Inside a masked hole there
    are no matches; the weights then interpolate the surrounding geometry.
    Returns (mx, my) float32 maps of shape (rh, rw).
    """
    y0, y1, x0, x1 = roi
    W, Hh = img_wh
    pt, Tt = _normalise(pts_t.astype(np.float64))
    ps, Ts = _normalise(pts_s.astype(np.float64))
    n = len(pt)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2], A[0::2, 2] = pt, 1
    A[0::2, 6:8] = -ps[:, :1] * pt
    A[0::2, 8] = -ps[:, 0]
    A[1::2, 3:5], A[1::2, 5] = pt, 1
    A[1::2, 6:8] = -ps[:, 1:2] * pt
    A[1::2, 8] = -ps[:, 1]
    gx = np.arange(x0, x1 + step, step, dtype=np.float64)
    gy = np.arange(y0, y1 + step, step, dtype=np.float64)
    sig = sigma_frac * max(W, Hh)
    Ti = np.linalg.inv(Ts)
    nodes = np.zeros((len(gy), len(gx), 2), np.float32)
    Hg_ts = np.linalg.inv(H_global)
    for iy, yy in enumerate(gy):
        d2y = (pts_t[:, 1] - yy) ** 2
        for ix, xx in enumerate(gx):
            w = np.maximum(np.exp(-((pts_t[:, 0] - xx) ** 2 + d2y) / sig ** 2), gamma)
            w2 = np.repeat(w, 2)
            M = (A * w2[:, None]).T @ A
            ev, V = np.linalg.eigh(M)
            h = V[:, 0].reshape(3, 3)
            Hn = Ti @ h @ Tt
            q = Hn @ np.array([xx, yy, 1.0])
            if abs(q[2]) < 1e-9:
                q = Hg_ts @ np.array([xx, yy, 1.0])
            nodes[iy, ix] = q[:2] / q[2]
    rh, rw = y1 - y0, x1 - x0
    # bilinear interpolation of node positions onto every ROI pixel
    fy, fx = np.mgrid[0:rh, 0:rw].astype(np.float32) / step          # fractional node index of every ROI pixel
    mx = cv2.remap(np.ascontiguousarray(nodes[..., 0]), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(np.ascontiguousarray(nodes[..., 1]), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return mx.astype(np.float32), my.astype(np.float32)
