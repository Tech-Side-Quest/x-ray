"""Motion-based foreground: pixels that differ from the camera-motion-compensated background around them in time.

Person detection misses partly occluded people, tiny distant people, bags, prams, cars and cast shadows. Anything
that moves relative to the (aligned) background still shows up as a disagreement between frame t and its temporal
neighbours warped into t. Such pixels are marked invalid **as evidence** (never used to reconstruct another frame);
they are not added to the removal mask (that would remove unrelated content without the user asking).

Method, per frame t, at reduced resolution:
  neighbours s = t +- d (d in `offsets`) warped into t with the composed chain homography (identity if static);
  background estimate B = per-pixel median of the valid warped neighbours (>= 2 needed);
  residual r = max-channel |I_t - B|, normalised by the neighbours' own spread and by local image gradient, so
  misalignment on strong edges (parallax) is not mistaken for motion;
  dynamic = r above threshold, cleaned by a small opening and dilated by `grow` px at full resolution.
A pixel is also dynamic if it is excluded (detected person / selection) in t: callers OR this with the exclusion mask.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np



def motion_foreground(frames, geo, exclude=None, offsets=(-10, -5, 5, 10), scale=0.5, thr=24.0, grow=4,
                      say=lambda **k: None, return_dark=False):
    """Returns a list of bool masks; with return_dark=True also a list of "darker than the background" masks
    (candidate cast shadows), un-dilated, at full resolution."""
    T = len(frames)
    h, w = frames[0].shape[:2]
    lw, lh = max(16, int(w * scale)), max(16, int(h * scale))
    S = np.diag([lw / w, lh / h, 1.0])
    Si = np.linalg.inv(S)
    small = [cv2.GaussianBlur(cv2.resize(f, (lw, lh), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32) for f in frames]
    exs = None
    if exclude is not None:
        exs = [cv2.resize(e.astype(np.uint8) * 255, (lw, lh), interpolation=cv2.INTER_AREA) > 20 for e in exclude]
    shots = geo.shots if geo is not None else [(0, T)]
    out = []
    darks = []
    kk = np.ones((3, 3), np.uint8)
    kg = np.ones((2 * grow + 1,) * 2, np.uint8)
    for t in range(T):
        a, b = next(((a, b) for a, b in shots if a <= t < b), (0, T))
        static = geo is None or geo.shot_of(t) in geo.static_shots
        warped, valids = [], []
        for d in offsets:
            s = t + d
            if not (a <= s < b):
                s = t - d                                  # mirror at shot ends so both sides stay represented
                if not (a <= s < b):
                    continue
            if static:
                ws, vs = small[s], np.ones((lh, lw), bool)
            else:
                if not (geo.chain_ok[s] and geo.chain_ok[t]):
                    continue
                H = S @ (np.linalg.inv(geo.chain[t]) @ geo.chain[s]) @ Si
                ws = cv2.warpPerspective(small[s], H, (lw, lh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                vs = cv2.warpPerspective(np.full((lh, lw), 255, np.uint8), H, (lw, lh), flags=cv2.INTER_NEAREST, borderValue=0) > 0
                vs = cv2.erode(vs.astype(np.uint8), kk).astype(bool)
            if exs is not None:
                if static:
                    vs = vs & ~exs[s]
                else:
                    vs = vs & ~(cv2.warpPerspective(exs[s].astype(np.uint8), H, (lw, lh), flags=cv2.INTER_NEAREST) > 0)
            warped.append(ws)
            valids.append(vs)
        if len(warped) < 2:
            out.append(np.zeros((h, w), bool))
            darks.append(np.zeros((h, w), bool))
            continue
        Wst = np.stack(warped)                              # (k,lh,lw,3)
        Vst = np.stack(valids)
        Wn = np.where(Vst[..., None], Wst, np.nan)
        with np.errstate(all="ignore"):
            B = np.nanmedian(Wn, axis=0)
            spread = np.nanmedian(np.abs(Wn - B[None]).max(-1), axis=0)
        nval = Vst.sum(0)
        r = np.abs(small[t] - B).max(-1)
        g = cv2.cvtColor(np.clip(small[t], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        score = r - 1.5 * np.nan_to_num(spread, nan=255) - 0.6 * grad
        dyn = (score > thr) & (nval >= 2)
        if return_dark:
            lt = small[t].mean(-1)
            lb = np.nan_to_num(B, nan=255).mean(-1)
            chroma = np.abs((small[t] / np.maximum(lt[..., None], 1)) - (np.nan_to_num(B, nan=0) / np.maximum(lb[..., None], 1))).max(-1)
            dark = dyn & (lt < 0.85 * lb) & (lt > 0.25 * lb) & (chroma < 0.25)   # darker, same hue: shadow-like
            dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, kk)
            darks.append(cv2.resize(dark * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127)
        dyn = cv2.morphologyEx(dyn.astype(np.uint8), cv2.MORPH_OPEN, kk)
        dyn = cv2.resize(dyn * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127
        out.append(cv2.dilate(dyn.astype(np.uint8), kg).astype(bool))
        if t % 10 == 0:
            say(stage="motion foreground", done=t + 1, total=T)
    return (out, darks) if return_dark else out


def attached_shadows(dark, remove, keep, touch_px=6, min_px=30):
    """Shadow-like moving regions attributable to a removed subject: connected components of `dark` that touch the
    removal mask (within touch_px) and do NOT touch a protected/kept person. Ambiguous regions are left alone."""
    out = np.zeros_like(remove)
    if not dark.any() or not remove.any():
        return out
    near = cv2.dilate(remove.astype(np.uint8), np.ones((2 * touch_px + 1,) * 2, np.uint8)).astype(bool)
    near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((2 * touch_px + 1,) * 2, np.uint8)).astype(bool) if keep is not None and keep.any() else None
    n, lab, st, _ = cv2.connectedComponentsWithStats((dark & ~remove).astype(np.uint8), 8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_px:
            continue
        comp = lab == i
        if not (comp & near).any():
            continue
        if near_keep is not None and (comp & near_keep).any():
            continue
        out |= comp
    return out


def soft_shadows(frames, geo, remove, exclude, protect, offsets=(-45, -30, -20, 20, 30, 45), scale=0.5,
                 core=0.88, weak=0.94, say=lambda **k: None):
    """Soft cast shadows of REMOVED subjects (Final Quality Pass, 2026-12-26).

    motion_foreground compares against frames 5-10 apart; a slow walker's wide, soft shadow is still in nearly the same
    place there and cancels out. Here the background is the median of frames 20-45 apart (registered, people excluded),
    and a shadow pixel must be
      darker than that background after exposure normalisation (ratio < `weak`, a seed below `core`, never below
      0.45: not a dark object),
      the same hue (chroma change < 0.15),
      the same texture (frame / smoothed ratio matches the background within 6 %),
    in a component that touches one removed subject, lies in a window scaled to that subject (from 20 % of its height
    down to 30 % below its feet, one height to either side), is at most 1.2x its area, and does not touch a protected
    subject. Per-frame masks are OR-ed with both neighbours (temporal stability). Returns full-resolution bool masks."""
    T = len(frames)
    h, w = frames[0].shape[:2]
    lw, lh = max(16, int(w * scale)), max(16, int(h * scale))
    S = np.diag([lw / w, lh / h, 1.0])
    Si = np.linalg.inv(S)
    small = [cv2.GaussianBlur(cv2.resize(f, (lw, lh), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32) for f in frames]
    exs = [cv2.resize(e.astype(np.uint8) * 255, (lw, lh), interpolation=cv2.INTER_AREA) > 20 for e in exclude]
    shots = geo.shots if geo is not None else [(0, T)]
    k9 = np.ones((9, 9), np.uint8)
    res = []
    for t in range(T):
        a, b = next(((a, b) for a, b in shots if a <= t < b), (0, T))
        static = geo is None or geo.shot_of(t) in geo.static_shots
        rs = cv2.resize(remove[t].astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST).astype(bool)
        if not rs.any():
            res.append(np.zeros((lh, lw), bool))
            continue
        Ws, Vs = [], []
        for d in offsets:
            s = t + d
            if not (a <= s < b):
                s = t - d
                if not (a <= s < b):
                    continue
            if static:
                ws, vs = small[s], ~exs[s]
            else:
                if not (geo.chain_ok[s] and geo.chain_ok[t]):
                    continue
                H = S @ (np.linalg.inv(geo.chain[t]) @ geo.chain[s]) @ Si
                ws = cv2.warpPerspective(small[s], H, (lw, lh))
                vs = cv2.warpPerspective(np.full((lh, lw), 255, np.uint8), H, (lw, lh), flags=cv2.INTER_NEAREST) > 0
                vs &= ~(cv2.warpPerspective(exs[s].astype(np.uint8), H, (lw, lh), flags=cv2.INTER_NEAREST) > 0)
            Ws.append(ws)
            Vs.append(vs)
        if len(Ws) < 3:
            res.append(np.zeros((lh, lw), bool))
            continue
        V = np.stack(Vs)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN where no reference saw the background
            B = np.nanmedian(np.where(V[..., None], np.stack(Ws), np.nan), 0)
        nval = V.sum(0)
        B = np.nan_to_num(B, nan=0)
        lt, lb = small[t].mean(-1), B.mean(-1)
        ratio = np.where((nval >= 3) & (lb > 20), lt / np.maximum(lb, 1), 1.0).astype(np.float32)
        ratio = cv2.GaussianBlur(ratio, (7, 7), 0)
        raw_ratio = ratio
        # exposure / white-balance drift between t and its distant references makes whole regions a few % darker:
        # normalise by the local typical ratio (median over a wide window of background pixels outside the masks)
        bgv = (nval >= 3) & (lb > 20) & ~rs & ~exs[t]
        if bgv.sum() > 200:
            g = float(np.median(ratio[bgv]))
            loc = cv2.blur(np.where(bgv, ratio, 0).astype(np.float32), (61, 61)) / np.maximum(cv2.blur(bgv.astype(np.float32), (61, 61)), 1e-3)
            loc = np.where(cv2.blur(bgv.astype(np.float32), (61, 61)) > 0.3, loc, g)
            ratio = ratio / np.clip(loc, g - 0.05, g + 0.05)      # a wide shadow cannot normalise itself away
        chroma = np.abs(small[t] / np.maximum(lt[..., None], 1) - B / np.maximum(lb[..., None], 1)).max(-1)
        # same texture: a shadow multiplies the background by a SMOOTH factor. Divide the frame by the smoothed ratio and
        # compare with the background; a different object (its own texture) leaves a residual. Residual averaged over
        # background pixels only (normalised convolution), so the subject's own edge does not decide.
        mw = (~exs[t]).astype(np.float32)
        nw = np.maximum(cv2.blur(mw, (7, 7)), 1e-3)
        rsm = cv2.GaussianBlur(raw_ratio, (0, 0), 2.0)              # un-normalised: compares t with B directly
        resid = np.abs(lt / np.maximum(rsm, 0.3) - lb) / (lb + 8)
        resid = cv2.blur(resid * mw, (7, 7)) / nw
        tex = resid < 0.06
        ps = cv2.resize(protect[t].astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST).astype(bool)
        free = ~rs & ~(exs[t] & ~rs) & tex & (ratio > 0.45)
        seed = free & (ratio < core) & (chroma < 0.12)
        cand = free & (ratio < weak) & (chroma < 0.15)
        nearp = cv2.dilate(ps.astype(np.uint8), k9).astype(bool)
        sh = np.zeros((lh, lw), bool)
        nr, lr, sr, _ = cv2.connectedComponentsWithStats(rs.astype(np.uint8), 8)
        for j in range(1, nr):
            x, y, bw, bh, area = sr[j]
            if bh < 12:
                continue
            win = np.zeros((lh, lw), bool)
            win[max(0, y + int(0.2 * bh)):min(lh, y + int(1.3 * bh)), max(0, x - bh):min(lw, x + bw + bh)] = True
            near = cv2.dilate((lr == j).astype(np.uint8), k9).astype(bool)
            n, lab, st, _ = cv2.connectedComponentsWithStats((cand & win).astype(np.uint8), 8)
            for i in range(1, n):
                c = lab == i
                if st[i, 4] < 20 or st[i, 4] > 1.2 * area or not (c & near).any() or (c & nearp).any() or not (c & seed).any():
                    continue
                sh |= c
        res.append(sh)
        if t % 10 == 0:
            say(stage="soft shadows", done=t + 1, total=T)
    out = []
    for t in range(T):
        m = res[t].copy()
        if t > 0:
            m |= res[t - 1]
        if t + 1 < T:
            m |= res[t + 1]
        m = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127
        out.append(m & ~protect[t])
    return out
