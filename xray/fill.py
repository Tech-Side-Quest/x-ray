"""Smooth scattered-data interpolation (push-pull pyramid). Used to complete flow fields inside holes and to
diffuse seam offsets (a fast approximation of membrane / Poisson interpolation). Never used to create pixel
content in strict mode; the optional INTERPOLATED fallback uses it explicitly and is labelled as such."""
from __future__ import annotations

import cv2
import numpy as np


def push_pull(values: np.ndarray, known: np.ndarray, levels: int | None = None) -> np.ndarray:
    """Fill unknown entries of `values` (H,W[,C] float32) from `known` (H,W bool) entries.

    Push: build a weighted pyramid of known samples. Pull: upsample coarse estimates into the holes.
    Known entries are returned unchanged.
    """
    v = values.astype(np.float32)
    squeeze = v.ndim == 2
    if squeeze:
        v = v[..., None]
    w = known.astype(np.float32)
    if w.sum() == 0:
        out = np.zeros_like(v)
        return out[..., 0] if squeeze else out
    H, W = w.shape
    if levels is None:
        levels = max(1, int(np.ceil(np.log2(max(H, W)))) )
    vs, ws = [v * w[..., None]], [w]
    for _ in range(levels):
        pv, pw = vs[-1], ws[-1]
        if min(pw.shape) < 2:
            break
        nh, nw = (pw.shape[0] + 1) // 2, (pw.shape[1] + 1) // 2
        dv = cv2.resize(pv, (nw, nh), interpolation=cv2.INTER_AREA)
        dw = cv2.resize(pw, (nw, nh), interpolation=cv2.INTER_AREA)
        if dv.ndim == 2:
            dv = dv[..., None]
        vs.append(dv)
        ws.append(dw)
    # normalise each level, then pull from coarse to fine
    est = vs[-1] / np.maximum(ws[-1][..., None], 1e-6)
    for lv in range(len(vs) - 2, -1, -1):
        h, ww = ws[lv].shape
        up = cv2.resize(est, (ww, h), interpolation=cv2.INTER_LINEAR)
        if up.ndim == 2:
            up = up[..., None]
        a = np.clip(ws[lv], 0, 1)[..., None]
        cur = vs[lv] / np.maximum(ws[lv][..., None], 1e-6)
        est = a * cur + (1 - a) * up
    out = np.where(known[..., None], v, est)
    return out[..., 0] if squeeze else out
