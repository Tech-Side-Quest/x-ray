"""OPTIONAL generative fallback for regions no frame ever showed: LaMa (big-lama, Apache-2.0, ONNX export
huggingface.co/Carve/LaMa-ONNX). Off by default; every pixel it produces is labelled GENERATED in provenance."""
from __future__ import annotations

import threading

import cv2
import numpy as np

from .config import MODELS

_sess = None
_lock = threading.Lock()


def _session():
    global _sess
    with _lock:
        if _sess is None:
            import onnxruntime as ort
            from .config import require_model
            require_model(MODELS / "lama" / "lama_fp32.onnx", "LaMa (optional generative fallback)", "--lama")
            _sess = ort.InferenceSession(str(MODELS / "lama" / "lama_fp32.onnx"), providers=["CPUExecutionProvider"])
        return _sess


def lama_fill(img_bgr: np.ndarray, mask: np.ndarray, pad=48) -> np.ndarray:
    out = img_bgr.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    H, W = mask.shape
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop = img_bgr[y0:y1, x0:x1]
        m = (lab[y0:y1, x0:x1] == i)
        md = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8))
        im = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        mm = (cv2.resize(md, (512, 512), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        res = _session().run(None, {"image": im.transpose(2, 0, 1)[None], "mask": mm[None, None]})[0][0]
        res = res.transpose(1, 2, 0)
        if res.max() <= 1.5:
            res = res * 255
        res = cv2.cvtColor(np.clip(res, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        res = cv2.resize(res, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        sub = out[y0:y1, x0:x1]
        sub[m] = res[m]
    return out
