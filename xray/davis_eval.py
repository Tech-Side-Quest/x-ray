"""DAVIS 2017 (480p, val) segmentation + tracking evaluation for the X-RAY tracker.

Protocols:
  mask   — standard semi-supervised VOS: ground-truth mask of every object on the first frame.
  click  — X-RAY's interactive protocol: ONE positive click per object on the first frame (the interior point
           farthest from the object boundary), nothing else.
Metrics: region similarity J (IoU) and boundary F (3 px tolerance), averaged over objects and frames 1..T-1.

    .venv/bin/python -m xray.davis_eval --protocol click --seqs 10 [--max-frames 60]
DAVIS: CC BY 4.0 (see data/datasets/DAVIS/README.md). Used locally for evaluation only; never redistributed.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import BENCH, DATA
from .metrics import boundary_f, iou

DAVIS = DATA / "datasets" / "DAVIS"


def load(seq, max_frames=None):
    jp = sorted((DAVIS / "JPEGImages" / "480p" / seq).glob("*.jpg"))
    an = sorted((DAVIS / "Annotations" / "480p" / seq).glob("*.png"))
    if max_frames:
        jp, an = jp[:max_frames], an[:max_frames]
    frames = [cv2.imread(str(p)) for p in jp]
    labels = [np.array(Image.open(p)) for p in an]       # palette PNG: value = object id
    return frames, labels


def click_point(mask):
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return [float(x), float(y)]


def run(protocol, seqs, max_frames, variant=None):
    from . import segment
    rows = []
    for seq in seqs:
        frames, labels = load(seq, max_frames)
        ids = [i for i in np.unique(labels[0]) if i != 0]
        objs = {}
        for i in ids:
            m = labels[0] == i
            objs[int(i)] = [{"frame": 0, "mask": m}] if protocol == "mask" else [{"frame": 0, "points": [click_point(m)], "labels": [1]}]
        t0 = time.perf_counter()
        pred = segment.track(frames, objs, variant=variant)
        dt = time.perf_counter() - t0
        J, F = [], []
        for i in ids:
            for t in range(1, len(frames)):
                g = labels[t] == i
                p = pred[int(i)][t]
                J.append(iou(p, g))
                F.append(boundary_f(p, g))
        r = {"seq": seq, "objects": len(ids), "frames": len(frames), "J": round(float(np.mean(J)), 4), "F": round(float(np.mean(F)), 4),
             "seconds": round(dt, 1), "fps_per_object": round(len(frames) * len(ids) / dt, 2),
             "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    return rows


def segment_default():
    from .segment import SAM_DEFAULT
    return SAM_DEFAULT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="click", choices=["click", "mask"])
    ap.add_argument("--seqs", default="10", help="N first val sequences, or comma list")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--variant", default=None)
    a = ap.parse_args(argv)
    val = (DAVIS / "ImageSets" / "2017" / "val.txt").read_text().split()
    seqs = val[: int(a.seqs)] if a.seqs.isdigit() else a.seqs.split(",")
    rows = run(a.protocol, seqs, a.max_frames or None, a.variant)
    out = BENCH / "davis"
    out.mkdir(parents=True, exist_ok=True)
    summ = {"protocol": a.protocol, "sequences": len(rows), "max_frames": a.max_frames or "all",
            "J_mean": round(float(np.mean([r["J"] for r in rows])), 4), "F_mean": round(float(np.mean([r["F"] for r in rows])), 4),
            "J&F": round(float(np.mean([(r["J"] + r["F"]) / 2 for r in rows])), 4), "rows": rows, "model": "SAM 2.1 Hiera " + (a.variant or segment_default()),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"davis_{a.protocol}_{a.variant or segment_default()}_{a.max_frames or 'all'}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))


if __name__ == "__main__":
    main()
