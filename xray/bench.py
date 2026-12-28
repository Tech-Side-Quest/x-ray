"""Synthetic benchmark: every scenario x every method, measured against exact ground truth.

    .venv/bin/python -m xray.bench [--scenes s01,s08] [--methods xray,nearest] [--tag v1] [--T 72]
Writes data/bench/<tag>/results.json (+ csv) and optional preview strips.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from . import synth
from .geometry import Geometry, detect_cuts
from .metrics import evaluate
from .reconstruct import ReconConfig, Reconstructor

METHODS = {
    "naive_median": dict(method="naive_median"),
    "masked_median": dict(method="masked_median"),
    "nearest": dict(method="nearest", flow_refine=False, consensus=False, photometric=False, seam=False),
    "xray_1plane": dict(method="xray", layers=1),
    "xray_noflow": dict(method="xray", flow_refine=False),
    "xray": dict(method="xray"),
    "xray_interp": dict(method="xray", fallback="interpolate"),
    # Phase II temporal memory engine (xray/memory.py)
    "mem": dict(engine="memory"),
    "mem_local": dict(engine="memory", local=True),
    "mem_direct": dict(engine="memory", direct=True),
    "mem_dl": dict(engine="memory", direct=True, local=True),
    "mem_hybrid": dict(engine="memory", hybrid="lama"),
    "mem_refine": dict(engine="memory", refine=True),
    "mem_direct_refine": dict(engine="memory", direct=True, refine=True),
    "mem_cubic": dict(engine="memory", interp="cubic"),
    "mem_top3": dict(engine="memory", fuse_top=3),
    "mem_cubic_top3": dict(engine="memory", interp="cubic", fuse_top=3),
    "mem_cubic_top1": dict(engine="memory", interp="cubic", fuse_top=1),
}


def make_engine(m, frames, remove, exclude, shots, geo, dynamic=None):
    spec = dict(METHODS[m])
    if spec.pop("engine", None) == "memory":
        from .memory import MemoryConfig, MemoryEngine
        spec.pop("hybrid", None)
        return MemoryEngine(frames, remove, exclude, shots, geo, MemoryConfig(**spec), dynamic=dynamic), MemoryConfig(**spec)
    cfg = ReconConfig(**spec)
    return Reconstructor(frames, remove, exclude, shots, geo, cfg), cfg


def masks_for(scene, dil_remove=2, dil_excl=4):
    k1 = np.ones((2 * dil_remove + 1,) * 2, np.uint8)
    k2 = np.ones((2 * dil_excl + 1,) * 2, np.uint8)
    remove = [cv2.dilate(r.astype(np.uint8), k1).astype(bool) & ~p for r, p in zip(scene.remove, scene.protect)]
    # NOTE: unselected passers-by ("others") are deliberately NOT excluded: consensus has to reject them
    exclude = [cv2.dilate((r | p).astype(np.uint8), k2).astype(bool) for r, p in zip(scene.remove, scene.protect)]
    return remove, exclude


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def run_scene(name, methods, T, out_dir: Path | None, strips=True):
    scene = synth.build(name, T=T)
    remove, exclude = masks_for(scene)
    t0 = time.perf_counter()
    shots, _ = detect_cuts(scene.frames)
    geo = Geometry(scene.frames, exclude, shots).build_chain()
    t_geo = time.perf_counter() - t0
    rows = []
    previews = {}
    for m in methods:
        rec, cfg = make_engine(m, scene.frames, remove, exclude, shots, geo)
        t1 = time.perf_counter()
        res = [rec.frame(t) for t in range(len(scene.frames))]
        if METHODS[m].get("hybrid"):
            from .plate import hybrid_complete
            hybrid_complete(res, scene.frames, remove, exclude, geo, shots, method=METHODS[m]["hybrid"])
        dt = time.perf_counter() - t1
        ev = evaluate(scene, res, remove, low_conf=getattr(cfg, "low_conf", 0.45))
        used = [r.info.get("used", 0) for r in res if r.info.get("hole_px", 1)]
        rows.append({"scene": name, "method": m, **ev, "recon_s": round(dt, 2), "geometry_s": round(t_geo, 2),
                     "fps": round(len(res) / dt, 2), "mean_sources": round(float(np.mean(used)), 2) if used else None,
                     "shots_detected": len(shots), "static": bool(geo.static_shots), "peak_rss_mb": round(rss_mb(), 1)})
        previews[m] = res[len(res) // 2]
        del res
        print(json.dumps(rows[-1]), flush=True)
    if out_dir is not None and strips:
        t = len(scene.frames) // 2
        tiles = [scene.frames[t], scene.gt[t]] + [previews[m].out for m in methods]
        labels = ["input", "ground truth"] + list(methods)
        tiles = [cv2.resize(x, (320, 180)) for x in tiles]
        for x, l in zip(tiles, labels):
            cv2.putText(x, l, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{name}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--T", type=int, default=72)
    a = ap.parse_args(argv)
    scenes = [s for s in synth.SCENARIOS if not a.scenes or any(s.startswith(x) for x in a.scenes.split(","))]
    methods = a.methods.split(",")
    out = C.BENCH / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in scenes:
        rows += run_scene(s, methods, a.T, out)
    meta = {"tag": a.tag, "T": a.T, "resolution": [synth.W0, synth.H0], "methods": {m: METHODS[m] for m in methods},
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": sys.platform}
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    with open(out / "results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
