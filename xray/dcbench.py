"""Run reconstruction engines on the DAVIS-composite benchmark (real camera motion, exact ground truth).

    .venv/bin/python -m xray.dcbench --engines v1 --conds gt,sel --tag p2_v1 [--scenes d01,d05] [--T 48] [--videos]
Writes data/bench/<tag>/results.json, a mid-clip strip per scene, and (with --videos) short comparison MP4s.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import cv2
import numpy as np

from . import config as C
from . import dcomp
from .geometry import Geometry, detect_cuts

ENGINES = {}


def engine(name):
    def deco(fn):
        ENGINES[name] = fn
        return fn
    return deco


@engine("v1")
def _v1(frames, remove, exclude, shots, geo, **kw):
    from .reconstruct import ReconConfig, Reconstructor
    cfg = ReconConfig(**kw.get("cfg", {}))
    rec = Reconstructor(frames, remove, exclude, shots, geo, cfg)
    res = [rec.frame(t) for t in range(len(frames))]
    return [r.out for r in res], [r.cat for r in res], [r.conf for r in res]


@engine("v1_interp")
def _v1i(frames, remove, exclude, shots, geo, **kw):
    return _v1(frames, remove, exclude, shots, geo, cfg={"fallback": "interpolate"})


def _memrun(frames, remove, exclude, shots, geo, dynamic=None, cfg=None, hybrid=None):
    from .memory import MemoryConfig, MemoryEngine
    eng = MemoryEngine(frames, remove, exclude, shots, geo, MemoryConfig(**(cfg or {})), dynamic=dynamic)
    res = [eng.frame(t) for t in range(len(frames))]
    if eng.cfg.bridge:
        from .memory import bridge_gaps

        def put(t, out, cat, fill):
            res[t].out, res[t].cat = out, cat
            res[t].conf = np.where(fill, 0.3, res[t].conf).astype(np.float32)
        bridge_gaps(len(frames), remove, geo, shots, lambda t: (res[t].out, res[t].cat), put, eng.cfg.bridge_agree)
    if hybrid:
        from .plate import hybrid_complete
        hybrid_complete(res, frames, remove, exclude, geo, shots, dynamic=dynamic, method=hybrid)
    return [r.out for r in res], [r.cat for r in res], [r.conf for r in res]


MEM_VARIANTS = {
    "mem": dict(),
    "mem_dyn": dict(dyn=True),
    "mem_local": dict(cfg={"local": True}),
    "mem_local_dyn": dict(dyn=True, cfg={"local": True}),
    "mem_dd": dict(dyn=True, cfg={"direct": True}),
    "mem_ddl": dict(dyn=True, cfg={"direct": True, "local": True}),
    "mem_dd_hyb": dict(dyn=True, cfg={"direct": True}, hybrid="lama"),
    "mem_ddl_hyb": dict(dyn=True, cfg={"direct": True, "local": True}, hybrid="lama"),
    # geometric verification (geo_check, default on since 2026-12-26 09:40) vs off, and the search window
    "mem_dyn_nogeo": dict(dyn=True, cfg={"geo_check": False}),
    "mem_dd_nogeo": dict(dyn=True, cfg={"direct": True, "geo_check": False}),
    "mem_dd_wide": dict(dyn=True, cfg={"direct": True, "max_frames": 400}),
    "mem_dd_wide_nogeo": dict(dyn=True, cfg={"direct": True, "max_frames": 400, "geo_check": False}),
    "mem_dd_geo_nodyn": dict(dyn=True, cfg={"direct": True, "geo_dyn_filter": False}),
    "mem_dd_geosoft": dict(dyn=True, cfg={"direct": True, "geo_hard": False}),
    "mem_dd_geosoft_nodyn": dict(dyn=True, cfg={"direct": True, "geo_hard": False, "geo_dyn_filter": False}),
    "mem_dd_p3r": dict(dyn=True, cfg={"direct": True, "pool": 3, "refine": True, "flow_skip_err": 0.0}),
    "mem_dd_p6r": dict(dyn=True, cfg={"direct": True, "pool": 6, "refine": True, "flow_skip_err": 2.0}),
    "mem_dd_wide_hyb": dict(dyn=True, cfg={"direct": True, "max_frames": 400}, hybrid="lama"),
    # ablation ladder (each step adds one mechanism; V2-E = mem_dd, V2-F = mem_dd_hyb)
    "abl_a_pool": dict(cfg={"geo_check": False, "regions": False}),
    "abl_b_dyn": dict(dyn=True, cfg={"geo_check": False, "regions": False}),
    "abl_c_direct": dict(dyn=True, cfg={"direct": True, "geo_check": False, "regions": False}),
    "abl_d_geo": dict(dyn=True, cfg={"direct": True, "regions": False}),
    # confidence calibration (labels / which weak fills are shown; the recovered pixels themselves are unchanged)
    "mem_dd_med50": dict(dyn=True, cfg={"direct": True, "medium": 0.5}),
    "mem_dd_rb25": dict(dyn=True, cfg={"direct": True, "reject_below": 0.25}),
    "mem_dd_br": dict(dyn=True, cfg={"direct": True, "bridge": True}),
    # Final Quality Pass §4: weak observations REJECTED (not shown) so HYBRID fills them; ProPainter comparison showed
    # X-RAY's MEDIUM/LOW recoveries are worse than a generated fill while HIGH is better
    "mem_dd_hyb_rb40": dict(dyn=True, cfg={"direct": True, "reject_below": 0.4}, hybrid="lama"),
    "mem_dd_hyb_rb50": dict(dyn=True, cfg={"direct": True, "reject_below": 0.5}, hybrid="lama"),
    "mem_dd_hyb_rb60": dict(dyn=True, cfg={"direct": True, "reject_below": 0.6}, hybrid="lama"),
}
for _name, _spec in MEM_VARIANTS.items():
    def _mk(spec):
        def fn(frames, remove, exclude, shots, geo, **kw):
            return _memrun(frames, remove, exclude, shots, geo, dynamic=kw["dyn"]() if spec.get("dyn") else None,
                           cfg=spec.get("cfg"), hybrid=spec.get("hybrid"))
        return fn
    ENGINES[_name] = _mk(_spec)


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def _label(img, txt):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (8 + 11 * len(txt), 22), (0, 0, 0), -1)
    cv2.putText(img, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 212), 1, cv2.LINE_AA)
    return img


def run(scenes, engines, conds, T, tag, videos=False):
    out_dir = C.BENCH / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cut = dcomp._Cutouts()
    for name in scenes:
        sc = dcomp.build(name, T, cut)
        shots, _ = detect_cuts(sc.frames)
        for cond in conds:
            remove, exclude = dcomp.masks(sc, cond)
            t0 = time.perf_counter()
            geo = Geometry(sc.frames, exclude, shots).build_chain()
            t_geo = time.perf_counter() - t0
            outs_by = {}
            dyn_cache = {}

            def dyn():
                if "d" not in dyn_cache:
                    from .dynamic import motion_foreground
                    t2 = time.perf_counter()
                    d = motion_foreground(sc.frames, geo, exclude)
                    truth = [r | p | o | n for r, p, o, n in zip(sc.remove, sc.protect, sc.others, sc.native)]
                    tp = sum(int((a & b).sum()) for a, b in zip(d, truth))
                    pos = sum(int(b.sum()) for b in truth)
                    fp = sum(int((a & ~cv2.dilate(b.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)).sum()) for a, b in zip(d, truth))
                    neg = sum(int((~b).sum()) for b in truth)
                    dyn_cache["stats"] = {"dyn_recall": round(tp / max(pos, 1), 4), "dyn_false_pos": round(fp / max(neg, 1), 5),
                                          "dyn_s": round(time.perf_counter() - t2, 2)}
                    dyn_cache["d"] = d
                return dyn_cache["d"]
            for e in engines:
                t1 = time.perf_counter()
                outs, cats, confs = ENGINES[e](sc.frames, remove, exclude, shots, geo, dyn=dyn)
                dt = time.perf_counter() - t1
                ev = dcomp.evaluate(sc, outs, cats, remove, confs=confs)
                row = {"scene": name, "cond": cond, "engine": e, **ev, "recon_s": round(dt, 2), "geometry_s": round(t_geo, 2),
                       "fps": round(len(outs) / dt, 2), "peak_rss_mb": round(rss_mb(), 1)}
                if "stats" in dyn_cache and MEM_VARIANTS.get(e, {}).get("dyn"):
                    row.update(dyn_cache["stats"])
                rows.append(row)
                print(json.dumps(row), flush=True)
                outs_by[e] = (outs, cats)
            t = len(sc.frames) // 2
            tiles = [_label(sc.frames[t], "input"), _label(sc.gt[t], "ground truth")] + [_label(outs_by[e][0][t], e) for e in engines]
            cv2.imwrite(str(out_dir / f"{name}_{cond}.jpg"), cv2.resize(np.hstack(tiles), None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if videos:
                h, w = sc.frames[0].shape[:2]
                vw = cv2.VideoWriter(str(out_dir / f"{name}_{cond}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12,
                                     (w * (2 + len(engines)) // 2, h // 2))
                for t in range(len(sc.frames)):
                    tiles = [_label(sc.frames[t], "input"), _label(sc.gt[t], "ground truth")] + [_label(outs_by[e][0][t], e) for e in engines]
                    vw.write(cv2.resize(np.hstack(tiles), (w * (2 + len(engines)) // 2, h // 2)))
                vw.release()
            del outs_by
        meta = {"tag": tag, "T": T, "engines": engines, "conds": conds, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out_dir / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="")
    ap.add_argument("--engines", default="v1")
    ap.add_argument("--conds", default="gt,sel")
    ap.add_argument("--tag", default="dcomp_dev")
    ap.add_argument("--T", type=int, default=48)
    ap.add_argument("--videos", action="store_true")
    a = ap.parse_args(argv)
    scenes = [s for s in dcomp.SCENES if not a.scenes or any(s.startswith(x) for x in a.scenes.split(","))]
    run(scenes, a.engines.split(","), a.conds.split(","), a.T, a.tag, a.videos)


if __name__ == "__main__":
    main()
