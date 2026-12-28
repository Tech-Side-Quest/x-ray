"""Headless pipeline for experiments.   .venv/bin/python -m xray.cli <command> ...

  create FILE [--preset balanced] [--start S] [--duration D] [--stride N] [--max-frames N]   -> prints job id
  click JOB --frame F --x X --y Y [--role remove|protect] [--neg X,Y ...] [--box x0,y0,x1,y1]
  people JOB [--stride N] [--enable]
  track JOB ;  masks JOB ;  analyze JOB
  recon JOB [--preset balanced] [--fallback none] [--set key=value ...] [--label L]
  export JOB RUN [--resolution native] ;  diag JOB RUN KIND
  cleanplate JOB [--env] [--base RUN] [--set key=value ...] [--label L]     (Phase III CLEAN PLATE)
  scene JOB                                                                 (camera classification + engine advice)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .job import PRESETS, Job
from .reconstruct import ReconConfig


def say(stage=None, done=None, total=None, **_):
    if done is not None and total:
        print(f"\r  {stage}: {done}/{total}", end="", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("file"); c.add_argument("--preset", default="balanced"); c.add_argument("--start", type=float, default=0)
    c.add_argument("--duration", type=float, default=0); c.add_argument("--stride", type=int, default=1); c.add_argument("--max-frames", type=int, default=450)
    c.add_argument("--long-side", type=int, default=None)
    k = sub.add_parser("click"); k.add_argument("job"); k.add_argument("--frame", type=int, required=True); k.add_argument("--x", type=float); k.add_argument("--y", type=float)
    k.add_argument("--role", default="remove"); k.add_argument("--neg", nargs="*", default=[]); k.add_argument("--box", default=None); k.add_argument("--label", default="")
    pp = sub.add_parser("people"); pp.add_argument("job"); pp.add_argument("--stride", type=int, default=1); pp.add_argument("--enable", action="store_true")
    for n in ("track", "masks", "analyze", "shadows"):
        sub.add_parser(n).add_argument("job")
    r = sub.add_parser("recon"); r.add_argument("job"); r.add_argument("--preset", default="balanced"); r.add_argument("--fallback", default="none")
    r.add_argument("--set", nargs="*", default=[]); r.add_argument("--label", default="")
    r.add_argument("--engine", default="memory", choices=["memory", "v1"]); r.add_argument("--mode", default="pure", choices=["pure", "hybrid"])
    r.add_argument("--from-run", default=None, help="HYBRID only: reuse the evidence pass of this PURE run (same settings)")
    cp = sub.add_parser("cleanplate"); cp.add_argument("job"); cp.add_argument("--env", action="store_true")
    cp.add_argument("--base", default=None, help="V1/PURE/HYBRID run of the same masks for pixels without a clean plate")
    cp.add_argument("--set", nargs="*", default=[]); cp.add_argument("--label", default="")
    sub.add_parser("scene").add_argument("job")
    e = sub.add_parser("export"); e.add_argument("job"); e.add_argument("run"); e.add_argument("--resolution", default="native")
    e.add_argument("--edge", default="bg", choices=["bg", "hard"])
    d = sub.add_parser("diag"); d.add_argument("job"); d.add_argument("run"); d.add_argument("kind")
    v = sub.add_parser("versus"); v.add_argument("job"); v.add_argument("runs", nargs="+", help="RUN=Title ...")
    v.add_argument("--start", type=int, default=0); v.add_argument("--end", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    if a.cmd == "create":
        j = Job.create(Path(a.file), Path(a.file).name, link=True)
        n = j.ingest(a.preset, a.long_side, a.start, a.duration, a.stride, a.max_frames, say=say)
        print(f"\n{j.id} frames={n} {j.meta['processing']}")
        return
    j = Job(a.job)
    if a.cmd == "click":
        o = j.objects()
        oid = max([x["id"] for x in o["objects"]] or [0]) + 1
        pts, labels = [], []
        if a.x is not None:
            pts.append([a.x, a.y]); labels.append(1)
        for q in a.neg:
            x, y = map(float, q.split(",")); pts.append([x, y]); labels.append(0)
        box = [float(v) for v in a.box.split(",")] if a.box else None
        j.set_object({"id": oid, "role": a.role, "label": a.label or f"{a.role} {oid}", "prompts": [{"frame": a.frame, "points": pts, "labels": labels, "box": box}]})
        print("object", oid)
    elif a.cmd == "people":
        if a.enable:
            o = j.objects(); o["auto_people"] = True; j.save_objects(o)
        print("\n", j.auto_people(a.stride, say=say))
    elif a.cmd == "track":
        print("\n", json.dumps({k: v["missing_frames"] for k, v in j.track(say=say).items()}))
        print(j.build_masks())
    elif a.cmd == "masks":
        print(j.build_masks())
    elif a.cmd == "shadows":
        print(j.attach_shadows(say=say))
    elif a.cmd == "analyze":
        print("\n", json.dumps(j.analyze(say=say), indent=1))
    elif a.cmd == "recon":
        from .memory import MemoryConfig
        Cfg = MemoryConfig if a.engine == "memory" else ReconConfig
        base = dict(PRESETS[a.preset]["memory" if a.engine == "memory" else "recon"])
        if a.engine == "v1":
            base["fallback"] = a.fallback
        for kv in a.set:
            key, v = kv.split("=")
            dv = getattr(Cfg(), key)
            base[key] = type(dv)(v) if not isinstance(dv, bool) else v.lower() in ("1", "true", "yes")
        rid = j.reconstruct(Cfg(**base), label=a.label, say=say, mode=a.mode, from_run=a.from_run)
        s = j.summary(rid)
        print(f"\nrun {rid}", json.dumps({k: s[k] for k in ("seconds", "fps", "peak_rss_mb", "coverage")}, indent=1))
    elif a.cmd == "cleanplate":
        from .cleanplate import PlateConfig
        kw = {"env": a.env}
        for kv in a.set:
            key, v = kv.split("=")
            dv = getattr(PlateConfig(), key)
            kw[key] = ([int(x) for x in v.split(",") if x] if isinstance(dv, list) else
                       type(dv)(v) if not isinstance(dv, bool) else v.lower() in ("1", "true", "yes"))
        rid = j.clean_plate(PlateConfig(**kw), label=a.label, base_run=a.base, say=say)
        s = j.summary(rid)
        print(f"\nrun {rid}", json.dumps({k: s[k] for k in ("seconds", "discovery_seconds", "selection_seconds", "influence_px",
                                                              "peak_rss_mb", "person_coverage", "env_layers_px")}, indent=1))
        print(json.dumps({k: v for k, v in s["coverage"].items() if k != "by_category"}))
    elif a.cmd == "scene":
        from .scene import classify_job
        print(json.dumps(classify_job(j), indent=1))
    elif a.cmd == "export":
        from .render import export_clean
        print("\n", export_clean(j, a.run, a.resolution, say=say, edge=a.edge))
    elif a.cmd == "versus":
        from .render import export_versus
        runs = [tuple(x.split("=", 1)) if "=" in x else (x, x) for x in a.runs]
        print("\n", export_versus(j, runs, say=say, start=a.start, end=a.end))
    elif a.cmd == "diag":
        from .render import export_diagnostic
        print("\n", export_diagnostic(j, a.run, a.kind, say=say))
    print(f"[{time.perf_counter() - t0:.1f}s]")


if __name__ == "__main__":
    sys.exit(main())
