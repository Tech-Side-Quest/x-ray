"""PROJECT X-RAY local server.  .venv/bin/python -m xray.server [--port 8800]

Binds to 127.0.0.1 only. Long work runs as tasks on one worker thread (bounded queue, cancellable, real progress).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from urllib.parse import urlsplit
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import config as C
from . import render, video
from .job import PRESETS, Job, _r, _w
from .reconstruct import ReconConfig

MAX_UPLOAD = 4 * 1024 ** 3
MIN_FREE_GB = 3.0
app = FastAPI(title="PROJECT X-RAY", version=__version__)
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"detail": scrub(exc.detail)}, status_code=exc.status_code, headers=getattr(exc, "headers", None))


@app.exception_handler(C.ModelMissing)
async def model_missing(request: Request, exc: C.ModelMissing):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.exception_handler(ValueError)
async def value_error(request: Request, exc: ValueError):
    """Malformed ids and invalid requests are the client's error (400), not a server crash (500)."""
    return JSONResponse({"detail": scrub(str(exc))}, status_code=400)


@app.exception_handler(Exception)
async def any_error(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse({"detail": scrub(f"{type(exc).__name__}: {exc}")}, status_code=500)


@app.middleware("http")
async def host_check(request: Request, call_next):
    host = (request.headers.get("host") or "").split(":")[0]
    if host not in ALLOWED_HOSTS:                     # DNS-rebinding protection
        return JSONResponse({"detail": "forbidden host"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        # CSRF protection: a web page on another origin can send simple POSTs (e.g. a multipart upload) to localhost
        # without a CORS preflight. Browsers always send Origin and/or Sec-Fetch-Site with such requests.
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).hostname not in ALLOWED_HOSTS:
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
    return await call_next(request)


SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def safe_name(name: str, suffix: str) -> str:
    """A plain file name inside one folder: ASCII, no separators (/ or \\), no '..', the expected extension."""
    if not SAFE_NAME.fullmatch(name) or ".." in name or not name.endswith(suffix):
        raise HTTPException(400, "invalid file name")
    return name


# ----------------------------------------------------------------------------------------------- jobs cache
_jobs: OrderedDict[str, Job] = OrderedDict()
_jlock = threading.RLock()


def get_job(jid: str) -> Job:
    with _jlock:
        if jid in _jobs:
            _jobs.move_to_end(jid)
            return _jobs[jid]
        try:
            j = Job(jid)
        except ValueError:
            raise HTTPException(404, "no such project")
        if not j.exists():
            raise HTTPException(404, "no such project")
        _jobs[jid] = j
        while len(_jobs) > 2:                         # frames of at most two projects stay in memory
            _jobs.popitem(last=False)
        return j


_PRIVATE = sorted({str(C.ROOT), str(C.ROOT.resolve()), str(Path.home())}, key=len, reverse=True)


def scrub(msg) -> str:
    """Never send local file-system paths to the browser."""
    m = str(msg)
    for p in _PRIVATE:
        m = m.replace(p, "…")
    return m


def disk_free_gb():
    return shutil.disk_usage(C.DATA if C.DATA.exists() else C.ROOT).free / 1e9


# ----------------------------------------------------------------------------------------------- tasks
class Task:
    def __init__(self, kind, job, fn, params):
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.job, self.fn, self.params = kind, job, fn, params
        self.state, self.stage, self.done, self.total = "queued", "queued", 0, 0
        self.created, self.started, self.finished = time.time(), None, None
        self.error, self.result, self.cancel = None, None, threading.Event()

    def public(self):
        return {"id": self.id, "kind": self.kind, "job": self.job, "state": self.state, "stage": self.stage, "done": self.done,
                "total": self.total, "error": self.error, "result": self.result, "params": self.params,
                "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1) if self.started else 0}


_tasks: OrderedDict[str, Task] = OrderedDict()
_q: queue.Queue = queue.Queue(maxsize=6)


def submit(kind, job, fn, params=None):
    t = Task(kind, job, fn, params or {})
    try:
        _q.put_nowait(t)
    except queue.Full:
        raise HTTPException(429, "the processing queue is full; wait for current tasks to finish")
    _tasks[t.id] = t
    while len(_tasks) > 200:
        _tasks.popitem(last=False)
    return t.public()


def _worker():
    while True:
        t: Task = _q.get()
        if t.cancel.is_set():
            t.state, t.finished = "cancelled", time.time()
            continue
        t.state, t.started = "running", time.time()

        def say(stage=None, done=None, total=None, **_):
            if stage:
                t.stage = stage
            if done is not None:
                t.done = done
            if total is not None:
                t.total = total

        try:
            t.result = t.fn(say=say, cancel=t.cancel.is_set)
            t.state = "done"
        except InterruptedError:
            t.state = "cancelled"
        except Exception as e:  # noqa: BLE001
            t.state, t.error = "error", scrub(f"{type(e).__name__}: {e}")
            traceback.print_exc()
        t.finished = time.time()


threading.Thread(target=_worker, daemon=True).start()


# ----------------------------------------------------------------------------------------------- basic
@app.get("/api/health")
def health():
    from . import segment
    import torch
    free = disk_free_gb()
    return {"ok": True, "version": __version__, "device": segment.device(), "torch": torch.__version__, "models": segment.available(),
            "lama": (C.MODELS / "lama" / "lama_fp32.onnx").exists(), "disk_free_gb": round(free, 2), "disk_warning": free < 8,
            "presets": PRESETS, "categories": {v: k for k, v in C.CATEGORY_NAMES.items()},
            "category_colors": {C.CATEGORY_NAMES[k]: "#%02x%02x%02x" % (v[2], v[1], v[0]) for k, v in C.CATEGORY_BGR.items()}}


@app.get("/api/tasks")
def tasks(job: str | None = None):
    return [t.public() for t in _tasks.values() if job is None or t.job == job][-50:]


@app.get("/api/tasks/{tid}")
def task(tid: str):
    if tid not in _tasks:
        raise HTTPException(404)
    return _tasks[tid].public()


@app.post("/api/tasks/{tid}/cancel")
def cancel(tid: str):
    if tid not in _tasks:
        raise HTTPException(404)
    _tasks[tid].cancel.set()
    return _tasks[tid].public()


@app.get("/api/events")
async def events(request: Request, job: str | None = None):
    async def gen():
        last = None
        while True:
            if await request.is_disconnected():
                break
            snap = [t.public() for t in _tasks.values() if (job is None or t.job == job) and (t.state in ("queued", "running") or (time.time() - (t.finished or 0) < 5))]
            s = json.dumps(snap)
            if s != last:
                yield f"data: {s}\n\n"
                last = s
            await asyncio.sleep(0.35)
    return StreamingResponse(gen(), media_type="text/event-stream")


# ----------------------------------------------------------------------------------------------- projects
@app.get("/api/jobs")
def list_jobs():
    out = []
    if C.JOBS.exists():
        for d in sorted(C.JOBS.iterdir(), reverse=True):
            m = _r(d / "meta.json")
            if m:
                out.append({"id": m["id"], "name": m.get("name"), "created": m.get("created"), "state": m.get("state"), "frames": m.get("n_frames", 0)})
    return out


@app.post("/api/jobs")
async def upload(file: UploadFile = File(...), preset: str = Form("balanced"), start: float = Form(0.0), duration: float = Form(0.0),
                 stride: int = Form(1), max_frames: int = Form(450)):
    if disk_free_gb() < MIN_FREE_GB:
        raise HTTPException(507, f"less than {MIN_FREE_GB} GB of free disk space")
    name = Path(file.filename or "upload.mp4").name
    if Path(name).suffix.lower() not in video.ALLOWED_EXT:
        raise HTTPException(415, "unsupported file type (use MP4, MOV, M4V, WebM or MKV)")
    if preset not in PRESETS:
        raise HTTPException(400, "unknown preset")
    C.JOBS.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=C.JOBS, suffix=Path(name).suffix)
    size = 0
    with open(fd, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                f.close()
                Path(tmp).unlink(missing_ok=True)
                raise HTTPException(413, "file too large")
            f.write(chunk)
    try:
        j = Job.create(Path(tmp), name, move=True)
    except video.IngestError as e:
        Path(tmp).unlink(missing_ok=True)
        raise HTTPException(422, scrub(e))
    params = {"preset": preset, "start": max(0.0, start), "duration": max(0.0, duration), "stride": int(np.clip(stride, 1, 8)),
              "max_frames": int(np.clip(max_frames, 8, 900))}
    t = submit("ingest", j.id, lambda say, cancel: get_job(j.id).ingest(say=say, cancel=cancel, **params), params)
    return {"job": j.public(), "task": t}


@app.get("/api/jobs/{jid}")
def job_info(jid: str):
    return get_job(jid).public()


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    j = get_job(jid)
    if any(t.job == jid and t.state in ("queued", "running") for t in _tasks.values()):
        raise HTTPException(409, "project has running tasks")
    with _jlock:
        _jobs.pop(jid, None)
    shutil.rmtree(j.dir)
    return {"deleted": jid}


@app.post("/api/jobs/{jid}/ingest")
def reingest(jid: str, body: dict):
    j = get_job(jid)
    params = {"preset": body.get("preset", "balanced"), "start": float(body.get("start", 0)), "duration": float(body.get("duration", 0)),
              "stride": int(np.clip(body.get("stride", 1), 1, 8)), "max_frames": int(np.clip(body.get("max_frames", 450), 8, 900))}
    if params["preset"] not in PRESETS:
        raise HTTPException(400, "unknown preset")
    return submit("ingest", jid, lambda say, cancel: j.ingest(say=say, cancel=cancel, **params), params)


def _jpeg(img, q=88, w=None):
    if w and img.shape[1] > w:
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return Response(b.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


def _png(mask_or_img):
    ok, b = cv2.imencode(".png", mask_or_img)
    return Response(b.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{jid}/frame/{t}")
def frame(jid: str, t: int, kind: str = "orig", run: str | None = None, w: int | None = None, layer: str = "all"):
    j = get_job(jid)
    T = len(j.frames)
    if not 0 <= t < T:
        raise HTTPException(404, "frame out of range")
    if kind == "orig":
        return _jpeg(j.frames[t], w=w)
    if kind == "mask":
        if not (j.dir / "masks" / "final.npz").exists():
            raise HTTPException(409, "masks not built")
        return _jpeg(render.mask_overlay(j, t), w=w)
    if run is None:
        raise HTTPException(400, "run required")
    if not (j.run_dir(run) / "prov" / f"{t:05d}.npz").exists():
        raise HTTPException(404, "frame not reconstructed")
    if kind == "env" and layer not in ("all", *render.ENV_KEYS):
        raise HTTPException(422, "layer must be all, person, shadow, surface, persist or manual")
    f = {"out": lambda: j.out_frame(run, t), "reality": lambda: render.reality_map(j, run, t),
         "conf": lambda: render.confidence_map(j, run, t), "source": lambda: render.source_map(j, run, t),
         "pure": lambda: render.pure_view(j, run, t), "env": lambda: render.env_overlay(j, run, t, layer),
         "plate": lambda: render.clean_plate_preview(j, run, t)}.get(kind)
    if f is None:
        raise HTTPException(400, "unknown kind")
    return _jpeg(f(), w=w)


# ----------------------------------------------------------------------------------------------- selection
@app.post("/api/jobs/{jid}/objects")
def set_object(jid: str, body: dict):
    j = get_job(jid)
    oid = int(body.get("id") or (max([o["id"] for o in j.objects()["objects"]] or [0]) + 1))
    role = body.get("role", "remove")
    if role not in ("remove", "protect"):
        raise HTTPException(400, "role must be remove or protect")
    prompts = []
    for p in body.get("prompts", []):
        fr = int(p["frame"])
        if not 0 <= fr < len(j.frames):
            raise HTTPException(400, "prompt frame out of range")
        pts = [[float(a), float(b)] for a, b in (p.get("points") or [])][:40]
        labels = [int(bool(x)) for x in (p.get("labels") or [])][: len(pts)]
        box = [float(v) for v in p["box"]] if p.get("box") else None
        prompts.append({"frame": fr, "points": pts, "labels": labels, "box": box, "brush": bool(p.get("brush"))})
    obj = {"id": oid, "role": role, "label": str(body.get("label") or f"{role} {oid}")[:40], "prompts": prompts}
    j.set_object(obj)
    return obj


@app.delete("/api/jobs/{jid}/objects/{oid}")
def del_object(jid: str, oid: int):
    get_job(jid).delete_object(oid)
    return {"deleted": oid}


@app.post("/api/jobs/{jid}/auto_people")
def set_auto(jid: str, body: dict):
    j = get_job(jid)
    o = j.objects()
    o["auto_people"] = bool(body.get("enabled"))
    j.save_objects(o)
    return {"auto_people": o["auto_people"]}


_seg_lock = threading.Lock()


@app.post("/api/jobs/{jid}/preview")
def preview(jid: str, body: dict):
    """Instant single-frame mask for the prompts of one object on one frame."""
    from . import segment
    j = get_job(jid)
    fr = int(body["frame"])
    pts = body.get("points") or []
    prompt = {"points": pts, "labels": body.get("labels") or [1] * len(pts), "box": body.get("box")}
    if not pts and not prompt["box"]:
        raise HTTPException(400, "no prompt")
    if not _seg_lock.acquire(timeout=30):
        raise HTTPException(503, "segmenter busy")
    try:
        t0 = time.perf_counter()
        m = segment.preview(j.frames[fr], prompt)
        ms = round(1000 * (time.perf_counter() - t0))
    finally:
        _seg_lock.release()
    ok, b = cv2.imencode(".png", m.astype(np.uint8) * 255)
    return {"mask": "data:image/png;base64," + base64.b64encode(b.tobytes()).decode(), "area": round(float(m.mean()), 5), "ms": ms}


@app.post("/api/jobs/{jid}/brush")
def brush(jid: str, body: dict):
    """Store a corrected mask (from the brush editor) for one object on one frame; it becomes a mask prompt for tracking."""
    j = get_job(jid)
    oid, fr = int(body["id"]), int(body["frame"])
    data = body["png"].split(",", 1)[-1]
    m = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_GRAYSCALE)
    H, W = j.frames[0].shape[:2]
    if m is None:
        raise HTTPException(400, "bad mask image")
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    p = j.brush_path(oid, fr)
    p.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(p), ((m > 127) * 255).astype(np.uint8))
    o = j.objects()
    for x in o["objects"]:
        if x["id"] == oid:
            x["prompts"] = [q for q in x["prompts"] if q["frame"] != fr] + [{"frame": fr, "points": [], "labels": [], "box": None, "brush": True}]
    j.save_objects(o)
    return {"ok": True}


@app.get("/api/jobs/{jid}/objmask/{oid}/{t}")
def objmask(jid: str, oid: int, t: int):
    j = get_job(jid)
    m = j.object_mask(oid)
    if m is None:
        raise HTTPException(404, "not tracked")
    return _png((m[t] * 255).astype(np.uint8))


@app.get("/api/jobs/{jid}/tracks")
def tracks(jid: str):
    j = get_job(jid)
    return {"track": _r(j.dir / "masks" / "track.json"), "people": _r(j.dir / "masks" / "people.json"), "final": _r(j.dir / "masks" / "final.json")}


@app.post("/api/jobs/{jid}/track")
def track(jid: str, body: dict | None = None):
    j = get_job(jid)
    oids = (body or {}).get("ids")
    return submit("track", jid, lambda say, cancel: (j.track(oids, say=say, cancel=cancel), j.build_masks())[0], {"ids": oids})


@app.post("/api/jobs/{jid}/people")
def people(jid: str, body: dict | None = None):
    j = get_job(jid)
    stride = int(np.clip((body or {}).get("stride", 1), 1, 6))
    return submit("people", jid, lambda say, cancel: (j.auto_people(stride, say=say, cancel=cancel), j.build_masks())[0], {"stride": stride})


@app.post("/api/jobs/{jid}/masks")
def masks(jid: str, body: dict | None = None):
    j = get_job(jid)
    b = body or {}
    return j.build_masks(b.get("remove_dilate"), b.get("exclude_dilate"), int(b.get("temporal", 1)))


# ----------------------------------------------------------------------------------------------- processing
def _cfg(body):
    """Engine config from a request: engine "memory" (Phase II default) or "v1"; preset fast | balanced | cinematic."""
    from .memory import MemoryConfig
    preset = body.get("preset") or "balanced"
    p = PRESETS.get(preset, PRESETS["balanced"])
    if body.get("engine", "memory") == "v1":
        base = dict(p["recon"])
        allowed = set(ReconConfig().dict())
        for k, v in (body.get("overrides") or {}).items():
            if k in allowed:
                base[k] = v
        if body.get("fallback") in ("none", "interpolate", "lama"):
            base["fallback"] = body["fallback"]
        return ReconConfig(**base)
    base = dict(p["memory"])
    allowed = set(MemoryConfig().dict())
    for k, v in (body.get("overrides") or {}).items():
        if k in allowed:
            base[k] = v
    return MemoryConfig(**base)


def _mode(body):
    m = body.get("mode", "pure")
    if m not in ("pure", "hybrid"):
        raise HTTPException(422, "mode must be pure or hybrid")
    return m


def get_job_preset(body):
    return "balanced"


@app.post("/api/jobs/{jid}/analyze")
def analyze(jid: str):
    j = get_job(jid)
    return submit("analyze", jid, lambda say, cancel: j.analyze(say=say), {})


def _recon(j, cfg, b, say, cancel, mode, fr):
    """HYBRID reuses the evidence pass of the newest PURE run with the same settings (deterministic, so identical);
    reconstruct() re-checks engine, settings, masks and geometry and refuses a mismatch, which falls back to a full pass."""
    lab = str(b.get("label", ""))[:60]
    cands = [fr] if fr else []
    if not fr and mode == "hybrid" and b.get("reuse", True):
        cands = [r["id"] for r in reversed(j.runs()) if r.get("complete") and r.get("config") == cfg.dict()
                 and (j.summary(r["id"]) or {}).get("mode") == "pure"][:1]
    for c in cands:
        try:
            return j.reconstruct(cfg, label=lab, say=say, cancel=cancel, mode=mode, from_run=c)
        except ValueError:
            if fr:
                raise
    return j.reconstruct(cfg, label=lab, say=say, cancel=cancel, mode=mode)


@app.post("/api/jobs/{jid}/reconstruct")
def reconstruct(jid: str, body: dict | None = None):
    j = get_job(jid)
    b = body or {}
    cfg = _cfg(b)
    mode = _mode(b)
    fr = b.get("from_run")
    if fr is not None:
        fr = str(fr)
        if fr not in [r["id"] for r in j.runs()]:
            raise HTTPException(404, "from_run not found")

    def fn(say, cancel):
        if not (j.dir / "masks" / "final.npz").exists():
            j.build_masks()
        if not (j.dir / "geometry.json").exists():
            say(stage="analysing camera motion")
            j.analyze(say=say)
        return _recon(j, cfg, b, say, cancel, mode, fr)
    return submit("reconstruct", jid, fn, {"config": cfg.dict(), "label": b.get("label", ""), "mode": mode})


@app.post("/api/jobs/{jid}/process")
def process(jid: str, body: dict | None = None):
    """One-click workflow: track selections (if needed) -> people (if enabled) -> masks -> geometry -> reconstruction."""
    j = get_job(jid)
    b = body or {}
    cfg = _cfg(b)
    mode = _mode(b)

    def fn(say, cancel):
        objs = j.objects()
        need = [o["id"] for o in objs["objects"] if not (j.dir / "masks" / f"obj_{o['id']}.npz").exists()]
        if need:
            j.track(need, say=say, cancel=cancel)
        if objs.get("auto_people") and not (j.dir / "masks" / "people.npz").exists():
            j.auto_people(int(b.get("people_stride", 1)), say=say, cancel=cancel)
        if not objs["objects"] and not objs.get("auto_people"):
            raise ValueError("select at least one object, or enable automatic people removal")
        j.build_masks()
        say(stage="analysing camera motion", done=0, total=0)
        j.analyze(say=say)
        return _recon(j, cfg, b, say, cancel, mode, None)
    return submit("process", jid, fn, {"config": cfg.dict(), "mode": mode})


# ----------------------------------------------------------------------------------------------- Phase III
def _ensure_inputs(j, say, cancel=lambda: False):
    """Track untracked selections, detect people if enabled, and rebuild masks / camera analysis only when their
    inputs are newer than them (the one-click path for CLEAN PLATE, AUTO and the scene classification)."""
    objs = j.objects()
    need = [o["id"] for o in objs["objects"] if not (j.dir / "masks" / f"obj_{o['id']}.npz").exists()]
    if need:
        j.track(need, say=say, cancel=cancel)
    if objs.get("auto_people") and not (j.dir / "masks" / "people.npz").exists():
        j.auto_people(1, say=say, cancel=cancel)
    if not objs["objects"] and not objs.get("auto_people"):
        raise ValueError("select at least one object, or enable automatic people removal")
    fin, geo = j.dir / "masks" / "final.npz", j.dir / "geometry.json"
    srcs = [f for f in (j.dir / "masks").glob("obj_*.npz")] + [j.dir / "masks" / "people.npz"]
    newest = max((f.stat().st_mtime for f in srcs if f.exists()), default=0)
    if not fin.exists() or fin.stat().st_mtime < newest:
        j.build_masks()
    if not geo.exists() or geo.stat().st_mtime < fin.stat().st_mtime:
        say(stage="analysing camera motion", done=0, total=0)
        j.analyze(say=say)


@app.post("/api/jobs/{jid}/prepare")
def prepare(jid: str):
    """Selections -> masks -> camera analysis, without reconstructing (so the scene can be classified first)."""
    j = get_job(jid)
    return submit("prepare", jid, lambda say, cancel: _ensure_inputs(j, say, cancel), {})


@app.get("/api/jobs/{jid}/scene")
def scene(jid: str, refresh: bool = False):
    """Camera classification per shot, clean-plate availability timeline and the AUTO recommendation (cached per
    masks + geometry)."""
    from .scene import classify_job
    j = get_job(jid)
    if not (j.dir / "geometry.json").exists() or not (j.dir / "masks" / "final.npz").exists():
        raise HTTPException(409, "build masks and analyse the camera first")
    sig = j.inputs_sig()
    cp = j.dir / "scene.json"
    c = _r(cp) if cp.exists() else None
    if c and c.get("inputs_sig") == sig and not refresh:
        return c
    with _seg_lock:
        out = classify_job(j)
    out["inputs_sig"] = sig
    _w(cp, out)
    return out


def _base_for_clean(j, allow_generated, say, cancel):
    """A complete temporal run of the same masks to fill person pixels without a clean plate: PURE (observed only) or,
    if generated pixels are allowed, HYBRID. Reused when one exists, otherwise computed first."""
    from .memory import MemoryConfig
    sig = j.inputs_sig()
    want = "hybrid" if allow_generated else "pure"
    for r in reversed(j.runs()):
        s_ = j.summary(r["id"]) or {}
        if s_.get("complete") and s_.get("engine") == "memory" and s_.get("mode") == want and s_.get("inputs_sig") == sig:
            return r["id"]
    cfg = MemoryConfig(**PRESETS["balanced"]["memory"])
    say(stage="temporal fallback pass (PURE)")
    pure = next((r["id"] for r in reversed(j.runs()) if (j.summary(r["id"]) or {}).get("complete")
                 and (j.summary(r["id"]) or {}).get("engine") == "memory" and (j.summary(r["id"]) or {}).get("mode") == "pure"
                 and (j.summary(r["id"]) or {}).get("inputs_sig") == sig and (j.summary(r["id"]) or {}).get("config") == cfg.dict()), None)
    if pure is None:
        pure = j.reconstruct(cfg, label="PURE (fallback for CLEAN PLATE)", say=say, cancel=cancel, mode="pure")
    if want == "pure":
        return pure
    return j.reconstruct(cfg, label="HYBRID (fallback for CLEAN PLATE)", say=say, cancel=cancel, mode="hybrid", from_run=pure)


def _plate_cfg(b):
    from .cleanplate import PlateConfig
    kw = {"env": bool(b.get("env", True))}
    ms = b.get("manual_sources") or []
    if ms:
        kw["manual_sources"] = sorted({int(x) for x in ms})[:64]
    allowed = set(PlateConfig().dict()) - {"manual_sources", "env"}
    for k, v in (b.get("overrides") or {}).items():
        if k in allowed:
            kw[k] = type(getattr(PlateConfig(), k))(v)
    return PlateConfig(**kw)


@app.post("/api/jobs/{jid}/cleanplate")
def cleanplate(jid: str, body: dict | None = None):
    """CLEAN PLATE run. body: env (default true), allow_generated (HYBRID fallback for pixels without a plate; default
    false = PURE fallback, unresolved stays marked), manual_sources [frame...] (only these moments), label."""
    j = get_job(jid)
    b = body or {}
    cfg = _plate_cfg(b)

    def fn(say, cancel):
        _ensure_inputs(j, say, cancel)
        base = _base_for_clean(j, bool(b.get("allow_generated")), say, cancel)
        lab = str(b.get("label") or ("CLEAN PLATE + ENV" if cfg.env else "CLEAN PLATE"))[:60]
        return j.clean_plate(cfg, label=lab, base_run=base, say=say, cancel=cancel)
    return submit("cleanplate", jid, fn, {"config": cfg.dict(), "allow_generated": bool(b.get("allow_generated"))})


@app.post("/api/jobs/{jid}/auto")
def auto(jid: str, body: dict | None = None):
    """AUTO: classify the camera, then run what the classification recommends (CLEAN PLATE, PURE or HYBRID)."""
    from .memory import MemoryConfig
    from .scene import classify_job
    j = get_job(jid)
    b = body or {}

    def fn(say, cancel):
        _ensure_inputs(j, say, cancel)
        say(stage="classifying the camera")
        rec = classify_job(j, allow_generated=bool(b.get("allow_generated")))
        r = rec["recommendation"]
        if r["engine"] == "cleanplate":
            base = _base_for_clean(j, bool(b.get("allow_generated")), say, cancel)
            from .cleanplate import PlateConfig
            return j.clean_plate(PlateConfig(env=r["env"]), label="AUTO · CLEAN PLATE" + (" + ENV" if r["env"] else ""), base_run=base,
                                 say=say, cancel=cancel)
        cfg = MemoryConfig(**PRESETS[r["preset"]]["memory"])
        return _recon(j, cfg, {"label": f"AUTO · {r['engine'].upper()} {r['preset']}"}, say, cancel, r["engine"], None)
    return submit("auto", jid, fn, {"allow_generated": bool(b.get("allow_generated"))})


@app.get("/api/jobs/{jid}/affected")
def affected_get(jid: str):
    return {"regions": _r(get_job(jid).dir / "masks" / "affected.json", []) or []}


@app.post("/api/jobs/{jid}/affected")
def affected_set(jid: str, body: dict):
    """Manual affected regions for CLEAN PLATE: {"regions": [{"start", "end", "polygon": [[x, y], ...]}]} in
    processing px. Replaces the list; an empty list clears it."""
    j = get_job(jid)
    regs = []
    H, W = j.frames[0].shape[:2]
    T = len(j.frames)
    for it in (body.get("regions") or [])[:32]:
        poly = [[float(np.clip(x, 0, W - 1)), float(np.clip(y, 0, H - 1))] for x, y in (it.get("polygon") or [])][:200]
        if len(poly) < 3:
            raise HTTPException(422, "a region needs a polygon with at least 3 points")
        a = int(np.clip(int(it.get("start", 0)), 0, T))
        e = int(np.clip(int(it.get("end", T)), a + 1, T))
        regs.append({"start": a, "end": e, "polygon": poly})
    (j.dir / "masks").mkdir(exist_ok=True)
    _w(j.dir / "masks" / "affected.json", regs)
    return {"regions": regs}


@app.get("/api/jobs/{jid}/runs/{rid}")
def run_summary(jid: str, rid: str):
    s = get_job(jid).summary(rid)
    if not s:
        raise HTTPException(404)
    return s


@app.delete("/api/jobs/{jid}/runs/{rid}")
def run_delete(jid: str, rid: str):
    j = get_job(jid)
    d = j.run_dir(rid)
    if not d.exists():
        raise HTTPException(404)
    shutil.rmtree(d)
    return {"deleted": rid}


@app.get("/api/jobs/{jid}/runs/{rid}/inspect")
def inspect(jid: str, rid: str, t: int, x: float, y: float):
    j = get_job(jid)
    if not (j.run_dir(rid) / "prov" / f"{t:05d}.npz").exists():
        raise HTTPException(404, "frame not reconstructed")
    return j.inspect(rid, t, x, y)


@app.get("/api/jobs/{jid}/runs/{rid}/frameinfo/{t}")
def frameinfo(jid: str, rid: str, t: int):
    return get_job(jid).frame_info(rid, t)


@app.post("/api/jobs/{jid}/runs/{rid}/timemachine/{t}")
def timemachine(jid: str, rid: str, t: int):
    j = get_job(jid)
    with _seg_lock:
        return render.time_machine(j, rid, t)


@app.post("/api/jobs/{jid}/runs/{rid}/plate/{t}")
def plate(jid: str, rid: str, t: int):
    j = get_job(jid)
    if not 0 <= t < len(j.frames):
        raise HTTPException(404, "frame out of range")
    with _seg_lock:
        try:
            return render.plate_image(j, rid, t)
        except ValueError as e:
            raise HTTPException(409, str(e))


@app.get("/api/jobs/{jid}/runs/{rid}/tm/{t}/{name}")
def tm_image(jid: str, rid: str, t: int, name: str):
    j = get_job(jid)
    safe_name(name, ".jpg")
    p = j.run_dir(rid) / "tm" / (name if name.startswith("plate_") else f"{t:05d}/{name}")
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


# ----------------------------------------------------------------------------------------------- geometry
@app.get("/api/jobs/{jid}/geometry")
def geometry(jid: str):
    g = _r(get_job(jid).dir / "geometry.json")
    if not g:
        raise HTTPException(404, "not analysed")
    g.pop("chain", None)
    return g


@app.get("/api/jobs/{jid}/geometry/matches/{t}")
def g_matches(jid: str, t: int, k: int = 5):
    img, info = render.matches_image(get_job(jid), t, int(np.clip(k, 1, 60)))
    r = _jpeg(img, w=1600)
    r.headers["X-Info"] = json.dumps(info)
    return r


@app.get("/api/jobs/{jid}/geometry/residual/{t}")
def g_residual(jid: str, t: int, k: int = 10):
    img, info = render.residual_image(get_job(jid), t, int(np.clip(k, 1, 120)))
    r = _jpeg(img, w=1800)
    r.headers["X-Info"] = json.dumps(info)
    return r


@app.get("/api/jobs/{jid}/geometry/flow/{t}")
def g_flow(jid: str, t: int, k: int = 1):
    img, info = render.flow_image(get_job(jid), t, int(np.clip(k, 1, 30)))
    r = _jpeg(img)
    r.headers["X-Info"] = json.dumps(info)
    return r


@app.post("/api/jobs/{jid}/geometry/mosaic")
def g_mosaic(jid: str):
    j = get_job(jid)
    img, info = render.mosaic(j)
    if img is not None:
        cv2.imwrite(str(j.dir / "mosaic.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (j.dir / "mosaic.json").write_text(json.dumps(info))
    return info


@app.get("/api/jobs/{jid}/geometry/mosaic.jpg")
def g_mosaic_img(jid: str):
    p = get_job(jid).dir / "mosaic.jpg"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------------------------- exports
@app.post("/api/jobs/{jid}/runs/{rid}/export")
def export(jid: str, rid: str, body: dict | None = None):
    j = get_job(jid)
    b = body or {}
    res = b.get("resolution", "native")
    if res not in ("native", "processing"):
        raise HTTPException(400)
    crf = int(np.clip(b.get("crf", 18), 12, 32))
    un = b.get("unresolved", "checker")
    if un not in ("checker", "original"):
        raise HTTPException(422, "unresolved must be checker or original")
    edge = b.get("edge", "bg")
    if edge not in ("bg", "hard"):
        raise HTTPException(422, "edge must be bg or hard")
    return submit("export", jid, lambda say, cancel: render.export_clean(j, rid, res, crf, bool(b.get("audio", True)), say=say, cancel=cancel,
                                                                         unresolved=un, edge=edge),
                  {"run": rid, "resolution": res, "crf": crf, "unresolved": un, "edge": edge})


@app.post("/api/jobs/{jid}/runs/{rid}/diagnostic")
def diagnostic(jid: str, rid: str, body: dict):
    j = get_job(jid)
    kind = body.get("kind")
    if kind not in ("side_by_side", "masks", "reality", "confidence", "sources", "quad"):
        raise HTTPException(400)
    return submit("diagnostic", jid, lambda say, cancel: render.export_diagnostic(j, rid, kind, say=say, cancel=cancel), {"run": rid, "kind": kind})


@app.get("/api/jobs/{jid}/files/{folder}/{name}")
def download(jid: str, folder: str, name: str):
    j = get_job(jid)
    if folder not in ("exports", "diagnostics"):
        raise HTTPException(400)
    safe_name(name, ".mp4")
    p = j.dir / folder / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4", filename=name)


@app.get("/api/jobs/{jid}/diagnostics")
def list_diag(jid: str):
    d = get_job(jid).dir / "diagnostics"
    return sorted(p.name for p in d.glob("*.mp4")) if d.exists() else []


# ----------------------------------------------------------------------------------------------- benchmarks
@app.get("/api/bench")
def bench_list():
    out, comp = [], []
    if C.BENCH.exists():
        for d in sorted(C.BENCH.iterdir()):
            r = _r(d / "results.json")
            if r:
                (comp if "engines" in r["meta"] else out).append({"tag": d.name, "meta": r["meta"], "rows": len(r["rows"]),
                                                                  "videos": sorted(p.stem for p in d.glob("*.mp4") if not p.stem.endswith(".web"))})
    comp.sort(key=lambda c: c["meta"].get("created", ""))     # oldest first; the dashboard opens the final round
    davis = [(_r(p) or {}) | {"file": p.name, "_m": p.stat().st_mtime} for p in (C.BENCH / "davis").glob("*.json")] if (C.BENCH / "davis").exists() else []
    davis.sort(key=lambda d: (-len(d.get("rows") or []), -d["_m"]))  # full evaluations first, smoke tests last
    davis = [{k: v for k, v in d.items() if k != "_m"} for d in davis]
    from . import bench, synth
    return {"scenes": list(synth.SCENARIOS), "methods": list(bench.METHODS), "synthetic": out, "composite": comp, "davis": [{k: v for k, v in d.items() if k != "rows"} | {"rows": d.get("rows", [])} for d in davis]}


@app.get("/api/bench/{tag}")
def bench_get(tag: str):
    if not SAFE_NAME.fullmatch(tag) or ".." in tag:
        raise HTTPException(400)
    r = _r(C.BENCH / tag / "results.json")
    if not r:
        raise HTTPException(404)
    return r


@app.get("/api/bench/{tag}/file/{name}")
def bench_file(tag: str, name: str):
    if not SAFE_NAME.fullmatch(tag) or ".." in tag:
        raise HTTPException(400)
    safe_name(name, "")
    p = C.BENCH / tag / name
    if not p.exists():
        raise HTTPException(404)
    if p.suffix == ".mp4":
        # benchmark videos are written with OpenCV's mp4v codec; browsers need H.264: transcode once, cache next to it
        web = p.with_name(p.stem + ".web.mp4")
        if not web.exists() or web.stat().st_mtime < p.stat().st_mtime:
            import subprocess
            from .video import FFMPEG
            tmp = web.with_name(web.stem + ".part.mp4")
            subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-y", "-i", str(p), "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True, timeout=300)
            tmp.replace(web)
        return FileResponse(web, media_type="video/mp4")
    media = {"csv": "text/csv", "json": "application/json", "jpg": "image/jpeg"}.get(p.suffix[1:], "application/octet-stream")
    return FileResponse(p, media_type=media, filename=name if p.suffix != ".jpg" else None)


@app.post("/api/bench/run")
def bench_run(body: dict | None = None):
    from . import bench, synth
    b = body or {}
    scenes = [s for s in synth.SCENARIOS if not b.get("scenes") or s in b["scenes"]]
    methods = [m for m in (b.get("methods") or ["masked_median", "nearest", "xray"]) if m in bench.METHODS]
    tag = "ui-" + time.strftime("%m%d-%H%M%S")
    T = int(np.clip(b.get("T", 48), 16, 120))

    def fn(say, cancel):
        out = C.BENCH / tag
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, s in enumerate(scenes):
            if cancel():
                raise InterruptedError("cancelled")
            say(stage=f"scene {s}", done=i, total=len(scenes))
            rows += bench.run_scene(s, methods, T, out)
        meta = {"tag": tag, "T": T, "resolution": [synth.W0, synth.H0], "methods": {m: bench.METHODS[m] for m in methods},
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
        import csv
        with open(out / "results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        return tag
    return submit("benchmark", None, fn, {"scenes": scenes, "methods": methods, "T": T})


# ----------------------------------------------------------------------------------------------- frontend
if C.FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=C.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        p = C.FRONTEND_DIST / path
        if path and p.is_file() and C.FRONTEND_DIST in p.resolve().parents:
            return FileResponse(p)
        return FileResponse(C.FRONTEND_DIST / "index.html")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    a = ap.parse_args()
    C.JOBS.mkdir(parents=True, exist_ok=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
