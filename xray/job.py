"""One X-RAY project ("job"): everything for one uploaded video lives in data/jobs/<id>/.

    input.<ext>              uploaded file (never served back by path)
    meta.json                probe + processing settings + timestamps
    frames/00000.jpg         processing-resolution frames
    objects.json             selections: role (remove|protect), prompts (clicks, boxes, brush masks) per frame
    masks/obj_<id>.npz       tracked masks (bit-packed, T x H x W)
    masks/people.npz         optional automatic person masks
    masks/final.npz          removal + evidence-exclusion masks actually used
    geometry.json            shots, registration statistics, shot classification, chain transforms
    runs/<run>/out/*.jpg     reconstructed frames;  runs/<run>/prov/*.npz  per-pixel provenance
    runs/<run>/frames.json   per-frame source records;  runs/<run>/summary.json  coverage + timing
    exports/                 clean MP4 exports;  diagnostics/  separate diagnostic videos
Expensive stages are cached: changing reconstruction settings reuses frames, masks and geometry.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from . import video
from .geometry import Geometry, classify, corner_disp, detect_cuts
from .reconstruct import ReconConfig, Reconstructor

PRESETS = {
    # recon = V1 engine settings (kept for reproducing V1 runs); memory = Phase II temporal memory engine settings.
    # Measured on the synthetic and DAVIS-composite suites; see BENCHMARKS.md and docs/phase2/.
    "low_memory": dict(long_side=480, recon=dict(max_sources=6, min_sources=2, target_support=2, flow_refine=False, layers=1),
                       memory=dict(pool=4, batch=6, max_frames=48, direct=False, local=False, thin_far=True)),
    "fast": dict(long_side=640, recon=dict(max_sources=8, min_sources=3, target_support=2, flow_refine=False, layers=1),
                 memory=dict(pool=6, batch=12, max_frames=90, direct=False, local=False, thin_far=True)),
    "balanced": dict(long_side=960, recon=dict(max_sources=14, layers=3),
                     memory=dict(pool=10, max_frames=240, direct=True, local=False)),
    "cinematic": dict(long_side=1280, recon=dict(max_sources=20, min_sources=6, target_support=4, layers=3),
                      memory=dict(pool=12, max_frames=400, direct=True, local=True)),
}
PRESETS["high"] = PRESETS["cinematic"]        # V1 name, kept so existing projects and runs still resolve


def _w(p: Path, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    tmp.replace(p)


def _r(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def pack(masks: np.ndarray) -> dict:
    T, H, W = masks.shape
    return {"bits": np.packbits(masks.astype(bool), axis=-1), "shape": np.array([T, H, W])}


def unpack(npz) -> np.ndarray:
    T, H, W = npz["shape"]
    return np.unpackbits(npz["bits"], axis=-1)[..., :W].astype(bool).reshape(T, H, W)


_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


class Job:
    def __init__(self, jid: str):
        if not isinstance(jid, str) or not _JOB_ID.fullmatch(jid):     # ASCII only: no separators, dots or unicode digits
            raise ValueError("bad job id")
        self.id = jid
        self.dir = C.JOBS / jid
        self._frames = None
        self._geo = None
        self._masks = None

    # ------------------------------------------------------------------------------------------ basics
    @classmethod
    def create(cls, src: Path, name: str, move=False, link=False) -> "Job":
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        j = cls(jid)
        j.dir.mkdir(parents=True)
        ext = Path(name).suffix.lower()
        if ext not in video.ALLOWED_EXT:
            shutil.rmtree(j.dir)
            raise video.IngestError(f"unsupported file type {ext or '(none)'}")
        dst = j.dir / ("input" + ext)
        if link:                                   # CLI experiments on local footage: no copy (saves disk)
            dst.symlink_to(Path(src).resolve())
        else:
            (shutil.move if move else shutil.copyfile)(str(src), str(dst))
        try:
            info = video.probe(dst)
        except video.IngestError:
            shutil.rmtree(j.dir)
            raise
        _w(j.dir / "meta.json", {"id": jid, "name": Path(name).name[:120], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "source": info, "state": "uploaded"})
        _w(j.dir / "objects.json", {"objects": [], "auto_people": False})
        return j

    @property
    def meta(self) -> dict:
        return _r(self.dir / "meta.json", {})

    def update_meta(self, **kw):
        m = self.meta
        m.update(kw)
        _w(self.dir / "meta.json", m)

    @property
    def input(self) -> Path:
        return next(self.dir.glob("input.*"))

    def exists(self):
        return (self.dir / "meta.json").exists()

    def public(self) -> dict:
        m = self.meta
        src = m.get("source", {})
        return {"id": self.id, "name": m.get("name"), "created": m.get("created"), "state": m.get("state"),
                "source": {k: src.get(k) for k in ("display_width", "display_height", "fps", "duration", "codec", "rotation",
                                                   "audio", "hdr", "vfr_suspected", "color_transfer", "nb_frames", "size_bytes")},
                "processing": m.get("processing"), "frames": m.get("n_frames", 0), "fps": m.get("fps"),
                "timestamps": m.get("timestamps", [])[:5000], "runs": self.runs(), "exports": self.exports(),
                "has_masks": (self.dir / "masks" / "final.npz").exists(), "has_geometry": (self.dir / "geometry.json").exists(),
                "objects": self.objects()["objects"], "auto_people": self.objects().get("auto_people", False),
                "tracked": sorted(int(p.stem.split("_")[1]) for p in (self.dir / "masks").glob("obj_*.npz")) if (self.dir / "masks").exists() else []}

    # ------------------------------------------------------------------------------------------ ingest
    def ingest(self, preset="balanced", long_side=None, start=0.0, duration=0.0, stride=1, max_frames=450, say=lambda **k: None, cancel=lambda: False):
        src = self.meta["source"]
        ls = int(long_side or PRESETS[preset]["long_side"])
        fd = self.dir / "frames"
        if fd.exists():
            shutil.rmtree(fd)
        n, ts, (W, H) = video.decode(self.input, src, fd, ls, start, duration, stride, max_frames, say, cancel)
        fps = src["fps"] / stride if src["fps"] else 30.0
        if len(ts) >= 2:
            fps_measured = (len(ts) - 1) / max(1e-6, ts[-1] - ts[0])
        else:
            fps_measured = fps
        for d in ("masks", "runs"):
            if (self.dir / d).exists():
                shutil.rmtree(self.dir / d)
        (self.dir / "geometry.json").unlink(missing_ok=True)
        self.update_meta(state="ingested", n_frames=n, timestamps=[round(t, 4) for t in ts], fps=fps, fps_measured=round(fps_measured, 3),
                         processing={"preset": preset, "long_side": ls, "width": W, "height": H, "start": start, "duration": duration,
                                     "stride": stride, "max_frames": max_frames, "truncated": n >= max_frames})
        self._frames = None
        return n

    @property
    def frames(self):
        if self._frames is None:
            self._frames = video.Frames(self.dir / "frames")
        return self._frames

    # ------------------------------------------------------------------------------------------ objects
    def objects(self) -> dict:
        return _r(self.dir / "objects.json", {"objects": [], "auto_people": False})

    def save_objects(self, o):
        _w(self.dir / "objects.json", o)

    def set_object(self, obj: dict):
        o = self.objects()
        objs = [x for x in o["objects"] if x["id"] != obj["id"]]
        objs.append(obj)
        o["objects"] = sorted(objs, key=lambda x: x["id"])
        self.save_objects(o)

    def delete_object(self, oid: int):
        o = self.objects()
        o["objects"] = [x for x in o["objects"] if x["id"] != oid]
        self.save_objects(o)
        (self.dir / "masks" / f"obj_{oid}.npz").unlink(missing_ok=True)
        self._masks = None

    def brush_path(self, oid, frame):
        return self.dir / "brush" / f"obj{oid}_f{frame:05d}.png"

    def object_mask(self, oid: int):
        p = self.dir / "masks" / f"obj_{oid}.npz"
        return unpack(np.load(p)) if p.exists() else None

    # ------------------------------------------------------------------------------------------ tracking
    def track(self, oids=None, say=lambda **k: None, cancel=lambda: False):
        from . import segment
        objs = [x for x in self.objects()["objects"] if (oids is None or x["id"] in oids)]
        prompts = {}
        for x in objs:
            ps = []
            for p in x.get("prompts", []):
                q = {"frame": int(p["frame"]), "points": p.get("points") or [], "labels": p.get("labels") or [], "box": p.get("box")}
                bp = self.brush_path(x["id"], int(p["frame"]))
                if p.get("brush") and bp.exists():
                    q = {"frame": int(p["frame"]), "mask": cv2.imread(str(bp), cv2.IMREAD_GRAYSCALE) > 127}
                if q.get("mask") is not None or q["points"] or q["box"] is not None:
                    ps.append(q)
            if ps:
                prompts[x["id"]] = ps
        if not prompts:
            raise ValueError("no selection prompts to track")
        (self.dir / "masks").mkdir(exist_ok=True)
        t0 = time.perf_counter()
        res = segment.track(list(self.frames.frames), prompts, say=say, cancel=cancel)
        stats = {}
        for oid, m in res.items():
            np.savez_compressed(self.dir / "masks" / f"obj_{oid}.npz", **pack(m))
            area = m.reshape(len(m), -1).mean(1)
            stats[oid] = {"area": [round(float(a), 5) for a in area], "missing_frames": int((area == 0).sum())}
        _w(self.dir / "masks" / "track.json", {"seconds": round(time.perf_counter() - t0, 1), "objects": stats,
                                                 "model": "SAM 2.1 Hiera " + segment.SAM_DEFAULT})
        self._masks = None
        return stats

    def auto_people(self, stride=1, say=lambda **k: None, cancel=lambda: False, mode="track", key_stride=8):
        """mode "track" (Phase II default): people as persistent identities (keyframe detection + SAM 2 propagation,
        forward and backward). mode "detect": V1 behaviour, independent detection on every `stride`-th frame."""
        from . import segment
        t0 = time.perf_counter()
        if mode == "track":
            labels, info = segment.track_people(list(self.frames.frames), key_stride=key_stride, say=say, cancel=cancel)
            union = labels > 0
            counts = [int(len(np.unique(l)) - (1 if (l == 0).any() else 0)) for l in labels]
            (self.dir / "masks").mkdir(exist_ok=True)
            np.savez_compressed(self.dir / "masks" / "people.npz", **pack(union))
            np.savez_compressed(self.dir / "masks" / "people_labels.npz", labels=labels)
            _w(self.dir / "masks" / "people.json", {"seconds": round(time.perf_counter() - t0, 1), "counts": counts, "boxes": [],
                                                      "tracked": True, "tracker": info, "stride": key_stride,
                                                      "model": "Grounding DINO base (keyframes) + SAM 2.1 " + segment.SAM_DEFAULT + " propagation",
                                                      "prompt": segment.PEOPLE_PROMPT})
            self._masks = None
            return {"frames": len(labels), "mean_people": round(float(np.mean(counts)), 2), "identities": info["identities"]}
        res = segment.detect_people(list(self.frames.frames), stride=stride, say=say, cancel=cancel)
        T = len(res)
        H, W = self.frames[0].shape[:2]
        union = np.zeros((T, H, W), bool)
        labels = np.zeros((T, H, W), np.uint8)          # instance id per pixel (0 = none), needed for protect-by-instance
        counts = []
        boxes = []
        for t, (m, b, s) in enumerate(res):
            if len(m):
                union[t] = m.any(0)
                for i in np.argsort([-mm.sum() for mm in m])[:254]:   # small instances drawn last stay visible
                    labels[t][m[i]] = i + 1
            counts.append(int(len(m)))
            boxes.append([[round(float(v), 1) for v in bb] + [round(float(ss), 3)] for bb, ss in zip(b, s)])
        (self.dir / "masks").mkdir(exist_ok=True)
        np.savez_compressed(self.dir / "masks" / "people.npz", **pack(union))
        np.savez_compressed(self.dir / "masks" / "people_labels.npz", labels=labels)
        _w(self.dir / "masks" / "people.json", {"seconds": round(time.perf_counter() - t0, 1), "counts": counts, "boxes": boxes, "stride": stride,
                                                  "model": "Grounding DINO base + SAM 2.1 " + segment.SAM_DEFAULT,
                                                  "prompt": segment.PEOPLE_PROMPT})
        self._masks = None
        return {"frames": T, "mean_people": round(float(np.mean(counts)), 2)}

    def build_masks(self, remove_dilate=None, exclude_dilate=None, temporal=1):
        """Final masks. remove = (selected objects [+ all people]) minus protected subjects, dilated.
        exclude (never used as evidence) = everything selected, protected or detected as a person, dilated more."""
        T = len(self.frames)
        H, W = self.frames[0].shape[:2]
        ls = max(H, W)
        rd = int(remove_dilate if remove_dilate is not None else max(3, round(ls * 0.007)))
        ed = int(exclude_dilate if exclude_dilate is not None else max(5, round(ls * 0.011)))
        o = self.objects()
        (self.dir / "masks").mkdir(exist_ok=True)
        rem = np.zeros((T, H, W), bool)
        pro = np.zeros((T, H, W), bool)
        ex = np.zeros((T, H, W), bool)
        for x in o["objects"]:
            m = self.object_mask(x["id"])
            if m is None:
                continue
            (pro if x.get("role") == "protect" else rem)[...] |= m
        pp = self.dir / "masks" / "people.npz"
        people = unpack(np.load(pp)) if pp.exists() else None
        protected_instances = 0
        if people is not None:
            ex |= people
            if o.get("auto_people"):
                lp = self.dir / "masks" / "people_labels.npz"
                tracked = bool((_r(self.dir / "masks" / "people.json") or {}).get("tracked"))
                if lp.exists() and pro.any() and tracked:
                    # tracked identities: a person who overlaps the protected selection in a meaningful share of the
                    # frames where both exist IS the protected subject, in every frame (including frames where the
                    # click-tracked mask dropped out or covers only part of them)
                    lab = np.load(lp)["labels"]
                    ids = [i for i in np.unique(lab) if i]
                    for i in ids:
                        both = ov = 0
                        for t in range(T):
                            inst = lab[t] == i
                            if not inst.any() or not pro[t].any():
                                continue
                            both += 1
                            o_ = (inst & pro[t]).sum()
                            if o_ > 0.25 * inst.sum() or o_ > 0.25 * pro[t].sum():
                                ov += 1
                        if both and ov >= max(1, 0.3 * both):
                            pro |= lab == i
                            protected_instances += 1
                        else:
                            rem |= lab == i
                elif lp.exists() and pro.any():
                    # protection is per person, not per pixel: a detected person who substantially overlaps a protected
                    # subject IS that subject (detector masks include bags, hair, outline) -> never removed, and protected
                    lab = np.load(lp)["labels"]
                    pro0 = pro.copy()
                    for t in range(T):
                        pw = pro0[max(0, t - 2):t + 3].any(0)          # +-2 frames: survives a one-frame tracking dropout
                        for i in np.unique(lab[t]):
                            if i == 0:
                                continue
                            inst = lab[t] == i
                            ov = (inst & pw).sum()
                            if ov > 0.25 * inst.sum() or (pw.any() and ov > 0.25 * pw.sum()):
                                pro[t] |= inst
                                protected_instances += 1
                            else:
                                rem[t] |= inst
                else:
                    rem |= people
        if temporal > 0:                        # cover one-frame tracking dropouts
            r2 = rem.copy()
            for d in range(1, temporal + 1):
                r2[d:] |= rem[:-d]
                r2[:-d] |= rem[d:]
            rem = rem | (r2 & ~pro)
        k1 = np.ones((2 * rd + 1,) * 2, np.uint8)
        k2 = np.ones((2 * ed + 1,) * 2, np.uint8)
        kp = np.ones((3, 3), np.uint8)
        remove = np.zeros_like(rem)
        exclude = np.zeros_like(rem)
        for t in range(T):
            pt = cv2.dilate(pro[t].astype(np.uint8), kp).astype(bool)
            remove[t] = cv2.dilate(rem[t].astype(np.uint8), k1).astype(bool) & ~pt
            exclude[t] = cv2.dilate((rem[t] | pro[t] | ex[t]).astype(np.uint8), k2).astype(bool)
        np.savez_compressed(self.dir / "masks" / "final.npz", remove=pack(remove)["bits"], exclude=pack(exclude)["bits"], shape=np.array([T, H, W]),
                            protect=pack(pro)["bits"])
        _w(self.dir / "masks" / "final.json", {"remove_dilate_px": rd, "exclude_dilate_px": ed, "temporal": temporal,
                                                 "remove_fraction": round(float(remove.mean()), 5), "exclude_fraction": round(float(exclude.mean()), 5),
                                                 "auto_people": bool(o.get("auto_people")), "people_masks": people is not None,
                                                 "protected_person_instances": protected_instances})
        self._masks = (remove, exclude, pro)
        self._geo = None
        (self.dir / "geometry.json").unlink(missing_ok=True)
        (self.dir / "masks" / "dynamic.npz").unlink(missing_ok=True)
        return {"remove_fraction": float(remove.mean())}

    def masks(self):
        if self._masks is None:
            z = np.load(self.dir / "masks" / "final.npz")
            T, H, W = z["shape"]
            f = lambda b: np.unpackbits(b, axis=-1)[..., :W].astype(bool).reshape(T, H, W)
            self._masks = (f(z["remove"]), f(z["exclude"]), f(z["protect"]))
        return self._masks

    # ------------------------------------------------------------------------------------------ geometry
    def analyze(self, say=lambda **k: None):
        (self.dir / "masks" / "dynamic.npz").unlink(missing_ok=True)       # motion masks depend on the geometry
        remove, exclude, _ = self.masks()
        fr = list(self.frames.frames)
        t0 = time.perf_counter()
        shots, dist = detect_cuts(fr)
        geo = Geometry(fr, list(exclude), shots).build_chain(say=say)
        cls = classify(geo)
        H, W = fr[0].shape[:2]
        pairs = []
        for t in range(len(fr) - 1):
            p = geo.next[t]
            if p is None:
                pairs.append(None)
                continue
            pairs.append({"t": t, "ok": p.ok, "inliers": p.inliers, "matches": p.matches, "rms": None if not np.isfinite(p.rms) else round(p.rms, 3),
                          "reason": p.reason, "step_px": round(corner_disp(p.H, W, H), 2) if p.ok else None})
        traj = []
        for t in range(len(fr)):
            if geo.chain_ok[t]:
                c = np.array([W / 2, H / 2, 1.0])
                q = geo.chain[t] @ c
                from .geometry import roll_scale
                rr, ss = roll_scale(geo.chain[t], W, H)
                traj.append({"t": t, "x": round(float(q[0] / q[2] - W / 2), 2), "y": round(float(q[1] / q[2] - H / 2), 2),
                             "rot": round(rr, 3) if math.isfinite(rr) else None, "scale": round(ss, 4) if math.isfinite(ss) else None})
            else:
                traj.append({"t": t, "x": None, "y": None, "rot": None, "scale": None})
        g = {"seconds": round(time.perf_counter() - t0, 2), "shots": shots, "cut_scores": [round(d, 4) for d in dist],
             "static_shots": sorted(geo.static_shots), "classification": cls, "pairs": pairs, "trajectory": traj,
             "chain": [geo.chain[t].tolist() if geo.chain_ok[t] else None for t in range(len(fr))],
             "features": {"detector": "SIFT (OpenCV)", "n_features": 2500, "ratio": geo.ratio, "ransac": "USAC MAGSAC 2.0 px",
                          "min_inliers": geo.min_inliers, "max_rms_px": geo.max_rms}}
        _w(self.dir / "geometry.json", g)
        self._geo = geo
        return {"shots": len(shots), "classification": cls, "seconds": g["seconds"]}

    def geometry(self):
        if self._geo is None:
            g = _r(self.dir / "geometry.json")
            if g is None:
                self.analyze()
                return self._geo
            _, exclude, _ = self.masks()
            geo = Geometry(list(self.frames.frames), list(exclude), [tuple(s) for s in g["shots"]])
            geo.static_shots = set(g["static_shots"])
            for t, c in enumerate(g["chain"]):
                if c is not None:
                    geo.chain[t], geo.chain_ok[t] = np.array(c), True
            self._geo = geo
        return self._geo

    # ------------------------------------------------------------------------------------------ reconstruction
    def runs(self):
        d = self.dir / "runs"
        if not d.exists():
            return []
        out = []
        for r in sorted(d.iterdir()):
            s = _r(r / "summary.json")
            if s:
                out.append({"id": r.name, "label": s.get("label"), "created": s.get("created"), "config": s.get("config"),
                            "coverage": s.get("coverage"), "complete": s.get("complete", False), "seconds": s.get("seconds"),
                            "engine": s.get("engine", "v1"), "mode": s.get("mode"), "base_run": s.get("base_run")})
        return out

    def run_dir(self, rid):
        if not isinstance(rid, str) or not _RUN_ID.fullmatch(rid):
            raise ValueError("bad run id")
        return self.dir / "runs" / rid

    def dynamic(self, say=lambda **k: None):
        """Motion-based foreground masks (invalid as evidence), cached per mask build."""
        p = self.dir / "masks" / "dynamic.npz"
        remove, exclude, _ = self.masks()
        T, H, W = remove.shape
        if p.exists():
            z = np.load(p)
            return list(np.unpackbits(z["bits"], axis=-1)[..., :W].astype(bool).reshape(T, H, W))
        from .dynamic import motion_foreground
        dyn = motion_foreground(list(self.frames.frames), self.geometry(), list(exclude), say=say)
        np.savez_compressed(p, **pack(np.stack(dyn)))
        return dyn

    def attach_shadows(self, say=lambda **k: None):
        """Add cast shadows attributable to removed subjects to the removal (and exclusion) mask. Conservative:
        a dark region must touch a removed subject and must not touch a protected one. Two detectors: dark moving
        regions (short baseline, contact shadows) and soft_shadows (long baseline, wide soft shadows, exposure-normalised)."""
        from .dynamic import attached_shadows, motion_foreground, soft_shadows
        remove, exclude, pro = self.masks()
        frames = list(self.frames.frames)
        dyn, dark = motion_foreground(frames, self.geometry(), list(exclude), say=say, return_dark=True)
        soft = soft_shadows(frames, self.geometry(), list(remove), list(exclude), list(pro), say=say)
        T, H, W = remove.shape
        added = 0
        k = np.ones((5, 5), np.uint8)
        for t in range(T):
            sh = attached_shadows(dark[t], remove[t], pro[t]) | soft[t]
            if sh.any():
                sh = cv2.dilate(sh.astype(np.uint8), k).astype(bool) & ~cv2.dilate(pro[t].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                added += int((sh & ~remove[t]).sum())
                remove[t] |= sh
                exclude[t] |= sh
        z = dict(np.load(self.dir / "masks" / "final.npz"))
        z["remove"], z["exclude"] = pack(remove)["bits"], pack(exclude)["bits"]
        np.savez_compressed(self.dir / "masks" / "final.npz", **z)
        fj = _r(self.dir / "masks" / "final.json") or {}
        fj.update(shadows_attached_px=added, remove_fraction=round(float(remove.mean()), 5))
        _w(self.dir / "masks" / "final.json", fj)
        self._masks = None
        (self.dir / "masks" / "dynamic.npz").unlink(missing_ok=True)
        return {"shadow_px_added": added}

    def reconstruct(self, cfg, label="", say=lambda **k: None, cancel=lambda: False, mode="pure", from_run=None):
        """cfg: MemoryConfig (Phase II engine, default) or ReconConfig (V1). mode: pure | hybrid.
        from_run: a complete PURE run of the same engine and config; HYBRID then reuses its evidence pass (identical by
        construction) and only adds the completion."""
        from .memory import MemoryConfig, MemoryEngine
        remove, exclude, _ = self.masks()
        geo = self.geometry()
        fr = list(self.frames.frames)
        T = len(fr)
        rid = time.strftime("%H%M%S-") + uuid.uuid4().hex[:4]
        rd = self.run_dir(rid)
        (rd / "out").mkdir(parents=True)
        (rd / "prov").mkdir()
        shots = [tuple(s) for s in geo.shots]
        dyn = None
        if isinstance(cfg, MemoryConfig):
            say(stage="motion foreground")
            dyn = self.dynamic(say=say)
            rec = MemoryEngine(fr, list(remove), list(exclude), shots, geo, cfg, dynamic=dyn, fps=self.meta.get("fps", 30))
        else:
            rec = Reconstructor(fr, list(remove), list(exclude), shots, geo, cfg, fps=self.meta.get("fps", 30))
        engine = "memory" if isinstance(cfg, MemoryConfig) else "v1"
        hsh = hashlib.sha1(np.packbits(remove).tobytes())
        hsh.update(np.packbits(exclude).tobytes())
        gj = self.dir / "geometry.json"
        if gj.exists():                            # geometry content, not its timing
            g = {k: v for k, v in (_r(gj, {}) or {}).items() if k != "seconds"}
            hsh.update(json.dumps(g, sort_keys=True).encode())
        inputs_sig = hsh.hexdigest()[:16]          # everything besides cfg that determines the evidence pass
        t0 = time.perf_counter()
        infos = []
        tot = {c: 0 for c in C.CATEGORY_NAMES}
        hist = np.zeros(10, np.int64)
        src_use = np.zeros(T, np.int64)
        per_frame = []
        _w(rd / "summary.json", {"id": rid, "label": label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg.dict(), "complete": False,
                                 "engine": engine, "mode": mode})
        base = None
        if from_run:
            base = self.summary(from_run)
            if base and base.get("inputs_sig"):
                same_masks = base["inputs_sig"] == inputs_sig
            else:                                  # runs made before the signature existed
                same_masks = base and (base.get("coverage") or {}).get("hole_px_total") == int(remove.sum())
            if (mode != "hybrid" or not base or not base.get("complete") or base.get("mode") != "pure" or base.get("engine") != engine
                    or base.get("config") != cfg.dict() or not same_masks):
                shutil.rmtree(rd, ignore_errors=True)
                raise ValueError("from_run needs mode=hybrid and a complete PURE run with the same engine, settings, masks and geometry")
            src = self.run_dir(from_run)
            for sub in ("out", "prov"):
                shutil.rmtree(rd / sub)
                shutil.copytree(src / sub, rd / sub)
            infos = _r(src / "frames.json", [])
            hist = np.array(base["reliability_hist"], np.int64)
            src_use = np.array(base["source_usage"], np.int64)
            per_frame = base["per_frame"]
            say(stage="reusing the evidence pass of " + from_run, done=T, total=T)
        for t in (range(T) if base is None else ()):
            if cancel():
                _w(rd / "summary.json", {"id": rid, "label": label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg.dict(),
                                         "complete": False, "cancelled_at": t})
                raise InterruptedError("cancelled")
            r = rec.frame(t)
            cv2.imwrite(str(rd / "out" / f"{t:05d}.jpg"), r.out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            conf8 = np.where(np.isfinite(r.conf), np.clip(r.conf, 0, 1) * 254 + 1, 0).astype(np.uint8)   # 0 = n/a
            np.savez_compressed(rd / "prov" / f"{t:05d}.npz", cat=r.cat, conf=conf8, src=r.src, src2=r.src2, w01=r.w01, nobs=r.nobs,
                                sxy=np.nan_to_num(r.sxy, nan=-1).astype(np.float16))
            hole = remove[t]
            cnt = np.bincount(r.cat[hole].ravel(), minlength=len(C.CATEGORY_NAMES)) if hole.any() else np.zeros(len(C.CATEGORY_NAMES), int)
            for c in C.CATEGORY_NAMES:
                tot[c] += int(cnt[c])
            cf = r.conf[hole & np.isin(r.cat, C.OBSERVED)]
            cf = cf[np.isfinite(cf)]
            hist += np.histogram(cf, bins=10, range=(0, 1))[0]
            s_ok = r.src[hole & (r.src >= 0)]
            if s_ok.size:
                src_use += np.bincount(s_ok.ravel(), minlength=T)[:T]
            hp = max(1, int(hole.sum()))
            per_frame.append({"t": t, "hole_px": int(hole.sum()), "observed": round(float(np.isin(r.cat[hole], C.OBSERVED).sum() / hp), 4) if hole.any() else None,
                              "unresolved": round(float(np.isin(r.cat[hole], C.UNRESOLVED).sum() / hp), 4) if hole.any() else None,
                              "sources_used": r.info.get("used", 0), "ms": r.info.get("recon_ms")})
            infos.append({k: v for k, v in r.info.items() if not k.startswith("_")})
            if t % 5 == 0 or t == T - 1:
                say(stage="reconstructing", done=t + 1, total=T)
        hybrid_stats = None
        bridged = 0
        if base is None and engine == "memory" and getattr(cfg, "bridge", False):
            from .memory import bridge_gaps
            say(stage="temporal bridge", done=T, total=T)

            def bget(t):
                return cv2.imread(str(rd / "out" / f"{t:05d}.jpg")), np.load(rd / "prov" / f"{t:05d}.npz")["cat"]

            def bput(t, out, cat, fill):
                cv2.imwrite(str(rd / "out" / f"{t:05d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                p = dict(np.load(rd / "prov" / f"{t:05d}.npz"))
                p["cat"] = cat
                p["conf"] = np.where(fill, 77, p["conf"]).astype(np.uint8)          # 0.3 on the 1..255 scale
                p["src"] = np.where(fill, -1, p["src"]).astype(p["src"].dtype)
                np.savez_compressed(rd / "prov" / f"{t:05d}.npz", **p)
                infos[t]["bridged_px"] = int(fill.sum())
            bridged = bridge_gaps(T, remove, geo, shots, bget, bput, cfg.bridge_agree)
        if mode == "hybrid":
            from .plate import hybrid_fill

            def get(t):
                p = np.load(rd / "prov" / f"{t:05d}.npz")
                return cv2.imread(str(rd / "out" / f"{t:05d}.jpg")), p["cat"], None

            def put(t, out, cat, conf):
                cv2.imwrite(str(rd / "out" / f"{t:05d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                p = dict(np.load(rd / "prov" / f"{t:05d}.npz"))
                p["cat"] = cat
                p["conf"] = np.where(np.isin(cat, C.FALLBACK), 0, p["conf"]).astype(np.uint8)
                np.savez_compressed(rd / "prov" / f"{t:05d}.npz", **p)
            hybrid_stats = hybrid_fill(fr, remove, exclude, geo, shots, get, put, dynamic=dyn, method="lama", say=say, cancel=cancel)
        if mode == "hybrid" or bridged:
            # recount categories after the post-passes
            tot = {c: 0 for c in C.CATEGORY_NAMES}
            for t in range(T):
                hole = remove[t]
                if not hole.any():
                    continue
                cat = np.load(rd / "prov" / f"{t:05d}.npz")["cat"]
                cnt = np.bincount(cat[hole].ravel(), minlength=len(C.CATEGORY_NAMES))
                for c in C.CATEGORY_NAMES:
                    tot[c] += int(cnt[c])
                hp = max(1, int(hole.sum()))
                per_frame[t]["observed"] = round(float(np.isin(cat[hole], C.OBSERVED).sum() / hp), 4)
                per_frame[t]["unresolved"] = round(float(np.isin(cat[hole], C.UNRESOLVED).sum() / hp), 4)
                per_frame[t]["fallback"] = round(float(np.isin(cat[hole], C.FALLBACK).sum() / hp), 4)
        dt = time.perf_counter() - t0
        hole_tot = max(1, sum(tot.values()))
        summary = {"id": rid, "label": label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg.dict(), "complete": True,
                   "engine": engine, "mode": mode, "hybrid": hybrid_stats, "evidence_from": from_run, "inputs_sig": inputs_sig, "bridged_px": bridged if base is None else base.get("bridged_px", 0),
                   "evidence_seconds": base.get("seconds") if base else None,
                   "seconds": round(dt, 1), "fps": round(T / dt, 2), "frames": T,
                   "peak_rss_mb": round(C.peak_rss_mb(), 1),
                   "coverage": {"hole_px_total": int(sum(tot.values())),
                                "observed": round(sum(tot[c] for c in C.OBSERVED) / hole_tot, 4),
                                "unresolved": round(sum(tot[c] for c in C.UNRESOLVED) / hole_tot, 4),
                                "fallback": round(sum(tot[c] for c in C.FALLBACK) / hole_tot, 4),
                                "by_category": {C.CATEGORY_NAMES[c]: round(v / hole_tot, 5) for c, v in tot.items()}},
                   "reliability_hist": hist.tolist(), "source_usage": src_use.tolist(), "per_frame": per_frame}
        _w(rd / "frames.json", infos)
        _w(rd / "summary.json", summary)
        return rid

    # ------------------------------------------------------------------------------------------ Phase III
    def inputs_sig(self):
        remove, exclude, _ = self.masks()
        hsh = hashlib.sha1(np.packbits(remove).tobytes())
        hsh.update(np.packbits(exclude).tobytes())
        gj = self.dir / "geometry.json"
        if gj.exists():
            g = {k: v for k, v in (_r(gj, {}) or {}).items() if k != "seconds"}
            hsh.update(json.dumps(g, sort_keys=True).encode())
        return hsh.hexdigest()[:16]

    def manual_regions(self):
        """User-drawn affected regions (CLEAN PLATE): masks/affected.json = [{"start", "end", "polygon": [[x, y]...]}]
        in processing px; brush PNGs masks/affected_<k>.png may replace a polygon."""
        items = _r(self.dir / "masks" / "affected.json", []) or []
        if not items:
            return None
        H, W = self.frames[0].shape[:2]
        regs = []
        for k, it in enumerate(items):
            m = np.zeros((H, W), np.uint8)
            bp = self.dir / "masks" / f"affected_{k}.png"
            if it.get("brush") and bp.exists():
                m = (cv2.imread(str(bp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            elif it.get("polygon"):
                cv2.fillPoly(m, [np.array(it["polygon"], np.int32).reshape(-1, 2)], 1)
            regs.append((int(it.get("start", 0)), int(it.get("end", 10 ** 9)), m.astype(bool)))

        def get(t):
            out = None
            for a, b, m in regs:
                if a <= t < b:
                    out = m.copy() if out is None else (out | m)
            return out
        return get

    def clean_plate(self, cfg, label="", base_run=None, say=lambda **k: None, cancel=lambda: False):
        """Phase III CLEAN PLATE run (xray/cleanplate.py). base_run: a complete V1/PURE/HYBRID run of the same masks and
        geometry; its result fills person pixels that have no verified clean plate (with its own categories). Without
        one those pixels stay UNRESOLVED. Writes the same run layout as reconstruct() plus prov["env"]."""
        from .cleanplate import CleanPlateEngine
        remove, exclude, protect = self.masks()
        geo = self.geometry()
        fr = list(self.frames.frames)
        T = len(fr)
        sig = self.inputs_sig()
        base = None
        if base_run:
            bs = self.summary(base_run)
            if not bs or not bs.get("complete") or bs.get("inputs_sig", sig) != sig or bs.get("engine") == "cleanplate":
                raise ValueError("base_run must be a complete V1/PURE/HYBRID run of the same masks and geometry")

            def base(t):
                return self.out_frame(base_run, t), self.prov(base_run, t)
        say(stage="motion foreground")
        dyn = self.dynamic(say=say)
        rid = time.strftime("%H%M%S-") + uuid.uuid4().hex[:4]
        rd = self.run_dir(rid)
        (rd / "out").mkdir(parents=True)
        (rd / "prov").mkdir()
        mode = "clean_env" if cfg.env else "clean"
        _w(rd / "summary.json", {"id": rid, "label": label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg.dict(),
                                 "complete": False, "engine": "cleanplate", "mode": mode})
        t0 = time.perf_counter()
        try:
            eng = CleanPlateEngine(fr, list(remove), list(exclude), list(protect), dyn, geo, cfg, base=base,
                                   manual=self.manual_regions(), say=say, cancel=cancel)
            eng.run()
        except InterruptedError:
            _w(rd / "summary.json", {"id": rid, "label": label, "complete": False, "cancelled": True, "engine": "cleanplate"})
            raise
        tot = {c: 0 for c in C.CATEGORY_NAMES}
        person = {c: 0 for c in C.CATEGORY_NAMES}
        layers = {k: 0 for k in C.ENV_NAMES if k}
        src_use = np.zeros(T, np.int64)
        hist = np.zeros(10, np.int64)
        per_frame, infos = [], []
        for t in range(T):
            if cancel():
                raise InterruptedError("cancelled")
            out, p, info = eng.frame(t)
            cv2.imwrite(str(rd / "out" / f"{t:05d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            np.savez_compressed(rd / "prov" / f"{t:05d}.npz", **p)
            Q = p["env"] > 0
            cat = p["cat"]
            cnt = np.bincount(cat[Q].ravel(), minlength=len(C.CATEGORY_NAMES))
            cntp = np.bincount(cat[remove[t]].ravel(), minlength=len(C.CATEGORY_NAMES))
            for c in C.CATEGORY_NAMES:
                tot[c] += int(cnt[c])
                person[c] += int(cntp[c])
            for k in layers:
                layers[k] += int((p["env"] == k).sum())
            ok = Q & np.isin(cat, C.OBSERVED)
            hist += np.histogram((p["conf"][ok].astype(np.float32) - 1) / 254, bins=10, range=(0, 1))[0]
            s_ok = p["src"][Q & (p["src"] >= 0)]
            if s_ok.size:
                src_use += np.bincount(s_ok.ravel(), minlength=T)[:T]
            hp = max(1, int(Q.sum()))
            per_frame.append({"t": t, "hole_px": int(Q.sum()), "person_px": int(remove[t].sum()),
                              "observed": round(float(np.isin(cat[Q], C.OBSERVED).sum() / hp), 4) if Q.any() else None,
                              "clean": round(float(np.isin(cat[Q], C.CLEAN).sum() / hp), 4) if Q.any() else None,
                              "unresolved": round(float(np.isin(cat[Q], C.UNRESOLVED).sum() / hp), 4) if Q.any() else None,
                              "fallback": round(float(np.isin(cat[Q], C.FALLBACK).sum() / hp), 4) if Q.any() else None,
                              "env_px": int((Q & ~remove[t]).sum()),
                              "sources": sorted({pl["s"] for pl in info.get("plates", []) if pl.get("px")})})
            infos.append(info)
            if t % 10 == 0 or t == T - 1:
                say(stage="clean plate compositing", done=t + 1, total=T)
        dt = time.perf_counter() - t0
        n = max(1, sum(tot.values()))
        npn = max(1, sum(person.values()))
        cov = lambda d, n_: {"observed": round(sum(d[c] for c in C.OBSERVED) / n_, 4),
                             "clean_plate": round(sum(d[c] for c in C.CLEAN) / n_, 4),
                             "temporal": round(sum(d[c] for c in C.TEMPORAL) / n_, 4),
                             "unresolved": round(sum(d[c] for c in C.UNRESOLVED) / n_, 4),
                             "fallback": round(sum(d[c] for c in C.FALLBACK) / n_, 4)}
        summary = {"id": rid, "label": label, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg.dict(), "complete": True,
                   "engine": "cleanplate", "mode": mode, "base_run": base_run, "inputs_sig": sig,
                   "seconds": round(dt, 1), "fps": round(T / dt, 2), "frames": T, "discovery_seconds": eng.an.seconds,
                   "selection_seconds": eng.seconds_pass1, "influence_px": eng.r_inf,
                   "peak_rss_mb": round(C.peak_rss_mb(), 1),
                   "coverage": {"hole_px_total": int(sum(tot.values())), **cov(tot, n),
                                "by_category": {C.CATEGORY_NAMES[c]: round(v / n, 5) for c, v in tot.items()}},
                   "person_coverage": {"px": int(sum(person.values())), **cov(person, npn)},
                   "env_layers_px": {C.ENV_NAMES[k]: v for k, v in layers.items()},
                   "timeline": eng.an.timeline(),
                   "reliability_hist": hist.tolist(), "source_usage": src_use.tolist(), "per_frame": per_frame}
        _w(rd / "frames.json", infos)
        _w(rd / "summary.json", summary)
        return rid

    def summary(self, rid):
        return _r(self.run_dir(rid) / "summary.json")

    def frame_info(self, rid, t):
        fi = _r(self.run_dir(rid) / "frames.json", [])
        return fi[t] if 0 <= t < len(fi) else None

    def prov(self, rid, t):
        return np.load(self.run_dir(rid) / "prov" / f"{t:05d}.npz")

    def out_frame(self, rid, t):
        return cv2.imread(str(self.run_dir(rid) / "out" / f"{t:05d}.jpg"))

    # ------------------------------------------------------------------------------------------ inspector
    @staticmethod
    def _region_sources(fi, x, y):
        """The memory engine solves spatially separate holes as regions; a pixel's sources are its own region's."""
        regs = fi.get("regions")
        srcs = fi.get("sources", [])
        if not regs:
            return srcs
        inside = [(k, r["roi"]) for k, r in enumerate(regs) if r["roi"][0] <= y < r["roi"][1] and r["roi"][2] <= x < r["roi"][3]]
        if not inside:
            return srcs
        k = min(inside, key=lambda kr: (y - (kr[1][0] + kr[1][1]) / 2) ** 2 + (x - (kr[1][2] + kr[1][3]) / 2) ** 2)[0]
        return [s for s in srcs if s.get("region", k) == k]

    def inspect(self, rid, t, x, y):
        p = self.prov(rid, t)
        H, W = p["cat"].shape
        x, y = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        cat = int(p["cat"][y, x])
        ts = self.meta.get("timestamps", [])
        src = int(p["src"][y, x])
        src2 = int(p["src2"][y, x])
        conf = int(p["conf"][y, x])
        sx, sy = [float(v) for v in p["sxy"][y, x]]
        out = {"frame": t, "time": ts[t] if t < len(ts) else None, "x": x, "y": y, "category": C.CATEGORY_NAMES[cat], "code": cat,
               "generative_fallback": cat == C.GENERATED, "observed": cat in C.OBSERVED,
               "reliability": round((conf - 1) / 254, 3) if conf > 0 and cat in C.OBSERVED else None,
               "agreeing_observations": int(p["nobs"][y, x]) if cat in C.OBSERVED else None}
        if cat == C.LOW_CONF and src < 0:
            out["temporal_bridge"] = True
            out["blend_note"] = ("bridged: not found directly in any frame for this one frame; filled from the agreeing "
                                 "recoveries of the previous and the next frame (second-hand evidence, labelled LOW)")
        if cat in C.CLEAN and src >= 0:
            fi = self.frame_info(rid, t) or {}
            pl = next((q for q in fi.get("plates", []) if q.get("s") == src), {})
            env = int(p["env"][y, x]) if "env" in p.files else C.ENV_PERSON
            out.update(source_frame=src, source_time=ts[src] if src < len(ts) else None,
                       source_xy=[round(sx, 2), round(sy, 2)] if sx >= 0 else None,
                       source_weight=round(int(p["w01"][y, x, 0]) / 255, 3),
                       second_source=src2 if src2 >= 0 else None, second_weight=round(int(p["w01"][y, x, 1]) / 255, 3) if src2 >= 0 else None,
                       method="CLEAN PLATE · " + ("DIRECT COPY (same pixel position)" if cat == C.CLEAN_DIRECT else "REPROJECTED (shot homography)"),
                       transform="identity" if cat == C.CLEAN_DIRECT else "homography via the frame-to-frame chain",
                       clean_plate={"level": pl.get("level"), "state_error": pl.get("err"), "gain": pl.get("applied_gain", pl.get("gain")),
                                    "settled_for_frames": pl.get("stable_run"), "observed_after_contact": pl.get("post_contact"),
                                    "residual_region": bool(pl.get("residual", False))},
                       restored_layer=C.ENV_NAMES.get(env), photometric_correction="per-moment gain (median ratio on a ring, smoothed over time) + seam offset",
                       agreeing_observations=None, blended=src2 >= 0,
                       blend_note=("a genuine observation of the background at frame %d, chosen because the surroundings matched this "
                                   "frame's scene state (ring error %s levels) and the area was clean and settled there. It shows what the "
                                   "region looked like at that moment; it does not prove it looked exactly like that now." % (src, pl.get("err"))))
        elif cat in C.OBSERVED and src >= 0:
            fi = self.frame_info(rid, t) or {}
            fi = {**fi, "sources": self._region_sources(fi, x, y)}
            rec = next((s for s in fi.get("sources", []) if s.get("s") == src and s.get("status") == "used"), {})
            out.update(source_frame=src, source_time=ts[src] if src < len(ts) else None, source_xy=[round(sx, 2), round(sy, 2)] if sx >= 0 else None,
                       source_weight=round(int(p["w01"][y, x, 0]) / 255, 3),
                       second_source=src2 if src2 >= 0 else None, second_weight=round(int(p["w01"][y, x, 1]) / 255, 3) if src2 >= 0 else None,
                       transform=rec.get("method"), layer=rec.get("layer"), local_flow=rec.get("refined", False), gain=rec.get("gain"),
                       ring_error=rec.get("ring_err"))
            out["method"] = {C.DIRECT: "TEMPORAL COPY (same pixel position, no resampling)", C.WARPED: "GEOMETRIC REPROJECTION (warped, resampled)",
                             C.FUSED: "MULTI-FRAME FUSION (robust blend of agreeing observations)", C.LOW_CONF: "RECOVERED, LOW RELIABILITY"}[cat]
            out["photometric_correction"] = "per-source colour gain + seam offset diffusion"
            if rec.get("align"):
                out["transform"] = {"identity": "identity (static camera)", "chain": "homography via the frame-to-frame chain",
                                    "direct": "direct pairwise homography", "local": "APAP local warp (as-projective-as-possible)"}.get(rec["align"], rec["align"])
                out["geometric_residual_px"] = rec.get("geo_px")
            out["blended"] = cat == C.FUSED
            if cat == C.FUSED:
                out["blend_note"] = (f"blend of {out['agreeing_observations']} agreeing observations; the source shown is the one with the "
                                     "largest weight, not the only one")
        elif cat == C.ORIGINAL:
            out["method"] = "UNTOUCHED ORIGINAL PIXEL"
        else:
            out["method"] = C.CATEGORY_NAMES[cat]
        # confidence tier (interpretable categories, not calibrated probabilities)
        summ = self.summary(rid) or {}
        cfg = (summ or {}).get("config", {})
        hi, med = cfg.get("high", 0.6), cfg.get("medium", 0.4)
        rel = out.get("reliability")
        if cat == C.ORIGINAL:
            tier = None
        elif cat in (C.GENERATED, C.INTERPOLATED, C.PLATE):
            tier = "SYNTHETIC" if cat != C.PLATE else "UNVERIFIED (PLATE)"
        elif cat in C.UNRESOLVED:
            tier = "UNOBSERVED" if cat == C.UNOBSERVED else "UNRESOLVED (REJECTED)"
        elif cat == C.LOW_CONF or rel is None:
            tier = "LOW"
        else:
            tier = "HIGH" if rel >= hi else ("MEDIUM" if rel >= med else "LOW")
        out["confidence_tier"] = tier
        if "env" in p.files and "restored_layer" not in out:
            env = int(p["env"][y, x])
            if env:
                out["restored_layer"] = C.ENV_NAMES.get(env)
        out["engine"] = (summ or {}).get("engine", "v1")
        out["mode"] = (summ or {}).get("mode")
        if cat not in (C.ORIGINAL,) and cat not in C.OBSERVED:
            fi = self.frame_info(rid, t) or {}
            fi = {**fi, "sources": self._region_sources(fi, x, y)}
            rej = [s for s in fi.get("sources", []) if str(s.get("status", "")).startswith("rejected") or s.get("status") == "no geometry"]
            out["unresolved_reason"] = {
                C.UNOBSERVED: "no frame of this shot showed this background without an excluded object in front of it",
                C.UNRELIABLE: "observations existed but were rejected (surroundings did not match, the geometry did not fit, "
                              "the observations disagreed, or support was too weak)",
            }.get(cat, fi.get("unresolved_reason"))
            out["rejected_sources"] = [{k: v for k, v in s.items() if k in ("s", "dt", "status", "ring_err", "geo_px", "align")} for s in rej[:10]]
            out["rejected_total"] = len(rej)
        return out

    def exports(self):
        d = self.dir / "exports"
        return sorted(p.name for p in d.glob("*.mp4")) if d.exists() else []
