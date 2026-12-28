"""Interactive segmentation and temporal tracking.

  SAM 2.1 Hiera base+ (Apache-2.0, facebook/sam2.1-hiera-base-plus) via Hugging Face transformers:
      click / box / mask prompts -> masks, propagated forward AND backward through the clip.
  Grounding DINO base (Apache-2.0, IDEA-Research/grounding-dino-base): text "person" -> boxes, used only by the
      optional automatic "all people" mode; SAM 2 turns each box into a mask.

Long clips are tracked in chunks; the last mask of a chunk seeds the next chunk, so memory stays bounded.
Weights are loaded from the local models/ directory only (never downloaded at runtime).
"""
from __future__ import annotations

import gc
import threading
import time

import cv2
import numpy as np
import torch

from .config import MODELS

import os

SAM_VARIANTS = {"tiny": "sam2.1-hiera-tiny", "small": "sam2.1-hiera-small", "base-plus": "sam2.1-hiera-base-plus"}
SAM_DEFAULT = os.environ.get("XRAY_SAM", "small")
SAM_DIR = MODELS / SAM_VARIANTS["base-plus"]
DINO_DIR = MODELS / "grounding-dino-base"
_lock = threading.RLock()
_cache: dict = {}


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sam_dir(variant=None):
    return MODELS / SAM_VARIANTS[variant or SAM_DEFAULT]


def available():
    return {"sam2": (sam_dir() / "model.safetensors").exists(), "sam2_variant": SAM_DEFAULT,
            "sam2_variants": {k: (MODELS / v / "model.safetensors").exists() for k, v in SAM_VARIANTS.items()}, "grounding_dino": (DINO_DIR / "model.safetensors").exists(), "device": device()}


def _sam(variant=None):
    variant = variant or SAM_DEFAULT
    with _lock:
        key = "sam:" + variant
        if key not in _cache:
            for k in [k for k in _cache if k.startswith("sam:")]:
                del _cache[k]                                   # keep one tracker in memory
            from transformers import Sam2VideoModel, Sam2VideoProcessor
            dev = device()
            t = time.perf_counter()
            d = sam_dir(variant)
            from .config import require_model
            require_model(d / "model.safetensors", f"SAM 2.1 ({variant})", "" if variant == "small" else f"--sam {variant}")
            proc = Sam2VideoProcessor.from_pretrained(d)
            dt = torch.float16 if dev in ("mps", "cuda") else torch.float32   # fp16: 2x faster on M4, same DAVIS J
            model = Sam2VideoModel.from_pretrained(d).to(dev, dtype=dt).eval()
            model._xray_dtype = dt
            _cache[key] = (model, proc, dev, round(time.perf_counter() - t, 2))
        return _cache[key]


def release():
    with _lock:
        _cache.clear()
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _rgb(frames_bgr):
    return [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]


def _add_prompts(proc, sess, frame_idx, obj_id, p, size):
    kw = {}
    if p.get("mask") is not None:
        kw["input_masks"] = [p["mask"].astype(np.float32)]
    else:
        if p.get("points"):
            kw["input_points"] = [[[list(map(float, q)) for q in p["points"]]]]
            kw["input_labels"] = [[[int(l) for l in p["labels"]]]]
        if p.get("box") is not None:
            kw["input_boxes"] = [[list(map(float, p["box"]))]]
    proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=frame_idx, obj_ids=obj_id, original_size=size, **kw)


def preview(frame_bgr, prompt, variant=None):
    """Single-frame mask for instant feedback while the user clicks. prompt: {points, labels, box}."""
    model, proc, dev, _ = _sam(variant)
    with _lock, torch.inference_mode():
        h, w = frame_bgr.shape[:2]
        sess = proc.init_video_session(video=_rgb([frame_bgr]), inference_device=dev, video_storage_device="cpu",
                                       inference_state_device=dev, dtype=model._xray_dtype)
        _add_prompts(proc, sess, 0, 1, prompt, (h, w))
        out = model(inference_session=sess, frame_idx=0)
        m = proc.post_process_masks([out.pred_masks.float()], original_sizes=[[h, w]], binarize=True)[0]
        return m[0, 0].cpu().numpy().astype(bool) if m.ndim == 4 else m[0].cpu().numpy().astype(bool)


def track(frames_bgr, objects, chunk=90, say=lambda **k: None, cancel=lambda: False, variant=None):
    """objects: {obj_id: [ {frame, points, labels, box, mask}, ... ]} (one or more prompts per object, at any frames).

    Returns {obj_id: np.ndarray (T,H,W) bool}. Propagation runs forward from each object's first prompt and backward
    from it, chunk by chunk; corrections at later frames are applied when their chunk is processed.
    """
    model, proc, dev, _ = _sam(variant)
    T = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    out = {oid: np.zeros((T, h, w), bool) for oid in objects}
    rgb = _rgb(frames_bgr)
    starts = {oid: min(p["frame"] for p in ps) for oid, ps in objects.items()}
    done = 0
    total = sum((T - starts[o]) + starts[o] for o in objects)

    def run(direction):
        nonlocal done
        for oid, ps in objects.items():
            s0 = starts[oid]
            seed = None
            rng = list(range(s0, T)) if direction > 0 else list(range(s0, -1, -1))
            for c0 in range(0, len(rng), chunk):
                if cancel():
                    raise InterruptedError("cancelled")
                idx = rng[c0:c0 + chunk + 1] if c0 == 0 else rng[c0 - 1:c0 + chunk]   # overlap 1 frame for hand-off
                vid = [rgb[i] for i in idx]
                with _lock, torch.inference_mode():
                    sess = proc.init_video_session(video=vid, inference_device=dev, video_storage_device="cpu",
                                                   inference_state_device=dev, dtype=model._xray_dtype)
                    if seed is not None and seed.any():
                        _add_prompts(proc, sess, 0, oid, {"mask": seed}, (h, w))
                    for p in ps:
                        if p["frame"] in idx and (seed is None or p["frame"] != idx[0] or c0 == 0):
                            _add_prompts(proc, sess, idx.index(p["frame"]), oid, p, (h, w))
                    if seed is None and not any(p["frame"] in idx for p in ps):
                        break
                    if seed is not None and not seed.any() and not any(p["frame"] in idx for p in ps):
                        break                                  # object lost and no correction ahead: stop
                    last = None
                    for o in model.propagate_in_video_iterator(sess, start_frame_idx=0):
                        m = proc.post_process_masks([o.pred_masks.float()], original_sizes=[[h, w]], binarize=True)[0]
                        m = m[0, 0].cpu().numpy().astype(bool) if m.ndim == 4 else m[0].cpu().numpy().astype(bool)
                        gi = idx[o.frame_idx]
                        out[oid][gi] |= m
                        last = m
                        done += 1
                        if done % 10 == 0:
                            say(stage="tracking", done=done, total=total)
                    seed = last
                    del sess
                if dev == "mps":
                    torch.mps.empty_cache()

    run(+1)
    run(-1)
    return out


# ----------------------------------------------------------------------------------------------- auto people
def _dino():
    with _lock:
        if "dino" not in _cache:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            dev = device()
            from .config import require_model
            require_model(DINO_DIR / "model.safetensors", "Grounding DINO (needed for 'remove all people')", "--people")
            proc = AutoProcessor.from_pretrained(DINO_DIR)
            net = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_DIR).to(dev).eval()
            _cache["dino"] = (net, proc, dev)
        return _cache["dino"]


PEOPLE_PROMPT = "person. pedestrian. motorcyclist. cyclist."


def _nms(boxes, scores, iou=0.6):
    order = np.argsort(-scores)
    keep = []
    for i in order:
        b = boxes[i]
        ok = True
        for k in keep:
            c = boxes[k]
            ix = max(0, min(b[2], c[2]) - max(b[0], c[0])); iy = max(0, min(b[3], c[3]) - max(b[1], c[1]))
            inter = ix * iy
            u = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
            if u > 0 and inter / u > iou:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def detect_people(frames_bgr, stride=1, box_thresh=0.22, text_thresh=0.2, max_side=800, say=lambda **k: None, cancel=lambda: False):
    """Per-frame person boxes (Grounding DINO) -> masks (SAM 2 box prompts). Returns list of (masks (n,H,W) bool, boxes, scores)."""
    net, dproc, dev = _dino()
    model, sproc, _, _ = _sam()
    from PIL import Image
    T = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    sc = min(1.0, max_side / max(h, w))
    res = [None] * T
    for t in range(0, T, stride):
        if cancel():
            raise InterruptedError("cancelled")
        f = frames_bgr[t]
        im = Image.fromarray(cv2.cvtColor(cv2.resize(f, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else f, cv2.COLOR_BGR2RGB))
        with _lock, torch.inference_mode():
            x = dproc(images=im, text=PEOPLE_PROMPT, return_tensors="pt").to(dev)
            y = net(**x)
            r = dproc.post_process_grounded_object_detection(y, x["input_ids"], threshold=box_thresh, text_threshold=text_thresh,
                                                             target_sizes=[(h, w)])[0]
        boxes = r["boxes"].cpu().numpy().reshape(-1, 4)
        scores = r["scores"].cpu().numpy()
        idx = _nms(boxes, scores) if len(boxes) else []
        keep = [(boxes[i], scores[i]) for i in idx if (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]) < 0.6 * h * w]
        masks = np.zeros((0, h, w), bool)
        if keep:
            with _lock, torch.inference_mode():
                sess = sproc.init_video_session(video=_rgb([f]), inference_device=dev, video_storage_device="cpu",
                                                inference_state_device=dev, dtype=model._xray_dtype)
                # all boxes in ONE call: adding objects one by one to an initialised frame makes SAM 2 fail
                # ("maskmem_features ... cannot be empty") as soon as a frame has two or more people
                sproc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=list(range(1, len(keep) + 1)),
                                                      input_boxes=[[list(map(float, b)) for b, _ in keep]], original_size=(h, w))
                o = model(inference_session=sess, frame_idx=0)
                m = sproc.post_process_masks([o.pred_masks.float()], original_sizes=[[h, w]], binarize=True)[0]
                masks = m[:, 0].cpu().numpy().astype(bool) if m.ndim == 4 else m.cpu().numpy().astype(bool)
        res[t] = (masks, np.array([b for b, _ in keep]).reshape(-1, 4), np.array([s for _, s in keep]))
        if t % 5 == 0:
            say(stage="detecting people", done=t + 1, total=T)
    # fill skipped frames with the nearest processed frame (labelled in the job record as propagated)
    for t in range(T):
        if res[t] is None:
            k = min((abs(t - j), j) for j in range(0, T, stride))[1]
            res[t] = res[k]
    return res


# ----------------------------------------------------------------------------------------------- tracked people
def _dino_boxes(frame_bgr, box_thresh=0.22, text_thresh=0.2, max_side=800):
    net, dproc, dev = _dino()
    from PIL import Image
    h, w = frame_bgr.shape[:2]
    sc = min(1.0, max_side / max(h, w))
    im = Image.fromarray(cv2.cvtColor(cv2.resize(frame_bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else frame_bgr, cv2.COLOR_BGR2RGB))
    with _lock, torch.inference_mode():
        x = dproc(images=im, text=PEOPLE_PROMPT, return_tensors="pt").to(dev)
        y = net(**x)
        r = dproc.post_process_grounded_object_detection(y, x["input_ids"], threshold=box_thresh, text_threshold=text_thresh, target_sizes=[(h, w)])[0]
    boxes = r["boxes"].cpu().numpy().reshape(-1, 4)
    scores = r["scores"].cpu().numpy()
    idx = _nms(boxes, scores) if len(boxes) else []
    return [(boxes[i], float(scores[i])) for i in idx if (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]) < 0.6 * h * w]


def _boxes_to_masks(frame_bgr, boxes):
    model, sproc, dev, _ = _sam()
    h, w = frame_bgr.shape[:2]
    if not len(boxes):
        return np.zeros((0, h, w), bool)
    with _lock, torch.inference_mode():
        sess = sproc.init_video_session(video=_rgb([frame_bgr]), inference_device=dev, video_storage_device="cpu",
                                        inference_state_device=dev, dtype=model._xray_dtype)
        sproc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=list(range(1, len(boxes) + 1)),
                                              input_boxes=[[list(map(float, b)) for b in boxes]], original_size=(h, w))
        o = model(inference_session=sess, frame_idx=0)
        m = sproc.post_process_masks([o.pred_masks.float()], original_sizes=[[h, w]], binarize=True)[0]
        return m[:, 0].cpu().numpy().astype(bool) if m.ndim == 4 else m.cpu().numpy().astype(bool)


def _propagate(rgb_list, seeds, h, w):
    """One SAM 2 session over rgb_list, all objects seeded with masks at frame 0 in ONE call.
    Returns {oid: [mask per frame]} (frame 0 included)."""
    model, sproc, dev, _ = _sam()
    oids = list(seeds)
    res = {o: [None] * len(rgb_list) for o in oids}
    if not oids:
        return res
    with _lock, torch.inference_mode():
        sess = sproc.init_video_session(video=rgb_list, inference_device=dev, video_storage_device="cpu",
                                        inference_state_device=dev, dtype=model._xray_dtype)
        sproc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=list(oids),   # the processor consumes this list
                                              input_masks=[seeds[o].astype(np.float32) for o in oids], original_size=(h, w))
        for o in model.propagate_in_video_iterator(sess, start_frame_idx=0):
            m = sproc.post_process_masks([o.pred_masks.float()], original_sizes=[[h, w]], binarize=True)[0]
            m = m[:, 0].cpu().numpy().astype(bool) if m.ndim == 4 else m.cpu().numpy().astype(bool)
            for k, oid in enumerate(oids):
                res[oid][o.frame_idx] = m[k] if k < len(m) else np.zeros((h, w), bool)
        del sess
    if dev == "mps":
        torch.mps.empty_cache()
    return res


def track_people(frames_bgr, key_stride=8, back_frames=None, min_area=0.0004, say=lambda **k: None, cancel=lambda: False):
    """People as persistent identities instead of independent per-frame detections.

    Grounding DINO runs on keyframes only (every `key_stride` frames). Between keyframes SAM 2 propagates every
    tracked person with its memory, so a person stays masked through partial occlusion (a per-frame detector often
    returns only the visible head, or nothing). At each keyframe, detections are matched to the propagated masks;
    unmatched detections start new identities, identities whose mask vanished are re-seeded from a matching detection.
    Afterwards every identity is propagated BACKWARD from its first keyframe (people already partly in view, or
    entering through an image edge before the detector fires).
    Returns (labels (T,H,W) uint8 track id per pixel, 0 = none; info dict).
    """
    T = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    rgb = _rgb(frames_bgr)
    masks: dict[int, dict] = {}                  # oid -> {frame: packed bits} (only frames where the person exists)
    pk = lambda m: np.packbits(m, axis=-1)
    upk = lambda b: np.unpackbits(b, axis=-1)[..., :w].astype(bool)

    def put(oid, t, m):
        if m is None or not m.any():
            return
        d = masks[oid]
        d[t] = pk(upk(d[t]) | m) if t in d else pk(m)
    first: dict[int, int] = {}
    nxt = 1
    active: dict[int, np.ndarray] = {}           # oid -> mask at current keyframe
    keys = list(range(0, T, key_stride))
    n_det = []
    back_frames = back_frames or 2 * key_stride
    t0 = time.perf_counter()
    for ki, k in enumerate(keys):
        if cancel():
            raise InterruptedError("cancelled")
        dets = _dino_boxes(frames_bgr[k])
        n_det.append(len(dets))
        # match detections to propagated masks by box coverage of the mask / mask fill of the box
        used_obj = set()
        new_boxes = []
        reseed = {}
        for b, _s in sorted(dets, key=lambda d: -d[1]):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            barea = max(1, (x1 - x0) * (y1 - y0))
            best, bs = None, 0.0
            for oid, m in active.items():
                if oid in used_obj or not m.any():
                    continue
                inside = m[y0:y1, x0:x1].sum()
                sc = max(inside / max(1, m.sum()), inside / barea)
                if sc > bs:
                    best, bs = oid, sc
            if best is not None and bs > 0.3:
                used_obj.add(best)
            else:
                new_boxes.append(b)
        for oid in list(active):
            if not active[oid].any():
                del active[oid]                      # lost and not re-detected: identity ends
        if new_boxes:
            nm = _boxes_to_masks(frames_bgr[k], new_boxes)
            for m in nm:
                if m.mean() < min_area:
                    continue
                # a "new" detection that mostly overlaps a tracked person is that person (re-seed, not a new id)
                hit = next((oid for oid, am in active.items() if (am & m).sum() > 0.5 * m.sum()), None)
                if hit is not None:
                    continue
                oid = nxt
                nxt += 1
                active[oid] = m
                first[oid] = k
                masks[oid] = {}
                if nxt > 254:
                    break
        for oid, m in active.items():
            put(oid, k, m)
        end = keys[ki + 1] if ki + 1 < len(keys) else T
        if end - k > 1 and active:
            seg = _propagate(rgb[k:end + (1 if end < T else 0)], {o: m for o, m in active.items()}, h, w)
            for oid, ms in seg.items():
                for j, m in enumerate(ms):
                    if k + j < T:
                        put(oid, k + j, m)
                last = ms[-1] if ms[-1] is not None else np.zeros((h, w), bool)
                active[oid] = last if last.mean() >= min_area * 0.25 else np.zeros((h, w), bool)
        say(stage="tracking people", done=end, total=T)
    # backward extension from each identity's first keyframe
    groups: dict[int, dict] = {}
    for oid, f0 in first.items():
        if f0 > 0:
            groups.setdefault(f0, {})[oid] = upk(masks[oid][f0]) if f0 in masks[oid] else np.zeros((h, w), bool)
    for f0, seeds in groups.items():
        if cancel():
            raise InterruptedError("cancelled")
        lo = max(0, f0 - back_frames)
        idx = list(range(f0, lo - 1, -1))
        seg = _propagate([rgb[i] for i in idx], seeds, h, w)
        for oid, ms in seg.items():
            for j, m in enumerate(ms):
                put(oid, idx[j], m)
    labels = np.zeros((T, h, w), np.uint8)
    area = {o: sum(int(np.unpackbits(b).sum()) for b in d.values()) / max(1, len(d)) for o, d in masks.items()}
    for oid in sorted(masks, key=lambda o: -area[o]):               # small people drawn last stay visible
        for t, b in masks[oid].items():
            labels[t][upk(b)] = oid
    info = {"identities": len(masks), "keyframes": len(keys), "key_stride": key_stride, "detections_per_keyframe": round(float(np.mean(n_det)) if n_det else 0, 2),
            "seconds": round(time.perf_counter() - t0, 1), "first_frame": {int(o): int(f) for o, f in first.items()}}
    return labels, info
