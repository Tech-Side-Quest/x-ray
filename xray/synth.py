"""Procedural, fully synthetic test scenes with exact ground truth.

Every scene is rendered from a textured world plane (plus an optional nearer layer for parallax) seen through a
known camera homography, with moving people-like occluders drawn in screen space. Because every quantity is
synthetic we know, per frame: the clean background, each object's mask, and which hidden background pixels were
ever visible in ANY frame (so "never observed" regions have exact ground truth).

No external footage is used; all textures are generated from a fixed seed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

W0, H0, T0 = 640, 360, 72


# ----------------------------------------------------------------------------------------------- textures
def _value_noise(rng, h, w, scale):
    gh, gw = max(2, h // scale + 2), max(2, w // scale + 2)
    g = rng.random((gh, gw, 3)).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def texture_rich(rng, h, w):
    img = np.zeros((h, w, 3), np.float32)
    for sc, amp in ((160, 0.45), (48, 0.3), (12, 0.18), (3, 0.07)):
        img += amp * _value_noise(rng, h, w, sc)
    img = np.clip(img, 0, 1)
    img = (img * 255).astype(np.uint8)
    for _ in range(int(h * w / 9000)):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        kind = rng.integers(0, 4)
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 70)), y + int(rng.integers(8, 70))), c, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1)
        elif kind == 2:
            cv2.line(img, (x, y), (x + int(rng.integers(-90, 90)), y + int(rng.integers(-90, 90))), c, int(rng.integers(1, 4)))
        else:
            txt = "".join(chr(int(rng.integers(65, 90))) for _ in range(int(rng.integers(2, 6))))
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 1.4)), c, 2, cv2.LINE_AA)
    return img


def texture_bricks(rng, h, w):
    img = np.full((h, w, 3), (70, 80, 95), np.uint8)
    bw, bh = 44, 18
    base = np.array([60, 80, 160], np.float32)
    for r in range(0, h // bh + 1):
        off = (bw // 2) * (r % 2)
        for c in range(-1, w // bw + 2):
            x0, y0 = c * bw + off, r * bh
            col = np.clip(base + rng.normal(0, 6, 3), 0, 255)   # nearly identical bricks: repetitive pattern
            cv2.rectangle(img, (x0 + 2, y0 + 2), (x0 + bw - 2, y0 + bh - 2), tuple(int(v) for v in col), -1)
    n = (rng.normal(0, 3, (h, w, 1))).astype(np.float32)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def texture_flat(rng, h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([150 + 30 * xx / w, 160 + 20 * yy / h, 170 - 25 * xx / w], -1)
    img += rng.normal(0, 1.2, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------- occluders
@dataclass
class Walker:
    role: str                    # "remove" | "protect" | "keep"
    path: list                   # [(t, x, y)] key points in frame coordinates (feet position), linearly interpolated
    height: float                # pixel height
    color: tuple
    seed: int = 0
    width_ratio: float = 0.32
    rect: bool = False           # static rectangular object instead of a person shape

    def pos(self, t):
        ts = [p[0] for p in self.path]
        if t <= ts[0]:
            return self.path[0][1:]
        if t >= ts[-1]:
            return self.path[-1][1:]
        for (t0, x0, y0), (t1, x1, y1) in zip(self.path, self.path[1:]):
            if t0 <= t <= t1:
                a = (t - t0) / max(1e-6, t1 - t0)
                return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
        return self.path[-1][1:]

    def mask(self, t, h, w):
        m = np.zeros((h, w), np.uint8)
        x, y = self.pos(t)
        H = self.height
        if self.rect:
            cv2.rectangle(m, (int(x - H * self.width_ratio), int(y - H)), (int(x + H * self.width_ratio), int(y)), 1, -1)
            return m.astype(bool)
        bob = 0.03 * H * math.sin(t * 0.6 + self.seed)
        bw = H * self.width_ratio
        cv2.ellipse(m, (int(x), int(y - 0.42 * H + bob)), (int(bw / 2), int(0.34 * H)), 0, 0, 360, 1, -1)       # torso
        cv2.circle(m, (int(x), int(y - 0.86 * H + bob)), int(0.11 * H), 1, -1)                                 # head
        sw = math.sin(t * 0.5 + self.seed) * 0.12 * H
        cv2.line(m, (int(x), int(y - 0.2 * H)), (int(x - sw), int(y)), 1, max(2, int(0.08 * H)))               # legs
        cv2.line(m, (int(x), int(y - 0.2 * H)), (int(x + sw), int(y)), 1, max(2, int(0.08 * H)))
        return m.astype(bool)

    def paint(self, img, t, m):
        rng = np.random.default_rng(self.seed)
        h, w = m.shape
        stripes = (np.arange(h)[:, None] // max(3, int(self.height / 14)) % 2).astype(np.float32)
        col = np.array(self.color, np.float32)
        alt = np.clip(col * 0.6 + rng.integers(0, 60, 3), 0, 255)
        tex = stripes[..., None] * col + (1 - stripes[..., None]) * alt
        img[m] = tex.repeat(w, 1)[m] if tex.shape[1] == 1 else tex[m]


# ----------------------------------------------------------------------------------------------- scene spec
@dataclass
class Scene:
    name: str
    description: str
    frames: list = field(default_factory=list)        # input video (BGR uint8)
    gt: list = field(default_factory=list)            # clean target: removed objects absent, everything else kept
    remove: list = field(default_factory=list)        # per frame bool mask of objects selected for removal (exact)
    protect: list = field(default_factory=list)       # protected subject masks
    others: list = field(default_factory=list)        # unselected moving objects (kept, but not background)
    unobservable: list = field(default_factory=list)  # hidden pixels never visible in any OTHER frame
    shots: list = field(default_factory=list)         # [(start, end_exclusive)]
    camera: str = "static"
    homographies: list = field(default_factory=list)  # world->frame per frame (far layer)
    fps: float = 24.0


def _cam(t, T, kind, W, H, world_wh):
    """World->frame homography of the far layer at time t."""
    ww, wh = world_wh
    cx0, cy0 = ww / 2, wh / 2
    a = t / max(1, T - 1)
    ang, zoom, px, py = 0.0, 1.0, 0.0, 0.0
    cx, cy = cx0, cy0
    if kind == "shake":
        r = np.random.default_rng(1000 + t)
        cx += r.normal(0, 4)
        cy += r.normal(0, 3)
        ang = r.normal(0, 0.4)
    elif kind == "pan":
        cx = cx0 + (a - 0.5) * (ww - W) * 0.9
    elif kind == "rotation":
        ang = (a - 0.5) * 16
        zoom = 1.0 + 0.06 * math.sin(a * math.pi)
    elif kind == "translation":
        cx = cx0 + (a - 0.5) * (ww - W) * 0.6
        cy = cy0 + (a - 0.5) * 30
        px = (a - 0.5) * 3.0e-4                 # changing perspective of the plane: a true projective change
        zoom = 1.0 + 0.12 * a
    th = math.radians(ang)
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    S = np.diag([zoom, zoom, 1.0])
    Tc = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    Tf = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
    P = np.array([[1, 0, 0], [0, 1, 0], [px, py, 1.0]])
    return Tf @ P @ R @ S @ Tc


def build(name: str, W: int = W0, H: int = H0, T: int = T0, seed: int = 7) -> Scene:
    rng = np.random.default_rng(seed)
    spec = SCENARIOS[name]
    cam = spec.get("camera", "static")
    moving = cam != "static"
    ww, wh = (int(W * 1.7), int(H * 1.45)) if moving else (W, H)
    tex_fn = {"rich": texture_rich, "bricks": texture_bricks, "flat": texture_flat}[spec.get("texture", "rich")]
    worlds = [tex_fn(rng, wh, ww)]
    if spec.get("cut"):
        worlds.append(texture_rich(np.random.default_rng(seed + 99), wh, ww))
    near = None
    if spec.get("parallax"):
        near_rgb = np.zeros((wh, int(ww * 1.6), 3), np.uint8)
        near_a = np.zeros(near_rgb.shape[:2], np.uint8)
        for i, x in enumerate(range(60, near_rgb.shape[1], 210)):
            col = tuple(int(c) for c in rng.integers(30, 220, 3))
            cv2.rectangle(near_rgb, (x, 0), (x + 46, wh), col, -1)
            cv2.rectangle(near_rgb, (x + 8, 0), (x + 14, wh), tuple(int(c * 0.5) for c in col), -1)
            for yy in range(20, wh, 50):
                cv2.line(near_rgb, (x, yy), (x + 46, yy + 10), (255 - col[0], 255 - col[1], 255 - col[2]), 2)
            cv2.rectangle(near_a, (x, 0), (x + 46, wh), 1, -1)
        near = (near_rgb, near_a)
    walkers = spec["walkers"](W, H, T)
    cut = T // 2 if spec.get("cut") else None
    sc = Scene(name=name, description=spec["desc"], camera=cam, shots=[(0, cut), (cut, T)] if cut else [(0, T)])
    vis_far = [np.zeros((wh, ww), np.int32) for _ in worlds]
    vis_near = np.zeros(near[1].shape, np.int32) if near else None
    per_frame = []
    for t in range(T):
        wi = 1 if (cut is not None and t >= cut) else 0
        Hc = _cam(t, T, cam, W, H, (ww, wh))
        world = worlds[wi]
        if spec.get("dynamic"):
            world = world.copy()
            y0, y1, x0, x1 = int(wh * 0.55), int(wh * 0.85), int(ww * 0.1), int(ww * 0.9)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            ph = t * 0.35
            wave = 0.5 + 0.5 * np.sin(xx * 0.09 + ph) * np.cos(yy * 0.13 - ph * 0.7)
            world[y0:y1, x0:x1] = np.stack([110 + 120 * wave, 80 + 60 * wave, 30 + 20 * wave], -1).astype(np.uint8)
        bg = cv2.warpPerspective(world, Hc, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        near_m = np.zeros((H, W), bool)
        Hn = None
        if near:
            # nearer layer: same rotation/zoom, 2.4x the horizontal displacement of the far layer (parallax)
            shift = (Hc @ np.array([ww / 2, wh / 2, 1]))
            shift = shift[:2] / shift[2] - np.array([W / 2, H / 2])
            Hn = np.array([[1, 0, W / 2 - near[0].shape[1] / 2 + 2.4 * shift[0] - 40], [0, 1, H / 2 - wh / 2 + shift[1]], [0, 0, 1.0]])
            nr = cv2.warpPerspective(near[0], Hn, (W, H), flags=cv2.INTER_NEAREST)
            na = cv2.warpPerspective(near[1], Hn, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
            bg[na] = nr[na]
            near_m = na
        masks = [(wk, wk.mask(t, H, W) & ~(near_m if spec.get("behind_near") else np.zeros((H, W), bool))) for wk in walkers]
        gain = 1.0 + (0.25 * math.sin(t / T * 2 * math.pi * 1.5) if spec.get("exposure") else 0.0)
        gt = bg.copy()
        frame = bg.copy()
        for wk, m in masks:                         # draw order: removed objects first, kept objects on top
            if wk.role == "remove":
                wk.paint(frame, t, m)
        for wk, m in masks:
            if wk.role != "remove":
                wk.paint(frame, t, m)
                wk.paint(gt, t, m)
        gt = np.clip(gt.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        frame = np.clip(frame.astype(np.float32) * gain, 0, 255)
        if spec.get("blur_noise"):
            k = np.zeros((9, 9), np.float32)
            k[4, :] = 1 / 9
            frame = cv2.filter2D(frame, -1, k)
            frame = frame + np.random.default_rng(t).normal(0, 6, frame.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        rem = np.zeros((H, W), bool)
        pro = np.zeros((H, W), bool)
        oth = np.zeros((H, W), bool)
        for wk, m in masks:
            {"remove": rem, "protect": pro, "keep": oth}[wk.role][...] |= m
        rem &= ~(pro | oth)                          # kept objects drawn on top win
        occl = rem | pro | oth
        vis = (~occl & ~near_m).astype(np.uint8)
        far_vis_world = cv2.warpPerspective(vis, np.linalg.inv(Hc), (ww, wh), flags=cv2.INTER_NEAREST)
        vis_far[wi] += far_vis_world
        nv = None
        if near:
            nv = cv2.warpPerspective((~occl & near_m).astype(np.uint8), np.linalg.inv(Hn), near[1].shape[::-1], flags=cv2.INTER_NEAREST)
            vis_near += nv
        per_frame.append((wi, Hc, Hn, far_vis_world, nv, near_m))
        sc.frames.append(frame)
        sc.gt.append(gt)
        sc.remove.append(rem)
        sc.protect.append(pro)
        sc.others.append(oth)
        sc.homographies.append(Hc)
    # never-observed ground truth (excluding the frame itself)
    for t, (wi, Hc, Hn, fv, nv, near_m) in enumerate(per_frame):
        cnt_far = cv2.warpPerspective((vis_far[wi] - fv).astype(np.float32), Hc, (W, H), flags=cv2.INTER_NEAREST)
        obs = cnt_far > 0
        if near:
            cnt_near = cv2.warpPerspective((vis_near - nv).astype(np.float32), Hn, (W, H), flags=cv2.INTER_NEAREST)
            obs = np.where(near_m, cnt_near > 0, obs)
        sc.unobservable.append(sc.remove[t] & ~obs)
    return sc


# ----------------------------------------------------------------------------------------------- scenario table
def _w(role, path, h, color, seed, **k):
    return Walker(role=role, path=path, height=h, color=color, seed=seed, **k)


def _cross(W, H, T, n=1, y=None, h=None):
    out = []
    for i in range(n):
        yy = y if y is not None else H * (0.86 + 0.04 * (i % 2))
        hh = h if h is not None else H * (0.55 + 0.08 * (i % 3))
        if i % 2 == 0:
            p = [(0 + i * 6, -40 - i * 50, yy), (T - 1, W + 40, yy)]
        else:
            p = [(0, W + 40 + i * 40, yy), (T - 1 - i * 4, -40, yy)]
        out.append(_w("remove", p, hh, (40 + 60 * i % 200, 90, 200 - 30 * i), 11 + i))
    return out


SCENARIOS = {
    "s01_single_static": dict(desc="One moving occluder, static camera", walkers=lambda W, H, T: _cross(W, H, T, 1)),
    "s02_multi_static": dict(desc="Three moving occluders, static camera", walkers=lambda W, H, T: _cross(W, H, T, 3)),
    "s03_protect": dict(desc="Protected subject in front, two occluders removed, one unselected passer-by kept", walkers=lambda W, H, T: [
        _w("protect", [(0, W * 0.45, H * 0.97), (T - 1, W * 0.55, H * 0.97)], H * 0.8, (30, 160, 40), 3),
        *_cross(W, H, T, 2, y=H * 0.8, h=H * 0.5),
        _w("keep", [(0, W * 0.9, H * 0.75), (T - 1, W * 0.1, H * 0.75)], H * 0.35, (200, 200, 60), 5)]),
    "s04_crossing": dict(desc="Two selected occluders crossing each other", walkers=lambda W, H, T: [
        _w("remove", [(0, -30, H * 0.9), (T - 1, W + 30, H * 0.9)], H * 0.6, (200, 60, 60), 21),
        _w("remove", [(0, W + 30, H * 0.88), (T - 1, -30, H * 0.88)], H * 0.62, (60, 60, 200), 22)]),
    "s05_partial_visibility": dict(desc="Wide slow occluder: parts of the background visible only briefly", walkers=lambda W, H, T: [
        _w("remove", [(0, W * 0.2, H), (T * 0.5, W * 0.5, H), (T - 1, W * 0.62, H)], H * 0.95, (90, 90, 150), 31, width_ratio=0.9)]),
    "s06_no_clean_frame": dict(desc="Five occluders: no frame has a fully clean background", walkers=lambda W, H, T: _cross(W, H, T, 5)),
    "s07_shake": dict(desc="Hand-held shake (random jitter)", camera="shake", walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s08_pan": dict(desc="Camera pan", camera="pan", walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s09_rotation": dict(desc="Camera rotation with slight zoom", camera="rotation", walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s10_translation": dict(desc="Camera translation with changing perspective of the plane", camera="translation", walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s11_parallax": dict(desc="Two depth layers with different motion (parallax)", camera="pan", parallax=True, walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s12_permanent": dict(desc="A static selected object that never moves (unobservable region) + one walker", walkers=lambda W, H, T: [
        _w("remove", [(0, W * 0.7, H * 0.7), (T - 1, W * 0.7, H * 0.7)], H * 0.35, (40, 40, 40), 41, rect=True, width_ratio=0.4),
        *_cross(W, H, T, 1)]),
    "s13_identity": dict(desc="Occluder passes behind near pillars (temporary full occlusion), then reappears", camera="pan", parallax=True, behind_near=True, walkers=lambda W, H, T: _cross(W, H, T, 1, h=H * 0.5)),
    "s14_blur_noise": dict(desc="Camera pan with motion blur and sensor noise", camera="pan", blur_noise=True, walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s15_exposure": dict(desc="Exposure changes over time (+/-25 %)", exposure=True, walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s16_scene_cut": dict(desc="Hard scene cut mid-clip; evidence must not cross it", cut=True, walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s17_low_texture": dict(desc="Low-texture wall, camera pan", camera="pan", texture="flat", walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s18_repetitive": dict(desc="Repetitive brick pattern, camera pan", camera="pan", texture="bricks", walkers=lambda W, H, T: _cross(W, H, T, 2)),
    "s19_dynamic": dict(desc="Dynamic (animated) background region", dynamic=True, walkers=lambda W, H, T: _cross(W, H, T, 2)),
    # Phase II regression: pedestrians entering and leaving through each image boundary (the V1 left-edge ghost)
    "s20_edge_left": dict(desc="Walker enters through the left edge, turns, leaves through the left edge", walkers=lambda W, H, T: [
        _w("remove", [(0, -60, H * 0.9), (T // 2, W * 0.35, H * 0.9), (T - 1, -60, H * 0.9)], H * 0.6, (200, 60, 60), 31)]),
    "s21_edge_right": dict(desc="Walker enters through the right edge, turns, leaves through the right edge", walkers=lambda W, H, T: [
        _w("remove", [(0, W + 60, H * 0.9), (T // 2, W * 0.65, H * 0.9), (T - 1, W + 60, H * 0.9)], H * 0.6, (60, 60, 200), 32)]),
    "s22_edge_top": dict(desc="Person enters from the top edge, moves down, leaves through the top", walkers=lambda W, H, T: [
        _w("remove", [(0, W * 0.5, H * 0.05), (T // 2, W * 0.45, H * 0.7), (T - 1, W * 0.55, H * 0.05)], H * 0.5, (60, 180, 60), 33)]),
    "s23_edge_bottom": dict(desc="Near person rises through the bottom edge and leaves through it", walkers=lambda W, H, T: [
        _w("remove", [(0, W * 0.4, H * 1.9), (T // 2, W * 0.5, H * 1.02), (T - 1, W * 0.6, H * 1.9)], H * 0.9, (180, 60, 180), 34)]),
    "s24_edge_left_pan": dict(desc="Camera pan; walker enters and leaves through the left edge", camera="pan", walkers=lambda W, H, T: [
        _w("remove", [(0, -60, H * 0.9), (T // 2, W * 0.3, H * 0.9), (T - 1, -60, H * 0.9)], H * 0.6, (200, 120, 40), 35)]),
}


def save_video(frames, path, fps=24.0):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
