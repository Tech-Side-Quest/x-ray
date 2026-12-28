"""Phase II regression tests: memory engine invariants, boundary entry/exit, HYBRID labelling, protection."""
import numpy as np
import pytest

from xray import config as C
from xray import synth
from xray.bench import make_engine, masks_for
from xray.geometry import Geometry, detect_cuts
from xray.memory import MemoryConfig
from xray.metrics import evaluate
from xray.plate import hybrid_complete

W, H, T = 320, 180, 36


def run_mem(name, method="mem", T_=T, hybrid=None):
    sc = synth.build(name, W=W, H=H, T=T_)
    rem, exc = masks_for(sc)
    shots, _ = detect_cuts(sc.frames)
    geo = Geometry(sc.frames, exc, shots).build_chain()
    eng, cfg = make_engine(method, sc.frames, rem, exc, shots, geo)
    res = [eng.frame(t) for t in range(len(sc.frames))]
    if hybrid:
        hybrid_complete(res, sc.frames, rem, exc, geo, shots, method=hybrid)
    return sc, rem, exc, res, geo


def test_memory_outside_mask_never_changes():
    sc, rem, _, res, _ = run_mem("s08_pan")
    for t, r in enumerate(res):
        assert np.array_equal(r.out[~rem[t]], sc.frames[t][~rem[t]])
        assert (r.cat[~rem[t]] == C.ORIGINAL).all()


@pytest.mark.parametrize("name", ["s20_edge_left", "s21_edge_right", "s22_edge_top", "s23_edge_bottom"])
def test_pedestrian_entering_or_leaving_through_each_border(name):
    """Phase II §6: the left-edge ghost regression. A walker crossing any border must be removed completely,
    in every frame, including the partial frames where it is cut by the image edge."""
    sc, rem, _, res, _ = run_mem(name)
    for t, r in enumerate(res):
        hole = rem[t] & ~sc.unobservable[t]
        if not hole.any():
            continue
        # every removed pixel is resolved (static camera: the background is seen before or after)
        assert np.isin(r.cat[hole], C.OBSERVED).all(), f"frame {t}: unresolved pixels at the border"
        err = np.abs(r.out[hole].astype(int) - sc.gt[t][hole].astype(int)).max(-1)
        assert (err > 30).mean() < 0.005, f"frame {t}: ghost pixels {(err > 30).mean():.3%}"


def test_edge_pan_scene_recovers():
    sc, rem, _, res, _ = run_mem("s24_edge_left_pan")
    ev = evaluate(sc, res, rem)
    assert ev["coverage_observed"] > 0.95
    assert ev["psnr_observable"] > 35


def test_never_observed_is_flagged_in_pure_and_original_kept():
    sc, rem, _, res, _ = run_mem("s12_permanent")
    t = len(res) // 2
    hidden = sc.unobservable[t] & rem[t]
    assert hidden.any()
    assert np.isin(res[t].cat[hidden], C.UNRESOLVED).mean() > 0.95
    assert np.array_equal(res[t].out[hidden], sc.frames[t][hidden])
    assert not np.isin(res[t].cat, C.FALLBACK).any()


@pytest.mark.parametrize("method,label", [("pushpull", C.INTERPOLATED)])
def test_hybrid_labels_every_filled_pixel_as_not_observed(method, label):
    """HYBRID may fill unresolved pixels, but never under an OBSERVED label, and never touches recovered pixels."""
    sc, rem, exc, pure, geo = run_mem("s12_permanent")
    pure_cats = [r.cat.copy() for r in pure]
    pure_outs = [r.out.copy() for r in pure]
    _, _, _, hyb, _ = run_mem("s12_permanent", hybrid=method)
    for t in range(len(hyb)):
        was_unres = np.isin(pure_cats[t], C.UNRESOLVED) & rem[t]
        # recovered pixels are identical to PURE
        kept = ~was_unres
        assert np.array_equal(hyb[t].out[kept], pure_outs[t][kept])
        assert np.array_equal(hyb[t].cat[kept], pure_cats[t][kept])
        # filled pixels carry a fallback label and zero confidence
        filled = was_unres & (hyb[t].cat != pure_cats[t])
        assert np.isin(hyb[t].cat[filled], (C.PLATE, label, C.INTERPOLATED)).all()
        assert (hyb[t].conf[filled] == 0).all()
        assert not (hyb[t].cat == C.GENERATED).any(), "push-pull completion must not be labelled GENERATED"


def test_memory_protected_subject_untouched():
    sc, rem, _, res, _ = run_mem("s03_protect")
    for t, r in enumerate(res):
        assert np.array_equal(r.out[sc.protect[t]], sc.frames[t][sc.protect[t]])


def test_memory_sources_never_inside_exclusion():
    """Phase II §2: a pixel inside a remove/protect mask is never used as evidence for another frame."""
    sc, rem, exc, res, _ = run_mem("s03_protect")
    for t, r in enumerate(res):
        obs = np.isin(r.cat, C.OBSERVED) & (r.src >= 0)
        ys, xs = np.nonzero(obs)
        sx, sy = r.sxy[ys, xs, 0], r.sxy[ys, xs, 1]
        ok = np.isfinite(sx) & np.isfinite(sy)
        s = r.src[ys, xs][ok]
        xi = np.clip(np.rint(sx[ok]).astype(int), 0, W - 1)
        yi = np.clip(np.rint(sy[ok]).astype(int), 0, H - 1)
        hit = np.array([exc[si][yy, xx] for si, yy, xx in zip(s, yi, xi)], bool)
        assert not hit.any(), f"frame {t}: {hit.sum()} recovered pixels sampled inside an exclusion mask"


def test_memory_evidence_stays_in_shot():
    sc, rem, _, res, geo = run_mem("s16_scene_cut", T_=48)
    assert len(geo.shots) == 2
    for t, r in enumerate(res):
        a, b = next((a, b) for a, b in geo.shots if a <= t < b)
        used = r.src[rem[t] & (r.src >= 0)]
        assert ((used >= a) & (used < b)).all()


def test_confidence_categories_ordered():
    cfg = MemoryConfig()
    assert cfg.high > cfg.medium > cfg.reject_below > 0
    assert cfg.fallback == "none"


class _FakeJob:
    def __init__(self, out, cat):
        self._out, self._cat, self.frames = out, cat, [out]

    def out_frame(self, rid, t):
        return self._out

    def prov(self, rid, t):
        return {"cat": self._cat}


def test_pure_view_never_shows_unresolved_original_as_removed():
    from xray import render
    out = np.full((40, 60, 3), 200, np.uint8)
    cat = np.zeros((40, 60), np.uint8)
    cat[10:30, 10:30] = C.UNOBSERVED
    cat[10:30, 30:50] = C.FUSED
    v = render.pure_view(_FakeJob(out, cat), "r", 0)
    assert not (v[12:28, 12:28] == 200).all(-1).any(), "unresolved pixels must be marked"
    assert (v[12:28, 32:48] == 200).all(), "recovered pixels are left alone"
    assert (v[cat == C.ORIGINAL] == 200).all()
    assert render.run_unresolved_px(_FakeJob(out, cat), "r") == 400


def test_hybrid_from_pure_run_matches_a_fresh_hybrid(tmp_path):
    """HYBRID reusing a PURE run's evidence pass must give the same result as a full HYBRID run, and must refuse a
    base run with different settings."""
    import os
    from pathlib import Path
    from xray import video
    from xray.job import Job, PRESETS, pack
    sc = synth.build("s02_multi_static", W=320, H=180, T=24)
    p = Path(os.environ["XRAY_DATA"]) / "fromrun.mp4"
    video.encode(iter(sc.frames), p, 24.0, (320, 180), None, crf=16)
    j = Job.create(p, "fromrun.mp4")
    j.ingest(preset="fast")
    T = len(j.frames)
    (j.dir / "masks").mkdir(exist_ok=True)
    rm = np.zeros((T, 180, 320), bool)
    for t in range(T):
        x = 20 + t * 10
        rm[t, 60:140, x:x + 40] = True
    np.savez_compressed(j.dir / "masks" / "obj_1.npz", **pack(rm))
    j.save_objects({"objects": [{"id": 1, "role": "remove", "label": "walker", "prompts": []}], "auto_people": False})
    j.build_masks()
    j.analyze()
    cfg = MemoryConfig(**PRESETS["fast"]["memory"])
    pure = j.reconstruct(cfg, mode="pure")
    full = j.reconstruct(cfg, mode="hybrid")
    reuse = j.reconstruct(cfg, mode="hybrid", from_run=pure)
    a, b = j.summary(full), j.summary(reuse)
    assert b["evidence_from"] == pure and a["coverage"] == b["coverage"]
    for t in range(T):
        pa = np.load(j.run_dir(full) / "prov" / f"{t:05d}.npz")["cat"]
        pb = np.load(j.run_dir(reuse) / "prov" / f"{t:05d}.npz")["cat"]
        assert (pa == pb).all()
    with pytest.raises(ValueError):
        j.reconstruct(MemoryConfig(**{**PRESETS["fast"]["memory"], "pool": 3}), mode="hybrid", from_run=pure)
    with pytest.raises(ValueError):
        j.reconstruct(cfg, mode="hybrid", from_run=full)          # base must be PURE
    rm2 = rm.copy(); rm2[:, 10:20, 10:20] = True                   # masks edited after the PURE run
    np.savez_compressed(j.dir / "masks" / "obj_1.npz", **pack(rm2))
    j.build_masks()
    with pytest.raises(ValueError):
        j.reconstruct(cfg, mode="hybrid", from_run=pure)
    assert len([r for r in j.runs()]) == 3                         # refused runs leave no directory behind


def test_engine_is_independent_of_processing_order():
    """Regression: the match cache and RANSAC used to depend on which pairs were computed first, so the same frame
    could be filled differently depending on what was processed before it."""
    sc = synth.build("s08_pan", W=W, H=H, T=T)
    rem, exc = masks_for(sc)
    shots, _ = detect_cuts(sc.frames)
    outs = []
    for warm in ([], [30, 2, 25]):
        geo = Geometry(sc.frames, exc, shots).build_chain()
        eng, _ = make_engine("mem_direct", sc.frames, rem, exc, shots, geo)
        for u in warm:
            eng.frame(u)
        outs.append(eng.frame(18))
    assert np.array_equal(outs[0].out, outs[1].out) and np.array_equal(outs[0].cat, outs[1].cat)


def test_separate_holes_are_solved_as_regions_without_side_effects():
    """Two walkers far apart are solved as two regions; outside the removal mask nothing changes, every hidden pixel
    gets a category, and the result is as good as solving them together on a planar scene."""
    sc, rem, _, res, _ = run_mem("s02_multi_static", method="mem_direct")
    multi = [r for r in res if len(r.info.get("regions", [])) >= 2]
    assert multi, "the scene should have frames with separate holes"
    for t, r in enumerate(res):
        assert np.array_equal(r.out[~rem[t]], sc.frames[t][~rem[t]])
        assert (r.cat[rem[t]] != C.ORIGINAL).all()
        assert sum(g["hole_px"] for g in r.info.get("regions", [{"hole_px": int(rem[t].sum())}])) == int(rem[t].sum())
    ev = evaluate(sc, res, rem)
    assert ev["psnr_observable"] > 35


def test_temporal_bridge_is_labelled_low_and_only_fills_one_frame_gaps():
    """The bridge fills a pixel unresolved at t only from agreeing confident recoveries at t-1 and t+1, labels it LOW
    RELIABILITY, never touches pixels outside the removal mask and never bridges from a bridged pixel."""
    from xray.memory import bridge_gaps
    T_, h, w = 5, 40, 60
    remove = np.zeros((T_, h, w), bool); remove[:, 10:30, 20:40] = True
    outs = [np.full((h, w, 3), 100, np.uint8) for _ in range(T_)]
    cats = [np.where(remove[t], C.FUSED, C.ORIGINAL).astype(np.uint8) for t in range(T_)]
    cats[2][10:30, 20:40] = C.UNOBSERVED                      # one-frame hole at t=2
    cats[3][10:30, 20:30] = C.UNOBSERVED                      # two-frame hole (t=2,3) on the left half
    outs[1][10:30, 20:40] = 120; outs[3][10:30, 30:40] = 121  # neighbours agree on the right half
    store = {t: (outs[t], cats[t]) for t in range(T_)}
    bridged = {}

    def put(t, o, c, fill):
        store[t] = (o, c); bridged[t] = fill
    n = bridge_gaps(T_, remove, None, [(0, T_)], lambda t: store[t], put)
    o2, c2 = store[2]
    assert n > 0 and (c2[10:30, 30:40] == C.LOW_CONF).all() and abs(int(o2[20, 35, 0]) - 120) <= 1
    assert (c2[10:30, 20:30] == C.UNOBSERVED).all()           # t=3 is unresolved there: a two-frame gap stays a gap
    assert (c2[~remove[2]] == C.ORIGINAL).all() and np.array_equal(o2[~remove[2]], outs[2][~remove[2]])
    assert not np.isin(c2[bridged[2]], (C.DIRECT, C.WARPED, C.FUSED)).any()


def test_full_verification_path_with_local_alignment_runs():
    """Regression (CINEMATIC crashed): force every source through the full path (direct + local warp + geometric check)."""
    from xray.memory import MemoryConfig, MemoryEngine
    sc = synth.build("s08_pan", W=W, H=H, T=T)
    rem, exc = masks_for(sc)
    shots, _ = detect_cuts(sc.frames)
    geo = Geometry(sc.frames, exc, shots).build_chain()
    cfg = MemoryConfig(direct=True, local=True, near_chain=0, probe_px=-1.0)
    eng = MemoryEngine(sc.frames, rem, exc, shots, geo, cfg)
    r = eng.frame(18)
    assert r.info["used"] > 0 and r.info["chain_drifting"]["past"]
    assert np.array_equal(r.out[~rem[18]], sc.frames[18][~rem[18]])


def test_native_composite_is_a_hard_edge_without_feathering():
    """Brief §12: no feathering. Outside the (one processing pixel) dilated removal region every native pixel is the
    original decode, bit for bit; inside it is the reconstruction; nothing is a blend of the two."""
    import cv2
    from xray.render import composite_native
    rng = np.random.default_rng(0)
    full = rng.integers(0, 255, (360, 640, 3), np.uint8)              # native decode (2x the processing size)
    rec = np.full((180, 320, 3), 7, np.uint8)                          # processing-size result
    sel = np.zeros((180, 320), bool); sel[60:120, 100:180] = True
    out = composite_native(full, rec, sel)
    region = cv2.resize(cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (640, 360)) >= 0.5
    assert np.array_equal(out[~region], full[~region])
    up = cv2.resize(rec, (640, 360), interpolation=cv2.INTER_CUBIC)
    assert np.array_equal(out[region], up[region])


def test_background_only_edge_blend_never_restores_the_subject_or_touches_outside():
    """Final Quality Pass §1: inward-only blending. Outside the mask: the original, bit for bit. Inside: the original
    returns only in the margin band and only where it agrees with the reconstruction (background); pixels of the
    removed subject (disagreeing) keep the reconstruction exactly. Deep inside: the reconstruction (+ small offset)."""
    from xray.render import edge_blend
    import cv2
    bg = np.tile(np.linspace(80, 160, 200, dtype=np.float32)[None, :, None], (120, 1, 3))
    rec = np.clip(bg + 6, 0, 255).astype(np.uint8)               # reconstruction: right content, 6 levels too bright
    orig = bg.astype(np.uint8).copy()
    subj = np.zeros((120, 200), bool); subj[40:80, 80:120] = True
    orig[subj] = (20, 200, 20)                                    # the removed subject (green)
    mask = cv2.dilate(subj.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)   # 4 px safety margin
    out = edge_blend(orig, rec, mask, band=3.0)
    assert np.array_equal(out[~mask], orig[~mask])
    assert np.abs(out[subj].astype(int) - rec[subj].astype(int)).max() <= 10                  # subject keeps the reconstruction
    assert (np.abs(out[subj].astype(int) - np.array([20, 200, 20])).max(-1) > 60).all()       # never green again
    margin = mask & ~subj
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    edge = margin & (d <= 1.5)
    assert np.abs(out[edge].astype(int) - orig[edge].astype(int)).max() <= 2     # meets the original at the edge
    deep = subj & (cv2.distanceTransform(subj.astype(np.uint8), cv2.DIST_L2, 3) > 6)
    assert np.abs(out[deep].astype(int) - bg[deep].astype(int)).mean() < 3        # offset removed the +6 step


def test_soft_shadow_of_a_removed_walker_is_found_but_not_a_protected_ones_or_a_dark_object():
    """Final Quality Pass §1 (Brooklyn root cause): a wide soft shadow next to a removed walker joins the removal;
    the same shadow next to a protected person, and a dark (non-shadow) object, do not."""
    from xray.dynamic import soft_shadows
    rng = np.random.default_rng(1)
    Tn, h, w = 60, 120, 240
    tex = (rng.normal(0, 8, (h, w + 200, 1)) + 170).clip(0, 255).astype(np.float32)
    tex = np.repeat(tex, 3, -1)
    frames, remove, exclude, protect = [], [], [], []
    for t in range(Tn):
        f = tex[:, 100:100 + w].copy()
        x = 20 + 3 * t                                            # removed walker moving right
        rm = np.zeros((h, w), bool); rm[30:100, x:x + 16] = True
        f[rm] = 30
        f[30:100, x + 16:x + 32] *= 0.8                           # its soft shadow, 20 % darker, same texture
        xp = 200 - 2 * t                                          # protected walker moving left, with a shadow too
        pr = np.zeros((h, w), bool); pr[30:100, max(0, xp):max(0, xp + 16)] = True
        f[pr] = 40
        f[30:100, max(0, xp - 16):max(0, xp)] *= 0.8
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
        remove.append(rm); protect.append(pr); exclude.append(cv2_dilate(rm | pr, 4))
    sh = soft_shadows(frames, None, remove, exclude, protect)
    t = 12                                                        # the two walkers are far apart here
    x = 20 + 3 * t
    want = np.zeros((h, w), bool); want[40:95, x + 18:x + 30] = True
    assert (sh[t] & want).sum() > 0.6 * want.sum()
    xp = 200 - 2 * t
    assert not sh[t][30:100, max(0, xp - 16):max(0, xp)].any()                     # protected person's shadow untouched
    assert not (sh[t] & protect[t]).any()


def cv2_dilate(m, r):
    import cv2
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)).astype(bool)
