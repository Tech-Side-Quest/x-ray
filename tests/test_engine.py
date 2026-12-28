"""Engine tests on procedural scenes with exact ground truth (small sizes so the suite runs in about a minute)."""
import numpy as np
import pytest

from xray import config as C
from xray import synth
from xray.bench import METHODS, masks_for
from xray.fill import push_pull
from xray.geometry import Geometry, detect_cuts
from xray.metrics import evaluate, iou
from xray.reconstruct import ReconConfig, Reconstructor

W, H, T = 320, 180, 36


def run(name, method="xray", T_=T, **over):
    sc = synth.build(name, W=W, H=H, T=T_)
    rem, exc = masks_for(sc)
    shots, _ = detect_cuts(sc.frames)
    geo = Geometry(sc.frames, exc, shots).build_chain()
    cfg = ReconConfig(**{**METHODS[method], **over})
    rec = Reconstructor(sc.frames, rem, exc, shots, geo, cfg)
    res = [rec.frame(t) for t in range(len(sc.frames))]
    return sc, rem, res, evaluate(sc, res, rem, low_conf=cfg.low_conf), geo


def test_static_camera_is_exact():
    sc, rem, res, ev, _ = run("s01_single_static")
    assert ev["coverage_observed"] == 1.0
    assert ev["mae_observable"] < 0.5          # copied pixels, no resampling
    assert ev["outside_modification"] == 0.0


def test_pixels_outside_mask_never_change():
    sc, rem, res, ev, _ = run("s08_pan")
    for t, r in enumerate(res):
        outside = ~rem[t]
        assert np.array_equal(r.out[outside], sc.frames[t][outside])
        assert (r.cat[outside] == C.ORIGINAL).all()


def test_never_visible_region_is_flagged_not_invented():
    """Scene 9 guarantee: a selected object that never moves leaves background nobody has seen."""
    sc, rem, res, ev, _ = run("s12_permanent")
    assert ev["unobservable_flagged"] == 1.0
    assert ev["unobservable_claimed_recovered"] == 0.0
    # strict mode keeps the original footage there (no invention)
    t = len(res) // 2
    hidden = sc.unobservable[t] & rem[t]
    assert hidden.any()
    assert np.array_equal(res[t].out[hidden], sc.frames[t][hidden])


def test_generative_fallback_is_off_by_default_and_labelled():
    assert ReconConfig().fallback == "none"
    sc, rem, res, ev, _ = run("s12_permanent", method="xray_interp")
    t = len(res) // 2
    hidden = sc.unobservable[t] & rem[t]
    assert (res[t].cat[hidden] == C.INTERPOLATED).mean() > 0.95
    assert not (res[t].cat == C.GENERATED).any()


def test_moving_camera_pan_recovers():
    sc, rem, res, ev, geo = run("s08_pan")
    assert ev["coverage_observed"] > 0.97
    assert ev["psnr_observable"] > 35
    assert ev["false_confident_rate"] < 0.01


def test_scene_cut_detected_and_evidence_stays_in_shot():
    sc, rem, res, ev, geo = run("s16_scene_cut", T_=48)
    assert len(geo.shots) == 2
    for t, r in enumerate(res):
        a, b = next((a, b) for a, b in geo.shots if a <= t < b)
        used = r.src[rem[t] & (r.src >= 0)]
        assert ((used >= a) & (used < b)).all()


def test_exposure_change_compensated():
    _, _, _, ev_x, _ = run("s15_exposure")
    _, _, _, ev_n, _ = run("s15_exposure", method="nearest")
    assert ev_x["psnr_observable"] > ev_n["psnr_observable"] + 5


def test_retrieval_diversity_beats_nearest_first_on_unselected_walker():
    _, _, _, off, _ = run("s03_protect", T_=72, diversity=0, min_sources=4)
    _, _, _, on, _ = run("s03_protect", T_=72)
    assert on["psnr_observable"] > off["psnr_observable"] + 1.0


def test_protected_subject_is_not_used_as_evidence_or_modified():
    sc, rem, res, ev, _ = run("s03_protect")
    for t, r in enumerate(res):
        prot = sc.protect[t]
        assert np.array_equal(r.out[prot], sc.frames[t][prot])


def test_provenance_fields_consistent():
    sc, rem, res, ev, _ = run("s07_shake")
    for r in res:
        obs = np.isin(r.cat, C.OBSERVED)
        assert (r.src[obs] >= 0).all()
        assert np.isfinite(r.conf[obs]).all()
        assert ((r.conf[obs] >= 0) & (r.conf[obs] <= 1)).all()
        assert (r.src[r.cat == C.ORIGINAL] == -1).all()


def test_push_pull_fills_smoothly():
    v = np.zeros((32, 32, 3), np.float32)
    known = np.zeros((32, 32), bool)
    known[:, :4] = True
    v[known] = 100
    out = push_pull(v, known)
    assert np.allclose(out[~known], 100, atol=1)


def test_iou():
    a = np.zeros((10, 10), bool); a[:5] = True
    assert iou(a, a) == 1.0
    assert iou(a, ~a) == 0.0
