"""Ground-truth metrics for synthetic sequences. Observed-pixel recovery is never credited for hallucinated content:
quality numbers are reported separately for observable pixels, and unobservable pixels are scored on whether they
were honestly flagged."""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

from . import config as C


def psnr(err_sq_mean):
    return float(10 * np.log10(255.0 ** 2 / max(err_sq_mean, 1e-10)))


def evaluate(scene, results, remove_used, low_conf=0.45, bad_err=30.0):
    """scene: synth.Scene; results: list[FrameResult]; remove_used: masks handed to the reconstructor."""
    T = len(results)
    se_obs = n_obs = se_all = n_all = ae_obs = 0.0
    ssim_vals, out_mod, temporal = [], [], []
    tot_hole = cov = unres = fb = 0
    conf_px = conf_bad = 0
    unobs_tot = unobs_flag = unobs_claimed = 0
    prev = None
    for t, r in enumerate(results):
        hole = remove_used[t]
        gt = scene.gt[t].astype(np.float32)
        out = r.out.astype(np.float32)
        inp = scene.frames[t].astype(np.float32)
        unobs = scene.unobservable[t] & hole
        obs_mask = hole & ~unobs
        d = (out - gt)
        if hole.any():
            se_all += float((d[hole] ** 2).sum())
            n_all += hole.sum() * 3
        if obs_mask.any():
            se_obs += float((d[obs_mask] ** 2).sum())
            ae_obs += float(np.abs(d[obs_mask]).sum())
            n_obs += obs_mask.sum() * 3
            _, smap = structural_similarity(scene.gt[t], r.out, channel_axis=2, full=True, data_range=255)
            ssim_vals.append(float(smap[obs_mask].mean()))
        outside = ~hole
        out_mod.append(float(np.abs(out[outside] - inp[outside]).mean()))
        cat = r.cat
        tot_hole += int(hole.sum())
        cov += int(np.isin(cat[hole], C.OBSERVED).sum())
        unres += int(np.isin(cat[hole], C.UNRESOLVED).sum())
        fb += int(np.isin(cat[hole], C.FALLBACK).sum())
        confident = hole & np.isin(cat, (C.DIRECT, C.WARPED, C.FUSED))
        if r.conf is not None and np.isfinite(r.conf[hole]).any():
            confident &= np.nan_to_num(r.conf, nan=1.0) >= low_conf
        err = np.abs(d).max(2)
        conf_px += int(confident.sum())
        conf_bad += int((confident & (err > bad_err)).sum())
        unobs_tot += int(unobs.sum())
        unobs_flag += int((unobs & np.isin(cat, C.UNRESOLVED + C.FALLBACK)).sum())
        unobs_claimed += int((unobs & np.isin(cat, C.OBSERVED)).sum())
        if prev is not None:
            both = hole & remove_used[t - 1]
            if both.any():
                dout = out - prev[0]
                dgt = gt - prev[1]
                temporal.append(float(np.abs(dout[both] - dgt[both]).mean()))
        prev = (out, gt)
    return {
        "psnr_observable": round(psnr(se_obs / max(n_obs, 1)), 2) if n_obs else None,
        "psnr_hole_all": round(psnr(se_all / max(n_all, 1)), 2) if n_all else None,
        "mae_observable": round(ae_obs / max(n_obs, 1), 2) if n_obs else None,
        "ssim_observable": round(float(np.mean(ssim_vals)), 4) if ssim_vals else None,
        "coverage_observed": round(cov / max(tot_hole, 1), 4),
        "unresolved": round(unres / max(tot_hole, 1), 4),
        "fallback": round(fb / max(tot_hole, 1), 4),
        "outside_modification": round(float(np.mean(out_mod)), 4),
        "temporal_error": round(float(np.mean(temporal)), 3) if temporal else None,
        "false_confident_rate": round(conf_bad / max(conf_px, 1), 4),
        "unobservable_px": unobs_tot,
        "unobservable_flagged": round(unobs_flag / unobs_tot, 4) if unobs_tot else None,
        "unobservable_claimed_recovered": round(unobs_claimed / unobs_tot, 4) if unobs_tot else None,
    }


def iou(a, b):
    i = np.logical_and(a, b).sum()
    u = np.logical_or(a, b).sum()
    return float(i / u) if u else 1.0


def boundary_f(pred, gt, tol=3):
    """DAVIS-style contour F-measure with a pixel tolerance."""
    import cv2
    def edge(m):
        m = m.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)
    pe, ge = edge(pred), edge(gt)
    if not pe.any() and not ge.any():
        return 1.0
    if not pe.any() or not ge.any():
        return 0.0
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    gd = cv2.dilate(ge.astype(np.uint8), k).astype(bool)
    pd = cv2.dilate(pe.astype(np.uint8), k).astype(bool)
    prec = (pe & gd).sum() / pe.sum()
    rec = (ge & pd).sum() / ge.sum()
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0
