"""Paths, provenance categories and shared constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("XRAY_DATA", ROOT / "data"))
JOBS = DATA / "jobs"
BENCH = DATA / "bench"
MODELS = Path(os.environ.get("XRAY_MODELS", ROOT / "models"))
ARTIFACTS = ROOT / "artifacts"


class ModelMissing(RuntimeError):
    """A model's weights are not installed. The message says which and how to fetch them (never a local path)."""

    def __init__(self, what: str, folder: str, flag: str = ""):
        super().__init__(f"{what} weights are not installed (expected in models/{folder}/). "
                         f"Run: python scripts/fetch_models.py{(' ' + flag) if flag else ''}")


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MiB, on every OS.
    ru_maxrss is bytes on macOS and KiB on Linux; Windows has no `resource` module (psutil peak working set)."""
    try:
        import resource
        import sys
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2 ** 20 if sys.platform == "darwin" else r / 1024
    except ImportError:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2 ** 20


def require_model(path: Path, what: str, flag: str = "") -> None:
    if not path.exists():
        raise ModelMissing(what, path.parent.name, flag)
FRONTEND_DIST = ROOT / "frontend" / "dist"

# --- pixel provenance categories (uint8 codes stored per pixel) -------------------------------------------
# Every output pixel belongs to exactly one category. Anything that went through warping, resampling, blending
# or photometric correction is NOT labelled ORIGINAL.
ORIGINAL = 0        # untouched pixel of the target frame (outside the removal region)
DIRECT = 1          # copied from ONE other frame at the same pixel position (identity transform, no resampling)
WARPED = 2          # ONE other frame, geometrically warped / resampled (homography and/or local flow)
FUSED = 3           # robust blend of SEVERAL observed source frames
LOW_CONF = 4        # filled from observations, but the reliability score is below the configured threshold
UNOBSERVED = 5      # no frame in the searched range ever showed this background (left untouched or filled by fallback)
UNRELIABLE = 6      # observations exist but every one was rejected by the reliability checks
INTERPOLATED = 7    # classical smooth interpolation from surrounding pixels (fallback, NOT observed)
GENERATED = 8       # learned inpainting (LaMa fallback, NOT observed)
PLATE = 9           # HYBRID: background-plate value (seen at some time, but the per-frame checks could not verify it)
# Phase III CLEAN PLATE: one coherent patch from ONE verified clean, settled moment whose surroundings matched the target
# frame's scene state. A genuine observation of the background, but of a different moment (see docs/phase3).
CLEAN_DIRECT = 10   # clean plate copied at the same pixel position (identity transform, no resampling)
CLEAN_WARPED = 11   # clean plate geometrically reprojected (homography of the shot chain, resampled)

CATEGORY_NAMES = {
    ORIGINAL: "ORIGINAL FOOTAGE",
    DIRECT: "RECOVERED · SAME POSITION",
    WARPED: "RECOVERED · GEOMETRICALLY WARPED",
    FUSED: "RECOVERED · MULTI-FRAME FUSION",
    LOW_CONF: "RECOVERED · LOW RELIABILITY",
    UNOBSERVED: "UNRESOLVED · NEVER OBSERVED",
    UNRELIABLE: "UNRESOLVED · OBSERVED BUT UNRELIABLE",
    INTERPOLATED: "FALLBACK · CLASSICAL INTERPOLATION",
    GENERATED: "FALLBACK · GENERATIVE INPAINTING (LaMa)",
    PLATE: "FALLBACK · BACKGROUND PLATE (UNVERIFIED)",
    CLEAN_DIRECT: "CLEAN PLATE · DIRECT OBSERVATION",
    CLEAN_WARPED: "CLEAN PLATE · GEOMETRICALLY REPROJECTED",
}
CLEAN = (CLEAN_DIRECT, CLEAN_WARPED)
TEMPORAL = (DIRECT, WARPED, FUSED, LOW_CONF)          # per-pixel temporal reconstruction (V1 / PURE / HYBRID evidence)
OBSERVED = TEMPORAL + CLEAN
UNRESOLVED = (UNOBSERVED, UNRELIABLE)
FALLBACK = (INTERPOLATED, GENERATED, PLATE)

# BGR colours for the Reality Map (TSQ palette: lime, sky, lavender, red)
CATEGORY_BGR = {
    ORIGINAL: (40, 40, 40),
    DIRECT: (0, 255, 212),       # lime  #D4FF00
    WARPED: (255, 191, 128),     # sky   #80BFFF
    FUSED: (255, 179, 197),      # lavender #C5B3FF
    LOW_CONF: (0, 170, 255),     # amber
    UNOBSERVED: (40, 40, 255),   # red
    UNRELIABLE: (140, 60, 255),  # pink-red
    INTERPOLATED: (200, 200, 200),
    GENERATED: (255, 255, 255),
    PLATE: (160, 120, 90),
    CLEAN_DIRECT: (240, 255, 0),     # cyan  #00FFF0
    CLEAN_WARPED: (255, 123, 61),    # blue  #3D7BFF
}

# Environmental-impact layers (prov key "env", CLEAN PLATE runs only): what a restored pixel was restored FROM
ENV_NONE, ENV_PERSON, ENV_SHADOW, ENV_SURFACE, ENV_PERSIST, ENV_MANUAL = 0, 1, 2, 3, 4, 5
ENV_NAMES = {ENV_NONE: "not in the affected region", ENV_PERSON: "removed person (segmentation mask)",
             ENV_SHADOW: "cast shadow of a removed person", ENV_SURFACE: "surface disturbance next to a removed person",
             ENV_PERSIST: "lingering disturbance after the person moved away", ENV_MANUAL: "affected region added by hand"}
