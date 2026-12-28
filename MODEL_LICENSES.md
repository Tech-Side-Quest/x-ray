# Model licences

**X-RAY's MIT licence covers X-RAY's own source code only. It doesn't change the terms of any model, dataset or footage.**
This repository contains **no model weights**. `scripts/fetch_models.py` downloads them from Hugging Face at the pinned
revisions in [`configs/models.json`](configs/models.json) and checks their SHA-256. Licences were checked on 2026-12-28
against each model card (Hugging Face API `cardData.license`) and the upstream code repositories.

| Model | Used for | Default? | Download | Weights licence | Code licence |
|---|---|---|---|---|---|
| **SAM 2.1 Hiera-small** (Meta), `facebook/sam2.1-hiera-small` @ `ee5bba1d82` | click / box / brush selection, video mask propagation, person boxes → masks | **yes, required** | 184 MB (46.1 M params) | Apache-2.0 | Apache-2.0 ([facebookresearch/sam2](https://github.com/facebookresearch/sam2)); run through 🤗 Transformers (Apache-2.0) |
| SAM 2.1 Hiera-tiny / base+, `facebook/sam2.1-hiera-{tiny,base-plus}` | alternative sizes (`XRAY_SAM`) | optional | 156 / 323 MB | Apache-2.0 | Apache-2.0 |
| **Grounding DINO base** (IDEA Research), `IDEA-Research/grounding-dino-base` @ `12bdfa3120` | "remove all people" text-prompt detector | optional (`--people`) | 933 MB (233 M params) | Apache-2.0 | Apache-2.0 (via 🤗 Transformers) |
| **LaMa** big-lama, ONNX export `Carve/LaMa-ONNX` @ `c3c0c9e468` | HYBRID fallback for never-observed pixels; output always labelled **GENERATED** | optional (`--lama`), off by default | 208 MB | Apache-2.0 (model card) | Apache-2.0 ([advimman/lama](https://github.com/advimman/lama)) |

**What the engine itself uses:** the reconstruction engines (PURE, HYBRID, CLEAN PLATE, V1) contain **no learned weights**.
They use classical algorithms: SIFT, MAGSAC homographies, DIS optical flow, robust voting and push-pull diffusion,
all through OpenCV and NumPy. Learned models are used only to select and track what to remove, and optionally to fill
never-observed pixels in HYBRID.

## Caveats you should know

* **Training data.** A permissive weights licence says nothing about the training data. LaMa was trained on Places2, and
  SAM 2 on SA-V and other data. If you use X-RAY commercially, read each model card and decide for yourself. X-RAY gives
  no legal advice.
* **Generated pixels are not footage.** LaMa output is a plausible guess. X-RAY labels it GENERATED everywhere (Reality
  Inspector, statistics, export file tags) and never counts it as recovered.
* **Upstream terms can change.** The revisions are pinned, but always check the current model cards.

## Evaluated and deliberately NOT included

| Model | Why it is not in X-RAY |
|---|---|
| **ProPainter** (NTU S-Lab License 1.0, non-commercial) | Generative video inpainting with a non-commercial licence for code and weights. It was used once, locally and outside this repository, as a research comparison (results summarised in docs/KNOWN_LIMITATIONS.md §28). No ProPainter code, weights, environment or rendered output is included or redistributed. |
| E2FGVI, STTN, FuseFormer, CoTracker | Non-commercial or research-only licences, or generative by design. Not installed, not used. |
| Depth Anything V2 Base/Large | CC BY-NC 4.0. (The Small model is Apache-2.0 and would be the candidate for depth-aware geometry; it is not used yet.) |
| VGGT, Apple SHARP, SDXL checkpoints | Not used by X-RAY. |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software and [ASSET_LICENSES.md](ASSET_LICENSES.md) for media and
datasets.
