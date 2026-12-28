# Installation

## Support status (be honest with yourself before installing)

| Platform | Status |
|---|---|
| **macOS 27, Apple Silicon (M4, 16 GB), Python 3.13** | **Tested end to end:** fresh clone → setup → upload → select → track → PURE / CLEAN PLATE / AUTO → inspect → export. |
| Other Apple Silicon Macs (M1–M3) | Expected to work; untested. |
| Linux x86_64 + NVIDIA (CUDA) | **Untested.** `setup.py --torch cuda` installs CUDA 12.8 wheels. Please send a hardware report. |
| Linux / Windows, CPU only | **Untested.** Reconstruction is CPU code and should work; SAM 2.1 tracking on a CPU will be slow. |
| Windows | **Untested.** The scripts are written to be cross-platform (no shell scripts are required). |
| Intel Macs | Not supported (no current PyTorch / ONNX Runtime wheels). |

CI runs the test suite (no model weights) on Ubuntu, macOS and Windows runners. A CI pass is not a real-hardware test.

## Requirements

* **Python 3.13** (pinned and tested). If you install [uv](https://docs.astral.sh/uv/), `setup.py` uses it and fetches
  Python 3.13 automatically.
* **FFmpeg + ffprobe** on PATH, with the **libx264** encoder (`doctor.py` checks for it).
  * macOS: `brew install ffmpeg`
  * Ubuntu: `sudo apt install ffmpeg`
  * Windows: `winget install Gyan.FFmpeg`
* **Node.js 20+** and npm, to build the dashboard once.
* **RAM:** 16 GB tested. 8 GB is untested; use the FAST preset and short clips.
* **Disk:**

  | Item | Size |
  |---|---|
  | Python environment | ≈ 1.1 GB on macOS (CUDA wheels: ≈ 3–4 GB more) |
  | SAM 2.1 small | 184 MB |
  | Each project | ≈ 0.2–3 GB, depending on length and resolution |

  The app refuses uploads below 3 GB free and warns below 8 GB.

## Install

```bash
git clone https://github.com/Tech-Side-Quest/x-ray.git
cd x-ray
python3 scripts/setup.py
```

| Option | Effect |
|---|---|
| `--torch cuda` | Linux/Windows with an NVIDIA GPU (CUDA 12.8 wheels, untested) |
| `--torch cpu` | the default on Linux/Windows |
| `--people` | also Grounding DINO (933 MB) for "remove all people" |
| `--lama` | also LaMa (208 MB) for HYBRID's labelled generated fill |
| `--skip-models`, `--skip-frontend` | skip those steps |

Setup is safe to rerun and installs nothing outside the folder.

### Models

```bash
python3 scripts/fetch_models.py            # SAM 2.1 small only (required)
python3 scripts/fetch_models.py --people   # + Grounding DINO base
python3 scripts/fetch_models.py --lama     # + LaMa ONNX
python3 scripts/fetch_models.py --check    # verify hashes of what is installed
```

* Downloads come from Hugging Face at pinned revisions and are checked against SHA-256 ([configs/models.json](../configs/models.json)).
* Set `XRAY_MODELS=/path` to keep models elsewhere.
* The app never downloads anything itself. A missing model produces an error that names the command to run.

### Manual install (if you prefer)

```bash
uv venv .venv --python 3.13 && uv pip install --python .venv/bin/python -r requirements.txt
# Linux/Windows CPU first:  uv pip install --python .venv/bin/python torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python scripts/fetch_models.py
(cd frontend && npm ci && npm run build)
```

## Check and start

```bash
python3 scripts/doctor.py      # versions, device (mps/cuda/cpu), ffmpeg/libx264, models, port; no personal data
python3 scripts/start.py       # http://127.0.0.1:8800   (XRAY_PORT=8810 python3 scripts/start.py for another port)
python3 scripts/stop.py
```

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `XRAY_PORT` | 8800 | server port (always bound to 127.0.0.1) |
| `XRAY_DATA` | `data/` | projects and benchmark outputs |
| `XRAY_MODELS` | `models/` | model weights |
| `XRAY_SAM` | `small` | `tiny` / `base-plus` (fetch with `--sam`) |
| `XRAY_DAVIS` | `data/datasets/DAVIS` | optional local DAVIS 2017 copy for research benchmarks |
| `XRAY_CUTOUTS` | (auto) | `procedural` forces the procedural figure in the environment benchmark |

## Run the tests

```bash
.venv/bin/python -m pytest -q -rs     # about 4 minutes on an M4; needs ffmpeg, no models or datasets
```

## Uninstall

Delete the folder. Nothing is installed elsewhere, except uv's or pip's download cache and npm's cache.
