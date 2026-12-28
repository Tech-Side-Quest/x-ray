# Third-party notices

X-RAY's own source code is MIT-licensed ([LICENSE](LICENSE)). It **depends on** the software below, which is
installed by `pip` / `npm` from the original publishers. None of it is vendored into or redistributed by this repository,
except that the production dashboard build (`frontend/dist`, built locally, git-ignored) bundles React and the two
font packages.
No code is copied from other Tech Side Quest projects or from any research codebase. Model weights:
[MODEL_LICENSES.md](MODEL_LICENSES.md).

## Python (pinned in `requirements.txt`)

| Package | Version | Licence |
|---|---|---|
| torch / torchvision | 2.15.0 / 0.29.2 | BSD-3-Clause |
| transformers | 5.27.1 | Apache-2.0 |
| tokenizers / safetensors | 0.23.3 / 0.8.0 | Apache-2.0 |
| huggingface_hub | 2.8.0 | Apache-2.0 |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 (OpenCV). The wheel bundles FFmpeg libraries under LGPL-2.1+ and other components; see the wheel's own `LICENSE-3RD-PARTY.txt`. |
| numpy / scipy / scikit-image | 2.5.5 / 1.18.1 / 0.26.0 | BSD-3-Clause |
| onnxruntime | 1.32.0 | MIT |
| fastapi | 0.168.0 | MIT |
| uvicorn | 0.40.0 | BSD-3-Clause |
| python-multipart | 0.0.31 | Apache-2.0 |
| psutil | 7.1.0 | BSD-3-Clause |
| pillow | 13.0.0 | MIT-CMU (HPND) |
| pytest / httpx (dev only) | 9.2.0 / 0.29.0 | MIT / BSD-3-Clause |

SIFT (used through OpenCV) has been patent-free since March 2020.

## Frontend (pinned in `frontend/package-lock.json`)

| Package | Licence |
|---|---|
| react, react-dom 19.3.1 | MIT |
| @fontsource/poppins 5.3.1, @fontsource/ibm-plex-mono 5.3.2 | MIT packaging; the fonts are SIL Open Font License 1.1 |
| vite 8.4.5, @vitejs/plugin-react 6.4.0 (build only) | MIT |
| typescript 7.1.2 (build only) | Apache-2.0 |
| lightningcss (transitive, build only) | MPL-2.0 (used unmodified as a build tool; not shipped in the app) |

The full transitive list (73 packages: MIT 34, Apache-2.0 23, MPL-2.0 12, OFL-1.1 2, ISC 1, BSD-3-Clause 1) is in
`frontend/package-lock.json`.

## System tools

**FFmpeg / ffprobe** are required and are called as external programs; they are not linked or redistributed. Exports use
libx264, which is GPL-licensed. Your FFmpeg build's licence applies to the programs you installed.

## Research acknowledgements

X-RAY implements and combines established techniques; it doesn't claim them as inventions. See
[docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) for the full list. Key influences:
* Granados et al., *Background Inpainting for Videos with Dynamic Objects and a Free-moving Camera* (ECCV 2012):
  homography-aligned background recovery from other frames.
* Wexler, Shechtman & Irani, *Space-Time Completion of Video* (TPAMI 2007).
* Huang et al., *Temporally Coherent Completion of Dynamic Video* (SIGGRAPH Asia 2016).
* Lowe (SIFT), Fischler & Bolles (RANSAC), Barath et al. (MAGSAC++), Kroeger et al. (DIS flow), Gortler et al. (push-pull).
* Ravi et al., *SAM 2*; Liu et al., *Grounding DINO*; Suvorov et al., *LaMa*.
