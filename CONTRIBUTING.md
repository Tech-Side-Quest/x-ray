# Contributing to PROJECT X-RAY

X-RAY is experimental. It fails on plenty of footage, and the failures are where the interesting work is. Contributions
of every size are welcome: a hardware report, a failure case, a doc fix, or a new engine idea.

## Ground rules

1. **Evidence over impressions.** Claims of better quality need numbers: a synthetic scene (`xray/synth.py`) with ground
   truth, or a before/after on footage you are allowed to share. "Looks better" alone is not enough.
2. **Never mislabel a pixel.** Every output pixel has a provenance category (see
   [docs/RECONSTRUCTION_MODES.md](docs/RECONSTRUCTION_MODES.md)). A change must never make generated or interpolated pixels
   look observed, or count them as recovered.
3. **Only share footage you have the right to share.** That means no clips of people who didn't agree, and no copyrighted
   stock or YouTube downloads. Prefer synthetic scenes for tests and bug reports.
4. **No model weights, videos or datasets in Git** (including Git LFS). Models are fetched by `scripts/fetch_models.py`
   from pinned revisions.
5. **Licences:** a new model or dependency needs a verified licence that allows use and redistribution of X-RAY's code.
   Record it in `THIRD_PARTY_NOTICES.md` / `MODEL_LICENSES.md`. Non-commercial models (for example ProPainter or
   E2FGVI) can't become part of the engine.

## Development setup

```bash
python3 scripts/setup.py            # .venv, pinned packages, SAM 2.1 small, dashboard build
.venv/bin/python -m pytest -q -rs   # full suite (about 4 min on an Apple M4); no model weights needed
cd frontend && npm run build        # type-check + production build (tsc -b && vite build)
```

Tests use a temporary data directory and never touch your projects. Tests that need real model weights don't exist
yet. Model-dependent behaviour is checked by hand (see [docs/TESTING.md](docs/TESTING.md)).

## Pull requests

* One topic per PR. Link the issue it addresses.
* Add a regression test for every bug fix. The synthetic scenes make this cheap.
* Run the full test suite and the frontend build.
* State the hardware you tested on.
* Update `CHANGELOG.md` under "Unreleased".

## Good first areas

See the issues labelled *good first issue*. Typical ones: Windows/Linux validation, a full synthetic benchmark of the
current default engine, low-memory settings, and clearer error messages.
