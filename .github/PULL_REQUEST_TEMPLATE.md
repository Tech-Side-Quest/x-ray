## What does this change?

<!-- One or two sentences. Link the issue: Fixes #123 -->

## How was it tested?

- [ ] `.venv/bin/python -m pytest -q -rs` passes (state skipped tests and why)
- [ ] `cd frontend && npm run build` passes, or no frontend change
- [ ] Quality claims are backed by a synthetic scene with ground truth or shareable footage

**Hardware tested on** (OS, CPU/GPU, PyTorch device):

## Checklist

- [ ] No footage, personal data, tokens, `.env` files, model weights or datasets in the diff
- [ ] Provenance stays honest: nothing generated or interpolated is labelled or counted as observed
- [ ] Numbers in docs/UI come from real measurements; untested things are labelled untested
- [ ] `CHANGELOG.md` updated; any new model or dependency has a verified licence recorded in `THIRD_PARTY_NOTICES.md`
