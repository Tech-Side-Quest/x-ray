#!/usr/bin/env python3
"""Download X-RAY's model weights from Hugging Face at pinned revisions and verify their SHA-256.

    python scripts/fetch_models.py                 # SAM 2.1 small only (184 MB): enough for click-to-remove
    python scripts/fetch_models.py --people        # + Grounding DINO base (933 MB) for "remove all people"
    python scripts/fetch_models.py --lama          # + LaMa ONNX (208 MB) for HYBRID's labelled generative fill
    python scripts/fetch_models.py --sam base-plus # + another SAM 2.1 size (tiny 156 MB / base-plus 323 MB)
    python scripts/fetch_models.py --all           # everything above
    python scripts/fetch_models.py --check         # verify what is installed, download nothing

Files go to models/<folder>/ (or $XRAY_MODELS). Nothing is downloaded at runtime by the app itself.
The weights keep their own licences (MODEL_LICENSES.md); X-RAY's MIT licence does not cover them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv import ensure_venv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs" / "models.json").read_text())["models"]


def models_dir() -> Path:
    return Path(os.environ.get("XRAY_MODELS", ROOT / "models"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def state(name: str) -> str:
    m = SPEC[name]
    d = models_dir() / m["folder"]
    if not all((d / f).exists() for f in m["files"]):
        return "missing"
    return "ok" if sha256(d / m["weights"]) == m["sha256"] else "BAD HASH"


def fetch(name: str) -> bool:
    from huggingface_hub import hf_hub_download
    m = SPEC[name]
    d = models_dir() / m["folder"]
    if state(name) == "ok":
        print(f"   ok        {name} (already installed)")
        return True
    need = m["bytes"] / 1e9 * 1.1 + 0.2
    free = shutil.disk_usage(models_dir().parent if not models_dir().exists() else models_dir()).free / 1e9
    if free < need:
        print(f"   SKIPPED   {name}: needs about {need:.1f} GB free, {free:.1f} GB available")
        return False
    print(f"   download  {name}  {m['repo']} @ {m['revision'][:10]}  ({m['bytes'] / 1e6:.0f} MB, {m['licence']})", flush=True)
    d.mkdir(parents=True, exist_ok=True)
    for f in m["files"]:
        hf_hub_download(m["repo"], f, revision=m["revision"], local_dir=str(d))
    got = sha256(d / m["weights"])
    if got != m["sha256"]:
        bad = d / (m["weights"] + ".bad")
        (d / m["weights"]).replace(bad)
        print(f"   BAD HASH  {name}: expected {m['sha256'][:16]}…, got {got[:16]}… (moved aside as {bad.name})")
        return False
    print(f"   verified  {name}  sha256 {got[:16]}…")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", action="store_true", help="Grounding DINO base (933 MB) for 'remove all people'")
    ap.add_argument("--lama", action="store_true", help="LaMa ONNX (208 MB) for HYBRID's generated fill")
    ap.add_argument("--sam", choices=["tiny", "base-plus"], action="append", default=[], help="extra SAM 2.1 size")
    ap.add_argument("--all", action="store_true", help="all of the above")
    ap.add_argument("--check", action="store_true", help="only report what is installed")
    a = ap.parse_args()
    if a.check:
        bad = 0
        for n, m in SPEC.items():
            s = state(n)
            bad += m["required"] and s != "ok"
            print(f"   {s:9} {n:20} {'required' if m['required'] else 'optional ' + m['flag']}")
        return 1 if bad else 0
    want = ["sam2.1-small"]
    if a.people or a.all:
        want.append("grounding-dino-base")
    if a.lama or a.all:
        want.append("lama")
    for v in (["tiny", "base-plus"] if a.all else a.sam):
        want.append(f"sam2.1-{v}")
    total = sum(SPEC[n]["bytes"] for n in want) / 1e6
    print(f"Models: {', '.join(want)}  (up to {total:.0f} MB) -> models/")
    ok = all([fetch(n) for n in want])
    if not ok:
        print("Some models were not installed; see above. X-RAY reports missing models when a feature needs them.")
    return 0 if ok else 1


if __name__ == "__main__":
    ensure_venv()
    raise SystemExit(main())
