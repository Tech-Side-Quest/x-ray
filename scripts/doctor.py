#!/usr/bin/env python3
"""X-RAY diagnostics: paste the output into a GitHub issue (review it first).

    python3 scripts/doctor.py          # quick checks
    python3 scripts/doctor.py --json   # machine-readable

Privacy: prints no user names, host names, IP addresses or file paths (paths are relative to the repository).
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _venv import ensure_venv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "torchvision", "transformers", "numpy", "cv2", "scipy", "skimage", "onnxruntime", "fastapi",
            "uvicorn", "huggingface_hub", "psutil"]


def _ver(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=15)
        return (out.stdout or out.stderr).strip().splitlines()[0][:80]
    except Exception as exc:  # noqa: BLE001
        return f"error: {type(exc).__name__}"


def collect() -> dict:
    r: dict = {"xray": {}, "system": {}, "python": {}, "torch": {}, "tools": {}, "models": {}, "frontend": {},
               "port": {}, "problems": [], "notes": []}
    sys.path.insert(0, str(ROOT))
    try:
        from xray import __version__
    except Exception:  # noqa: BLE001
        __version__ = None
    r["xray"]["version"] = __version__
    r["system"] = {"os": platform.system(), "os_release": platform.release(), "machine": platform.machine(),
                   "cpu_count": os.cpu_count()}
    try:
        import psutil
        r["system"]["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        r["system"]["disk_free_gb"] = round(psutil.disk_usage(str(ROOT)).free / 1e9, 1)
        if r["system"]["ram_gb"] < 16:
            r["notes"].append("less than 16 GB RAM: use the FAST preset and short clips (tested only on 16 GB)")
        if r["system"]["disk_free_gb"] < 8:
            r["problems"].append("less than 8 GB free disk: projects need ~0.5-3 GB each; the app refuses uploads below 3 GB")
    except Exception:  # noqa: BLE001
        pass
    r["python"] = {"version": platform.python_version(), "tested": "3.13"}
    if sys.version_info[:2] != (3, 13):
        r["notes"].append(f"Python {platform.python_version()} is untested (pins are tested on 3.13)")
    pk = {}
    for n in PACKAGES:
        try:
            m = importlib.import_module(n)
            pk[n] = getattr(m, "__version__", "installed")
        except Exception as exc:  # noqa: BLE001
            pk[n] = None if isinstance(exc, ImportError) else f"import error: {str(exc).splitlines()[0][:100]}"
    r["python"]["packages"] = pk
    for n in ("torch", "transformers", "numpy", "cv2", "fastapi"):
        if not pk.get(n) or str(pk[n]).startswith("import error"):
            r["problems"].append(f"package '{n}' missing or broken: run python3 scripts/setup.py")
    if pk.get("torch") and not str(pk["torch"]).startswith("import error"):
        import torch
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        r["torch"] = {"device": dev, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
        if dev == "cuda":
            r["torch"]["gpu"] = torch.cuda.get_device_name(0)
            r["notes"].append("CUDA has not been tested by the maintainers; please share a hardware report")
        if dev == "cpu":
            r["notes"].append("no GPU: SAM 2.1 tracking runs on the CPU (slow, untested); reconstruction is CPU anyway")
    r["tools"] = {"ffmpeg": _ver(["ffmpeg", "-version"]), "ffprobe": _ver(["ffprobe", "-version"]),
                  "node": _ver(["node", "--version"]), "npm": _ver(["npm", "--version"])}
    if not r["tools"]["ffmpeg"] or not r["tools"]["ffprobe"]:
        r["problems"].append("ffmpeg/ffprobe not found on PATH (docs/TROUBLESHOOTING.md)")
    elif shutil.which("ffmpeg"):
        enc = subprocess.run([shutil.which("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        r["tools"]["libx264"] = "libx264" in enc
        if "libx264" not in enc:
            r["problems"].append("your ffmpeg has no libx264 encoder: exports will fail (install a full ffmpeg build)")
    try:
        spec = json.loads((ROOT / "configs" / "models.json").read_text())["models"]
        md = Path(os.environ.get("XRAY_MODELS", ROOT / "models"))
        for n, m in spec.items():
            ok = all((md / m["folder"] / f).exists() for f in m["files"])
            r["models"][n] = {"installed": ok, "required": m["required"], "mb": round(m["bytes"] / 1e6)}
            if m["required"] and not ok:
                r["problems"].append(f"required model '{n}' missing: python3 scripts/fetch_models.py")
        r["notes"].append("model files are checked for presence only; verify hashes with: python3 scripts/fetch_models.py --check")
    except Exception as exc:  # noqa: BLE001
        r["problems"].append(f"configs/models.json unreadable: {type(exc).__name__}")
    dist = ROOT / "frontend" / "dist" / "index.html"
    r["frontend"] = {"built": dist.exists()}
    if not dist.exists():
        r["problems"].append("dashboard not built: cd frontend && npm ci && npm run build")
    port = int(os.environ.get("XRAY_PORT", "8800"))
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            r["port"][str(port)] = "free"
        except OSError:
            r["port"][str(port)] = "in use (X-RAY already running, or set XRAY_PORT)"
    return r


def scrub(text: str) -> str:
    for s in sorted({str(ROOT), str(Path.home()), os.environ.get("USER", ""), os.environ.get("USERNAME", ""),
                     socket.gethostname()}, key=len, reverse=True):
        if s and len(s) > 2:
            text = text.replace(s, "<redacted>")
    return text


def main() -> int:
    r = collect()
    if "--json" in sys.argv:
        print(scrub(json.dumps(r, indent=1)))
        return 1 if r["problems"] else 0
    lines = [f"PROJECT X-RAY {r['xray'].get('version')} diagnostics",
             f"system   {r['system'].get('os')} {r['system'].get('os_release')} {r['system'].get('machine')}, "
             f"{r['system'].get('ram_gb')} GB RAM, {r['system'].get('disk_free_gb')} GB free",
             f"python   {r['python']['version']} (tested 3.13)",
             f"torch    {r['python']['packages'].get('torch')}  device: {r['torch'].get('device')}",
             f"ffmpeg   {r['tools'].get('ffmpeg')}  libx264: {r['tools'].get('libx264')}",
             f"node     {r['tools'].get('node')}  dashboard built: {r['frontend']['built']}"]
    for n, m in r["models"].items():
        lines.append(f"model    {n:20} {'installed' if m['installed'] else 'missing  '}  "
                     f"{'required' if m['required'] else 'optional'}  {m['mb']} MB")
    lines.append(f"port     {', '.join(f'{k}: {v}' for k, v in r['port'].items())}")
    for n in r["notes"]:
        lines.append(f"note     {n}")
    for pr in r["problems"]:
        lines.append(f"PROBLEM  {pr}")
    lines.append("OK: ready to run python3 scripts/start.py" if not r["problems"] else f"{len(r['problems'])} problem(s)")
    print(scrub("\n".join(lines)))
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    ensure_venv()
    raise SystemExit(main())
