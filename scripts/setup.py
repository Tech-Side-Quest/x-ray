#!/usr/bin/env python3
"""PROJECT X-RAY setup. Safe to rerun; changes nothing outside this folder (models go to models/, Python to .venv/).

    python3 scripts/setup.py                  # macOS (Apple Silicon): MPS. Linux/Windows: CPU PyTorch
    python3 scripts/setup.py --torch cuda     # Linux/Windows + NVIDIA GPU (PyTorch CUDA 12.8 wheels, ~3 GB, UNTESTED)
    python3 scripts/setup.py --people --lama  # also the optional models (+933 MB, +208 MB)

Steps: check tools -> create .venv (Python 3.13) -> install pinned packages -> download SAM 2.1 small (184 MB,
SHA-256 verified) -> build the dashboard -> run diagnostics. No administrator rights; nothing installed globally.
Tested end to end on macOS 27 / Apple M4 only. Linux and Windows steps exist but are unverified on real machines.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # Windows consoles/pipes may not be UTF-8
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
PY = "3.13"
TORCH = {"torch": "2.15.0", "torchvision": "0.29.2"}
TORCH_INDEX = {"cpu": "https://download.pytorch.org/whl/cpu", "cuda": "https://download.pytorch.org/whl/cu128"}
HINTS = {
    "ffmpeg": {"darwin": "brew install ffmpeg", "linux": "sudo apt install ffmpeg", "win32": "winget install Gyan.FFmpeg"},
    "node": {"darwin": "brew install node", "linux": "install Node.js 20+ (https://nodejs.org or your package manager)",
             "win32": "winget install OpenJS.NodeJS.LTS"},
    "python": {"darwin": "brew install python@3.13  (or install uv: https://docs.astral.sh/uv/)",
               "linux": "install uv (https://docs.astral.sh/uv/) or python3.13 + python3.13-venv",
               "win32": "winget install Python.Python.3.13  (or install uv)"},
}


def plat() -> str:
    return "win32" if WINDOWS else ("darwin" if sys.platform == "darwin" else "linux")


def say(msg: str) -> None:
    print(f"\n== {msg}", flush=True)


def run(cmd, **kw) -> None:
    print("   $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def make_venv(p: str) -> bool:
    uv = shutil.which("uv")
    if uv:                                     # uv can fetch a managed Python 3.13 if none is installed
        run([uv, "venv", str(VENV), "--python", PY, "--seed"])
        return True
    cands = [["py", f"-{PY}"]] if WINDOWS else [[f"python{PY}"]]
    if sys.version_info[:2] == tuple(map(int, PY.split("."))):
        cands.insert(0, [sys.executable])
    for c in cands:
        if shutil.which(c[0]):
            run(c + ["-m", "venv", str(VENV)])
            return True
    print(f"Python {PY} was not found. {HINTS['python'][p]}")
    return False


def pip(args) -> None:
    uv = shutil.which("uv")
    if uv:
        run([uv, "pip", "install", "--python", str(VENV_PY), *args])
    else:
        run([VENV_PY, "-m", "pip", "install", *args])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto = default wheel on macOS (MPS), CPU wheels on Linux/Windows")
    ap.add_argument("--people", action="store_true", help="also download Grounding DINO (933 MB)")
    ap.add_argument("--lama", action="store_true", help="also download LaMa (208 MB)")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--skip-frontend", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    p = plat()
    say(f"System: {platform.system()} {platform.machine()}, this Python {platform.python_version()}")
    if p == "darwin" and platform.machine() != "arm64":
        print("Intel Macs are not supported (no current PyTorch / ONNX Runtime wheels for x86_64 macOS).")
        return 1

    say("Checking tools")
    missing = []
    for tool, hint in (("ffmpeg", "ffmpeg"), ("ffprobe", "ffmpeg"), ("node", "node"), ("npm", "node")):
        if tool in ("node", "npm") and a.skip_frontend:
            continue
        found = shutil.which(tool)
        print(f"   {'ok     ' if found else 'MISSING'} {tool}")
        if not found:
            missing.append(f"{tool}: {HINTS[hint][p]}")
    if missing:
        print("\nInstall the missing tools, open a new terminal, and rerun this script:")
        for m in dict.fromkeys(missing):
            print("   " + m)
        return 1
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"   disk free: {free:.1f} GB (setup needs about 3 GB on macOS, more with CUDA wheels)")
    if free < 3:
        print("Not enough free disk space.")
        return 1

    say(f"Python environment (.venv, Python {PY})")
    if VENV_PY.exists():
        print("   .venv exists; reusing it")
    elif not make_venv(p):
        return 1

    say("Python packages (pinned)")
    choice = a.torch if a.torch != "auto" else ("default" if p == "darwin" else "cpu")
    if choice != "default" and p != "darwin":
        print(f"   PyTorch {TORCH['torch']} from {TORCH_INDEX[choice]}")
        pip([f"{k}=={v}" for k, v in TORCH.items()] + ["--index-url", TORCH_INDEX[choice]])
    pip(["-r", "requirements.txt"])

    if not a.skip_models:
        say("Models (pinned revisions, SHA-256 verified)")
        run([VENV_PY, "scripts/fetch_models.py"] + (["--people"] if a.people else []) + (["--lama"] if a.lama else []))

    if not a.skip_frontend:
        say("Dashboard build")
        npm = shutil.which("npm")
        run([npm, "ci", "--no-audit", "--no-fund"], cwd=ROOT / "frontend")
        run([npm, "run", "build"], cwd=ROOT / "frontend")

    say("Diagnostics")
    subprocess.call([str(VENV_PY), "scripts/doctor.py"])
    say("Done. Start X-RAY Studio with:  python3 scripts/start.py   ->  http://127.0.0.1:8800")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"\nSetup stopped: a step failed with exit code {exc.returncode}. Fix the error above and rerun "
              "(finished steps are reused). Diagnostics: python3 scripts/doctor.py")
        raise SystemExit(1)
