#!/usr/bin/env python3
"""Start X-RAY Studio on http://127.0.0.1:8800 (XRAY_PORT to change). Builds the dashboard if it is missing or stale.
Stop it with: python3 scripts/stop.py  (stops only the process this script started)."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def stale() -> bool:
    dist = ROOT / "frontend" / "dist" / "index.html"
    if not dist.exists():
        return True
    t = dist.stat().st_mtime
    return any(p.stat().st_mtime > t for p in (ROOT / "frontend" / "src").rglob("*") if p.is_file())


def main() -> int:
    port = int(os.environ.get("XRAY_PORT", "8800"))
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            print(f"Port {port} is already in use. If that is X-RAY, open http://127.0.0.1:{port} ; otherwise set XRAY_PORT.")
            return 1
    py = VENV_PY if VENV_PY.exists() else None
    if py is None:
        print("Python environment missing. Run: python3 scripts/setup.py")
        return 1
    if stale():
        npm = shutil.which("npm")
        if not npm:
            print("The dashboard is not built and npm was not found. Install Node.js 20+ and rerun.")
            return 1
        print("Building dashboard…")
        if not (ROOT / "frontend" / "node_modules").exists():
            subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=ROOT / "frontend", check=True)
        subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", check=True)
    (ROOT / "runtime").mkdir(exist_ok=True)
    log = open(ROOT / "runtime" / "server.log", "ab")
    kw = {"creationflags": 0x00000200} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen([str(py), "-m", "xray.server", "--port", str(port)], cwd=ROOT, stdout=log, stderr=log, **kw)
    (ROOT / "runtime" / "server.pid").write_text(str(proc.pid))
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2):
                print(f"PROJECT X-RAY running: http://127.0.0.1:{port}  (pid {proc.pid}, log runtime/server.log)")
                return 0
        except Exception:  # noqa: BLE001
            if proc.poll() is not None:
                print("The server exited during start-up; see runtime/server.log")
                return 1
            time.sleep(0.5)
    print("Server did not answer within 60 s; see runtime/server.log")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
