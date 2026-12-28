#!/usr/bin/env python3
"""Stop the X-RAY server started by scripts/start.py (only that process, identified by runtime/server.pid)."""
from __future__ import annotations

import os
import signal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIDF = ROOT / "runtime" / "server.pid"


def main() -> int:
    if not PIDF.exists():
        print("No runtime/server.pid: nothing started by start.py")
        return 0
    pid = int(PIDF.read_text().strip() or 0)
    try:
        import psutil
        p = psutil.Process(pid)
        if "xray.server" not in " ".join(p.cmdline()):
            print(f"pid {pid} is not an X-RAY server (already stopped)")
        else:
            p.terminate()
            p.wait(10)
            print(f"Stopped X-RAY (pid {pid})")
    except ImportError:
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to pid {pid}")
    except Exception as exc:  # noqa: BLE001
        print(f"pid {pid}: {type(exc).__name__} (already stopped?)")
    PIDF.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
