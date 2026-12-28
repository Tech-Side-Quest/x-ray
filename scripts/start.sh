#!/usr/bin/env bash
# Start X-RAY Studio (wrapper for the cross-platform scripts/start.py).
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/start.py "$@"
