#!/usr/bin/env bash
# Stop the X-RAY server started by scripts/start.py / start.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/stop.py "$@"
