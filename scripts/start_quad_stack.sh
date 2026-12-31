#!/usr/bin/env bash
set -euo pipefail

# Start Quad-Silicon Soma bridges (WSL2 NAT mode -> Windows loopback ports).
# Always start Windows servers FIRST (llama-server :18081, flm :52625, hw_probe :52626)
# before launching bridges on matching ports to avoid wslrelay loopback loops.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="${SOMA_PY:-python3}"

"$PY" "$REPO_ROOT/src/quad_soma/win_fast_bridge.py" --port 25625 --target-port 52625 &
"$PY" "$REPO_ROOT/src/quad_soma/win_fast_bridge.py" --port 25626 --target-port 52626 &
echo "Fast bridges started: WSL :25625 -> win :52625 (FastFlowLM System 1), WSL :25626 -> win :52626 (hw probe)"
echo "Ensure llama-server.exe is already listening on win :18081 before bridging :18081."
wait
