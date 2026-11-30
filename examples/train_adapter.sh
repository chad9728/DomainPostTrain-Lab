#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-python3}"
CONFIG="${1:-configs/training/lora_r8_clean.yaml}"

"$PYTHON_BIN" -m domainposttrain build-data
"$PYTHON_BIN" -m domainposttrain train --config "$CONFIG"
