#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" -m domainposttrain build-data
"$PYTHON_BIN" -m domainposttrain evaluate \
  --config configs/experiments/offline_base.yaml \
  --output runs/offline-base --overwrite
"$PYTHON_BIN" -m domainposttrain evaluate \
  --config configs/experiments/offline_rag.yaml \
  --output runs/offline-rag --overwrite
"$PYTHON_BIN" -m domainposttrain compare \
  --runs runs/offline-base runs/offline-rag \
  --output runs/offline-comparison

printf '\nOpen runs/offline-comparison/comparison.md\n'
printf 'Offline outputs are smoke tests, not model-quality evidence.\n'
