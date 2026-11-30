#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-python3}"
ADAPTER="${ADAPTER:-$ROOT/artifacts/lora-r8-clean}"
PREFIX="${RUN_PREFIX:-runs/qwen25-05b}"

if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
  printf 'Missing trained adapter: %s\n' "$ADAPTER" >&2
  printf 'Run examples/train_adapter.sh first or set ADAPTER.\n' >&2
  exit 1
fi

run_eval() {
  local config="$1"
  local output="$2"
  shift 2
  "$PYTHON_BIN" -m domainposttrain evaluate \
    --config "$config" --output "$output" --overwrite "$@"
}

# The held-out test set is evaluated after validation-based configuration selection.
run_eval configs/experiments/base.yaml "$PREFIX/base-test"
run_eval configs/experiments/sft.yaml "$PREFIX/sft-test" --adapter-path "$ADAPTER"
run_eval configs/experiments/rag.yaml "$PREFIX/rag-test"
run_eval configs/experiments/sft_rag.yaml "$PREFIX/sft-rag-test" --adapter-path "$ADAPTER"

# Near-train and general-retention arms share seeds and generation settings.
run_eval configs/experiments/base.yaml "$PREFIX/base-near" \
  --dataset data/processed/near_train.jsonl --name qwen25-05b-base-near
run_eval configs/experiments/sft.yaml "$PREFIX/sft-near" \
  --dataset data/processed/near_train.jsonl --name qwen25-05b-sft-near \
  --adapter-path "$ADAPTER"
run_eval configs/experiments/base.yaml "$PREFIX/base-general" \
  --dataset evals/general.jsonl --name qwen25-05b-base-general
run_eval configs/experiments/sft.yaml "$PREFIX/sft-general" \
  --dataset evals/general.jsonl --name qwen25-05b-sft-general \
  --adapter-path "$ADAPTER"

"$PYTHON_BIN" -m domainposttrain compare \
  --runs "$PREFIX/base-test" "$PREFIX/sft-test" "$PREFIX/rag-test" "$PREFIX/sft-rag-test" \
  --baseline base-test --output "$PREFIX/comparison-test"
"$PYTHON_BIN" -m domainposttrain compare \
  --runs "$PREFIX/base-near" "$PREFIX/sft-near" \
  --baseline base-near --output "$PREFIX/comparison-near"
"$PYTHON_BIN" -m domainposttrain compare \
  --runs "$PREFIX/base-general" "$PREFIX/sft-general" \
  --baseline base-general --output "$PREFIX/comparison-general"

printf '\nReports written below %s\n' "$PREFIX"
