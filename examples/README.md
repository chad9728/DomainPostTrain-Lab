# Examples

All scripts run from the repository root, including when invoked from another directory.

## Offline smoke test

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
bash examples/run_offline.sh
```

This exercises data cleaning, leakage checks, BM25, generation, metrics, and paired reports without model downloads. The extractive backend is deliberately marked `research_valid=false`; its scores are not evidence about LLMs.

## Train and evaluate a real adapter

Install a PyTorch build appropriate for your CUDA/CPU environment first, then:

```bash
pip install -e '.[train]'
bash examples/train_adapter.sh configs/training/lora_r8_clean.yaml
bash examples/run_matrix.sh
```

`run_matrix.sh` requires `artifacts/lora-r8-clean/adapter_config.json`. Set `ADAPTER`, `RUN_PREFIX`, or `PYTHON` to override defaults. It evaluates the four main arms plus near-train and general-retention comparisons. It does not train a model implicitly.

## Single question

```bash
dptl ask \
  --config configs/experiments/rag.yaml \
  --question 'AQ300 的防护等级是多少？' \
  --show-context
```

Use `offline_rag.yaml` instead for a no-download demonstration.
