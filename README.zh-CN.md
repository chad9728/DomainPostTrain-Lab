# DomainPostTrain-Lab

简体中文 · [English](README.md)

**用一套公开、可复现的实验回答一个具体问题：对于领域小模型问答，SFT、RAG 与 SFT＋RAG 分别在什么条件下有帮助，代价是什么？**

这不是另一个 LoRA 教程。仓库包含按文档隔离的数据、泄漏审计、真实 PEFT 训练、确定性检索与指标、四组严格对照、通用能力保留测试、成本记录，以及逐样本失败分析。

> **当前状态：v0.1 研究代码。** 离线闭环已测试；真实模型结果未运行前，不在 README 预填分数或提升幅度。附带的 12 篇原创虚构手册用于验证流程，规模不足以支持广泛研究结论。

## 项目解决什么问题

常见领域 QA 实验容易出现训练/测试文档重叠、用测试集选参、只报一个平均分等问题。本项目把实验约束写进代码：

- **文档级隔离**：验证、测试文档与 SFT 训练文档不重叠；
- **四组对照**：Base、SFT、RAG、SFT＋RAG 共用生成与评测设置；
- **必做消融**：原始/清洗数据、两组 LoRA 参数、近似训练/真正 held-out、通用能力保留；
- **失败分层**：区分错误回答、检索缺失、过度拒答、无依据回答与通用能力错误；
- **可审计**：记录提示词版本、模型和适配器路径、数据哈希、种子、依赖版本、延迟、token、训练耗时和峰值显存；
- **不过度结论化**：优先确定性检查，词面 groundedness 明确标为代理指标，bootstrap 区间不等于因果证明。

## 架构

```mermaid
flowchart LR
    A[原创 JSONL 文档与标注] --> B[溯源校验、清洗、去重]
    B --> C[按文档组划分训练/验证/测试]
    C --> D[泄漏审计]
    C --> E[LoRA / QLoRA SFT]
    C --> F[BM25 检索语料]
    G[基础 HF 模型] --> H{实验臂}
    E --> H
    F --> H
    H --> I[Base / SFT / RAG / SFT+RAG 预测]
    I --> J[确定性指标、延迟、token]
    J --> K[配对比较与失败案例]
```

组件边界和产物格式见 [docs/architecture.md](docs/architecture.md)。

## 10 分钟离线快速开始

需要 Python 3.10+ 和 pip，不需要 GPU，也不下载模型。

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows：.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
bash examples/run_offline.sh          # Windows 可按 examples/README.md 逐条运行
```

脚本会：

1. 从 49 条原始标注生成 15 条训练、6 条近似训练、6 条验证和 18 条 held-out 测试样本；
2. 过滤 4 条故意构造的异常标注，执行泄漏审计；
3. 运行离线 Base 和 RAG 两臂；
4. 生成 `runs/offline-comparison/comparison.md`、单实验报告、预测和失败案例。

`extractive` 只是透明的软件测试替身，不是语言模型。其报告固定标记 `research_valid=false`，**不能用于证明 SFT 或大模型效果**。

单条 RAG 演示：

```bash
dptl ask \
  --config configs/experiments/offline_rag.yaml \
  --question 'AQ300 的防护等级是多少？' \
  --show-context
```

## 真实 LoRA／QLoRA 训练

先安装适合本机的 PyTorch，再安装训练依赖。QLoRA 路径目前要求 Linux、CUDA 与 bitsandbytes；普通 LoRA 能否使用 CPU/其他后端取决于所选模型和 PyTorch 支持。

**硬件注意：**随附训练 YAML 为 CUDA 设置了 `fp16: true`。在 CPU 或 Apple Silicon/MPS 上实验时，应使用普通 LoRA，并在确认 PyTorch/模型支持后改为 `fp16: false`；QLoRA 仍只支持 CUDA。推理 `device: auto` 目前优先 CUDA，否则使用 CPU，不会自动选择 MPS，也不宣称 MPS 已验证。正式研究发布前请把 `revision` 固定为基础模型的不可变 commit。

```bash
pip install -e '.[train]'

# 只用验证集选择配置，不在测试集上选参。
dptl train --config configs/training/lora_r8_clean.yaml
dptl train --config configs/training/lora_r16_clean.yaml

# 验证集选定适配器后，运行冻结的测试矩阵。
ADAPTER="$PWD/artifacts/lora-r8-clean" bash examples/run_matrix.sh
```

默认示例将 `Qwen/Qwen2.5-0.5B-Instruct` 作为可替换基础模型。仓库不附带模型权重或运行硬件；下载和再分发前必须检查该模型最新许可证与使用条款。

数据过滤消融和 QLoRA：

```bash
dptl train --config configs/training/lora_r8_raw.yaml
dptl train --config configs/training/lora_r8_qlora.yaml
```

训练入口会拒绝覆盖非空目录（显式恢复训练除外）、拒绝混入测试或近似训练记录、用 `-100` 遮罩提示词 loss，并禁止截断答案。产物目录包含 `training_summary.json`、`training_log.json`、tokenizer 文件和生成的模型卡。

## 必做实验矩阵

| 研究问题 | 对照 | 数据与规则 |
|---|---|---|
| 数据清洗是否有效？ | `lora_r8_raw` vs `lora_r8_clean` | 先验证集，后冻结测试 |
| LoRA 参数影响？ | rank/alpha 8/16 vs 16/32 | 验证集选参 |
| 选 SFT 还是 RAG？ | Base / SFT / RAG / SFT＋RAG | held-out 测试 |
| 记忆还是泛化？ | Base vs SFT，近似训练 vs held-out | 分别配对报告 |
| 通用能力退化？ | Base vs SFT，关闭检索 | `evals/general.jsonl` |
| 拒答与幻觉代理？ | 所有领域实验臂 | 3 条不可回答测试 |
| 成本是多少？ | 训练摘要＋推理 token/延迟 | 只记录实测值 |

完整命令和分析规则见 [docs/evaluation.md](docs/evaluation.md)；[docs/results.md](docs/results.md) 是结果台账，不是预先填好的宣传表。

## CLI

```bash
dptl build-data
# 查看 data/processed/quality_report.json 与 leakage_report.json
dptl audit-data --fail-on-near

dptl evaluate --config configs/experiments/base.yaml --output runs/base
dptl evaluate --config configs/experiments/sft.yaml --output runs/sft
dptl evaluate --config configs/experiments/rag.yaml --output runs/rag
dptl evaluate --config configs/experiments/sft_rag.yaml --output runs/sft-rag

dptl compare \
  --runs runs/base runs/sft runs/rag runs/sft-rag \
  --baseline base --output runs/comparison
```

`--dataset`、`--adapter-path` 等覆盖参数会写入运行元数据。Base/RAG 如果携带适配器会直接报错，避免对照组被意外污染。

## 目录

```text
src/domainposttrain/       数据、检索、训练、推理、指标、报告、CLI
configs/training/          清洗/原始数据、LoRA r8/r16、QLoRA 配置
configs/experiments/       离线冒烟与四个真实模型实验臂
data/source/               原创文档与标注（CC0）
data/processed/            确定性清洗结果、manifest 与审计报告
evals/                     通用能力保留集与 schema 指南
examples/                  离线闭环、训练和完整矩阵脚本
tests/                     单元与集成测试
docs/                      架构、评测、数据卡、模型卡、限制
artifacts/                 本地适配器（忽略提交）
runs/                      本地实验产物（忽略提交）
```

## 开发与 CI

```bash
pip install -e '.[dev]'
ruff check .
pytest -q
pytest --cov=domainposttrain --cov-report=term-missing
python -m build
```

GitHub Actions 自动执行 lint、测试、数据确定性重建、离线集成闭环和包构建。PR CI 不下载大模型，也不假装完成 GPU 训练。

## 已知限制

- 数据是为复现流程设计的微型虚构手册，不是广泛领域 benchmark；
- BM25 是受控稀疏基线，不代表稠密或混合检索效果；
- Exact/F1、拒答字符串和词面 groundedness 不能替代人工语义复核；
- 8 条通用题只能暴露具体退化样本，不能代表完整通用能力；
- DPO、偏好优化、分布式训练和生产部署不属于 v0.1。

详细边界见 [docs/limitations.md](docs/limitations.md)，选择微调或 RAG 的分析框架见 [docs/technical_report.md](docs/technical_report.md)。

## 许可证与来源

- **代码**：[Apache License 2.0](LICENSE)；
- **原创文档与标注**：[CC0 1.0](data/LICENSE.md)，来源见 [data/SOURCES.md](data/SOURCES.md)；
- **项目文档**：[CC BY 4.0](docs/LICENSE.md)；
- **模型与适配器**：不包含第三方权重。训练产物记录基础模型，仍须遵守基础模型许可证。

不得提交单位私有数据、密钥、私有模型输出或未经授权的抓取文档。详见 [SECURITY.md](SECURITY.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。
