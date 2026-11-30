<div align="center">
  <img src="docs/assets/dptl-banner.png" alt="DomainPostTrain-Lab：Base、SFT、RAG 与 SFT+RAG 受控实验" width="100%">

  <p>
    <a href="https://github.com/chad9728/DomainPostTrain-Lab/actions/workflows/ci.yml"><img src="https://github.com/chad9728/DomainPostTrain-Lab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
    <a href="LICENSE"><img src="https://img.shields.io/badge/代码-Apache--2.0-22C55E?style=flat-square" alt="Apache 2.0"></a>
    <img src="https://img.shields.io/badge/离线演示-无需_GPU-0EA5E9?style=flat-square" alt="离线演示，无需 GPU">
  </p>

  <p>
    <a href="#快速开始">快速开始</a> ·
    <a href="#四组受控系统">四组系统</a> ·
    <a href="#必做实验矩阵">实验矩阵</a> ·
    <a href="docs/architecture.md">架构</a> ·
    <a href="docs/results.md">结果</a> ·
    <a href="README.md"><strong>English</strong></a>
  </p>
</div>

## 应该微调、检索，还是两者结合？

**DomainPostTrain-Lab 是一套可复现的领域问答实验工具：用同一套数据边界、生成设置和评测协议比较 Base、SFT、RAG 与 SFT＋RAG，并记录成本与逐样本失败。**

它不只是一个 LoRA Notebook。项目把模糊的“要不要微调”转化为明确的实验约束：文档隔离、受控实验臂、固定评测集、可审计产物，以及不预填成绩的结果台账。

> [!IMPORTANT]
> **当前为 v0.1 研究代码：**离线软件闭环和远程 CI 已通过，真实模型成绩仍待运行。附带的 12 篇虚构手册用于验证流程，不是广泛领域 benchmark。

## 为可信对照而设计

| 干净的数据边界 | 受控的模型实验 | 超越平均分的证据 |
|---|---|---|
| 按文档组切分<br>完全与近似重复检查<br>答案溯源与内容泄漏审计 | PEFT LoRA／QLoRA<br>共享提示词与生成设置<br>近似训练、held-out、通用能力集 | 原始预测与失败案例<br>配对 bootstrap 区间<br>延迟、token、训练时间与显存 |

**目标不是让某一种方法“必胜”，而是让比较过程可信。**

## 快速开始

**Python 3.10+ · 无需 GPU · 无需下载模型**

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows：.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
bash examples/run_offline.sh          # Windows：见 examples/README.md
```

脚本会构建数据集、过滤 4 条故意构造的异常标注、执行泄漏审计、运行离线 Base 与 RAG，并在 `runs/offline-comparison/comparison.md` 生成配对报告。

| 确定性样例数据 | 清洗后样本 | 故意异常样本 | Held-out 测试 |
|---:|---:|---:|---:|
| 49 条原始标注 | 45 | 4 | 18 |

体验一条带来源的检索回答：

```bash
dptl ask \
  --config configs/experiments/offline_rag.yaml \
  --question 'AQ300 的防护等级是多少？' \
  --show-context
```

> [!NOTE]
> `extractive` 是透明的软件测试替身，不是语言模型。其报告固定包含 `research_valid=false`，不能用于证明模型质量或训练提升。

## 四组受控系统

| 系统 | 领域知识来源 | 训练成本 | 核心问题 |
|---|---|---|---|
| **Base** | 仅基础模型预训练权重 | 无 | 原始模型已经知道什么？ |
| **SFT** | 使用清洗样本训练的 LoRA 适配器 | 需要训练 | 领域监督能否泛化？ |
| **RAG** | 从文档语料检索 BM25 上下文 | 无需训练适配器 | 外部证据能否补足知识缺口？ |
| **SFT＋RAG** | 适配器与检索上下文 | 训练＋检索 | 两种方法在当前设置下是否互补？ |

```mermaid
flowchart LR
    A[文档与标注] --> B[清洗 · 切分 · 审计]
    M[基础 HF 模型] --> C{受控实验臂}
    B --> C
    B --> S[LoRA / QLoRA 适配器]
    B --> R[BM25 检索语料]
    S --> C
    R --> C
    C --> D[Base / SFT / RAG / SFT＋RAG]
    D --> E[预测与失败案例]
    E --> F[指标 · 成本 · 配对比较]
```

实现边界和产物格式见[架构文档](docs/architecture.md)。

## 必做实验矩阵

| 研究问题 | 受控对照 | 选参与评测规则 |
|---|---|---|
| 数据清洗是否有效？ | `lora_r8_raw` vs `lora_r8_clean` | 验证集选参，随后冻结测试 |
| LoRA 容量如何选？ | rank/alpha 8/16 vs 16/32 | 仅使用验证集 |
| 选 SFT、RAG 还是二者结合？ | Base / SFT / RAG / SFT＋RAG | 同一 held-out 测试与生成设置 |
| 记忆还是泛化？ | 近似训练 vs held-out 问题 | 分别生成配对报告 |
| 通用能力是否退化？ | Base vs SFT，关闭检索 | `evals/general.jsonl` |
| 拒答与幻觉代理？ | 所有领域实验臂 | 3 条不可回答测试 |
| 提升需要多少成本？ | 训练摘要＋运行实测 | 只记录实际测量值 |

完整协议见[评测文档](docs/evaluation.md)。[结果台账](docs/results.md) 用于登记真实产物，不是在训练前填好的宣传表。

## 真实 LoRA／QLoRA 训练

```bash
pip install -e '.[train]'

# 只用验证集选择配置，不在测试集上选参。
dptl train --config configs/training/lora_r8_clean.yaml
dptl train --config configs/training/lora_r16_clean.yaml

# 选定后运行冻结的完整矩阵。
ADAPTER="$PWD/artifacts/lora-r8-clean" bash examples/run_matrix.sh
```

补充消融：

```bash
dptl train --config configs/training/lora_r8_raw.yaml
dptl train --config configs/training/lora_r8_qlora.yaml
```

默认示例将 `Qwen/Qwen2.5-0.5B-Instruct` 作为可替换基础模型，不附带第三方权重。正式研究发布前请检查模型许可证，并把 `revision` 固定为不可变 commit。

训练使用 `-100` 遮罩提示词、保留 answer＋EOS loss、拒绝截断答案、检查自定义训练/验证文件隔离，并保存 tokenizer、日志、来源信息和自动生成的模型卡。

<details>
<summary><strong>硬件与精度说明</strong></summary>

- QLoRA 需要 Linux、CUDA 和可用的 bitsandbytes。
- 随附训练 YAML 为 CUDA 设置了 `fp16: true`。CPU 或 Apple Silicon/MPS 实验应使用普通 LoRA，并在确认模型/PyTorch 支持后改为 `fp16: false`。
- 推理 `device: auto` 优先 CUDA，否则使用 CPU；不会自动选择 MPS，也不宣称 MPS 已验证。
- PR CI 有意不下载大模型、不执行 GPU 训练。

</details>

## 每次运行保留什么？

```text
predictions.jsonl       原始回答、检索来源、逐样本状态
failures.jsonl          错误回答、检索缺失、拒答失败
metadata.json           模型版本、提示词、种子、数据哈希、环境
summary.json            确定性指标、延迟与 token 统计
report.md               可阅读的单实验报告
```

配对比较还会检查受控元数据，输出 `comparison.md`、bootstrap 区间、新增/修复/持续失败，以及来源差异警告。

<details>
<summary><strong>CLI 命令</strong></summary>

```bash
dptl build-data
dptl audit-data --fail-on-near

dptl evaluate --config configs/experiments/base.yaml --output runs/base
dptl evaluate --config configs/experiments/sft.yaml --output runs/sft
dptl evaluate --config configs/experiments/rag.yaml --output runs/rag
dptl evaluate --config configs/experiments/sft_rag.yaml --output runs/sft-rag

dptl compare \
  --runs runs/base runs/sft runs/rag runs/sft-rag \
  --baseline base --output runs/comparison
```

Base／RAG 携带适配器会直接报错，避免对照组被意外污染。

</details>

<details>
<summary><strong>仓库目录</strong></summary>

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

</details>

## 文档导航

| 文档 | 内容 |
|---|---|
| [架构](docs/architecture.md) | 模块边界、数据流与产物 |
| [评测协议](docs/evaluation.md) | 指标、配对比较与选参规则 |
| [数据卡](docs/data_card.md) | 数据构建、质量与许可证 |
| [模型卡](docs/model_card.md) | 适用范围、来源与发布清单 |
| [技术决策框架](docs/technical_report.md) | 如何分析 SFT 与 RAG 的权衡 |
| [已知限制](docs/limitations.md) | 指标、数据、硬件和解释边界 |
| [路线图](docs/roadmap.md) | v0.1 之后的范围 |

## 开发与贡献

```bash
pip install -e '.[dev]'
ruff check .
pytest -q
pytest --cov=domainposttrain --cov-report=term-missing
python -m build
```

GitHub Actions 自动检查 lint、测试、数据确定性重建、离线集成闭环和包构建。欢迎贡献代码或复现报告，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 限制与许可证

随附语料是微型虚构手册；BM25 是受控稀疏基线；词面 groundedness 和拒答检测都是代理指标；8 条通用题不能代表完整能力。DPO、分布式训练和生产部署不属于 v0.1。解释结果前请阅读[完整限制](docs/limitations.md)。

- **代码**：[Apache License 2.0](LICENSE)
- **原创文档与标注**：[CC0 1.0](data/LICENSE.md) · [来源说明](data/SOURCES.md)
- **项目文档**：[CC BY 4.0](docs/LICENSE.md)
- **模型与适配器**：不包含第三方权重，仍须遵守基础模型条款

不得提交单位私有数据、密钥、私有模型输出或未经授权的抓取文档。详见 [SECURITY.md](SECURITY.md)。
