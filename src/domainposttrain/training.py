"""LoRA/QLoRA supervised fine-tuning with answer-only loss and provenance."""

from __future__ import annotations

import inspect
import json
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .config import _known_fields, _relative_path
from .io import read_jsonl, read_yaml, sha256_file, write_json
from .prompts import PROMPT_VERSION, GenerationRequest, render_plain_prompt
from .schemas import QAExample
from .text import normalize_answer


@dataclass
class TrainingConfig:
    name: str
    output_dir: str
    data_path: str
    model_name: str
    revision: str | None = None
    eval_data_path: str | None = None
    tokenizer_name: str | None = None
    seed: int = 42
    max_length: int = 512
    epochs: float = 2.0
    learning_rate: float = 0.0002
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 1
    save_steps: int = 50
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] | None = None
    use_4bit: bool = False
    gradient_checkpointing: bool = True
    bf16: bool = False
    fp16: bool = False
    optim: str = "adamw_torch"
    resume_from_checkpoint: str | None = None

    def __post_init__(self) -> None:
        if self.max_length < 16 or self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("Invalid max_length or batch configuration")
        if self.epochs <= 0 or self.learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        if self.lora_r <= 0 or self.lora_alpha <= 0 or not 0 <= self.lora_dropout < 1:
            raise ValueError("Invalid LoRA configuration")
        if self.bf16 and self.fp16:
            raise ValueError("bf16 and fp16 are mutually exclusive")
        if self.use_4bit and self.optim == "adamw_torch":
            self.optim = "paged_adamw_8bit"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        source = Path(path).resolve()
        raw = _known_fields(cls, read_yaml(source), "training")
        values = dict(raw)
        values["output_dir"] = _relative_path(values["output_dir"], source.parent)
        values["data_path"] = _relative_path(values["data_path"], source.parent)
        values["eval_data_path"] = _relative_path(values.get("eval_data_path"), source.parent)
        values["resume_from_checkpoint"] = _relative_path(
            values.get("resume_from_checkpoint"), source.parent
        )
        return cls(**values)


def load_training_examples(
    path: str | Path, *, require_train_purpose: bool = True
) -> list[QAExample]:
    examples = [QAExample.from_dict(row) for row in read_jsonl(path)]
    if not examples:
        raise ValueError("Training dataset is empty")
    for example in examples:
        if require_train_purpose and (example.purpose != "train" or example.split != "train"):
            raise ValueError(f"{example.id}: only purpose=train and split=train are allowed")
        if not example.answerable or not example.answer.strip():
            raise ValueError(f"{example.id}: SFT requires a non-empty answer")
        if not example.question.strip():
            raise ValueError(f"{example.id}: SFT requires a non-empty question")
    return examples


def assert_train_eval_isolated(
    train_examples: list[QAExample], eval_examples: list[QAExample]
) -> None:
    """Defense-in-depth for custom JSONL files that bypass the dataset builder."""
    train_documents = {example.doc_id for example in train_examples if example.doc_id}
    train_questions = {normalize_answer(example.question) for example in train_examples}
    for example in eval_examples:
        if normalize_answer(example.question) in train_questions:
            raise ValueError(f"{example.id}: exact question overlaps SFT training data")
        if example.purpose != "near_train" and example.doc_id and example.doc_id in train_documents:
            raise ValueError(f"{example.id}: evaluation document overlaps SFT training data")


def format_sft_prompt(tokenizer: Any, example: QAExample) -> str:
    """Render training text exactly as the inference backend renders a no-RAG request."""
    request = GenerationRequest(question=example.question)
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            request.messages(), tokenize=False, add_generation_prompt=True
        )
    return render_plain_prompt(request)


def tokenize_sft_example(
    tokenizer: Any, example: QAExample, max_length: int
) -> dict[str, list[int]]:
    """Create causal-LM features with loss restricted to answer and EOS tokens."""
    prompt_ids = tokenizer(format_sft_prompt(tokenizer, example), add_special_tokens=False)[
        "input_ids"
    ]
    answer_ids = tokenizer(example.answer.strip() + tokenizer.eos_token, add_special_tokens=False)[
        "input_ids"
    ]
    if not answer_ids:
        raise ValueError(f"{example.id}: answer produced no tokens")
    sequence_length = len(prompt_ids) + len(answer_ids)
    if sequence_length > max_length:
        raise ValueError(
            f"{example.id}: sequence has {sequence_length} tokens; "
            f"increase max_length={max_length}. Refusing to truncate the answer."
        )
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
        "attention_mask": [1] * sequence_length,
    }


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def train(config_path: str | Path) -> dict[str, Any]:
    config = TrainingConfig.from_yaml(config_path)
    try:
        import torch
        import transformers
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("Training requires: pip install -e '.[train]'") from exc
    import peft

    output_dir = Path(config.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not config.resume_from_checkpoint:
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats()

    train_examples = load_training_examples(config.data_path)
    eval_examples = (
        load_training_examples(config.eval_data_path, require_train_purpose=False)
        if config.eval_data_path
        else None
    )
    if eval_examples:
        assert_train_eval_isolated(train_examples, eval_examples)
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_name or config.model_name,
        revision=config.revision,
        trust_remote_code=False,
    )
    if tokenizer.eos_token is None:
        raise ValueError("The SFT tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_features = [
        tokenize_sft_example(tokenizer, example, config.max_length) for example in train_examples
    ]
    eval_features = [
        tokenize_sft_example(tokenizer, example, config.max_length)
        for example in eval_examples or []
    ]

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        maximum = max(len(feature["input_ids"]) for feature in features)
        input_ids, labels, attention_mask = [], [], []
        left_pad = tokenizer.padding_side == "left"
        for feature in features:
            padding = maximum - len(feature["input_ids"])
            pad_ids = [tokenizer.pad_token_id] * padding
            pad_labels = [-100] * padding
            pad_attention = [0] * padding
            if left_pad:
                input_ids.append(pad_ids + feature["input_ids"])
                labels.append(pad_labels + feature["labels"])
                attention_mask.append(pad_attention + feature["attention_mask"])
            else:
                input_ids.append(feature["input_ids"] + pad_ids)
                labels.append(feature["labels"] + pad_labels)
                attention_mask.append(feature["attention_mask"] + pad_attention)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    dtype = torch.bfloat16 if config.bf16 else torch.float16 if config.fp16 else None
    model_kwargs: dict[str, Any] = {
        "revision": config.revision,
        "trust_remote_code": False,
    }
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    if config.use_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA requires a CUDA device")
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype or torch.bfloat16,
        )
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)
    resolved_base_revision = getattr(model.config, "_commit_hash", None) or config.revision
    if config.use_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.gradient_checkpointing
        )
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=config.target_modules
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False

    arguments: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": config.epochs,
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "logging_steps": config.logging_steps,
        "save_steps": config.save_steps,
        "save_strategy": "steps" if config.save_steps > 0 else "no",
        "save_total_limit": 2,
        "bf16": config.bf16,
        "fp16": config.fp16,
        "optim": config.optim,
        "seed": config.seed,
        "data_seed": config.seed,
        "report_to": [],
        "remove_unused_columns": False,
        "gradient_checkpointing": config.gradient_checkpointing,
        "eval_steps": config.logging_steps,
    }
    strategy_name = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )
    arguments[strategy_name] = "steps" if eval_features else "no"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**arguments),
        train_dataset=train_features,
        eval_dataset=eval_features or None,
        data_collator=collate,
    )
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    training_seconds = time.perf_counter() - started
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {key: float(value) for key, value in result.metrics.items()}
    trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    summary = {
        "name": config.name,
        "dptl_version": __version__,
        "prompt_version": PROMPT_VERSION,
        "git_commit": _git_commit(),
        "config": asdict(config),
        "data_sha256": sha256_file(config.data_path),
        "eval_data_sha256": sha256_file(config.eval_data_path) if config.eval_data_path else None,
        "train_examples": len(train_examples),
        "eval_examples": len(eval_features),
        "train_tokens": sum(len(item["input_ids"]) for item in train_features),
        "resolved_base_revision": resolved_base_revision,
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_fraction": trainable_parameters / total_parameters,
        "metrics": metrics,
        "cost": {
            "training_wall_seconds": training_seconds,
            "peak_cuda_memory_mb": (
                torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else None
            ),
            "hardware": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else platform.processor(),
            "monetary_cost": None,
            "cost_note": "Add provider and hourly price externally; no monetary cost is guessed.",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "platform": platform.platform(),
        },
    }
    write_json(output_dir / "training_summary.json", summary)
    write_json(output_dir / "training_log.json", trainer.state.log_history)
    model_card = f"""---
base_model: {config.model_name}
library_name: peft
pipeline_tag: text-generation
tags: [lora, domainposttrain-lab]
---

# {config.name}

LoRA/QLoRA adapter trained with DomainPostTrain-Lab {__version__}.

- Training examples: {len(train_examples)}
- Training data SHA256: `{summary["data_sha256"]}`
- Prompt version: `{PROMPT_VERSION}`
- Seed: {config.seed}
- Training wall time (seconds): {training_seconds:.3f}

This adapter is intended for controlled domain-QA experiments, not safety-critical deployment.
Check the base model license before redistribution. No benchmark improvement is claimed here;
use the sibling `runs/` evaluation artifacts and document their sample sizes.
"""
    (output_dir / "README.md").write_text(model_card, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
