from pathlib import Path

import pytest

from domainposttrain.io import write_jsonl
from domainposttrain.schemas import QAExample
from domainposttrain.training import (
    TrainingConfig,
    assert_train_eval_isolated,
    format_sft_prompt,
    load_training_examples,
    tokenize_sft_example,
)

ROOT = Path(__file__).resolve().parents[1]


def test_training_configs_resolve_and_preserve_hyperparameters() -> None:
    config = TrainingConfig.from_yaml(ROOT / "configs/training/lora_r16_clean.yaml")
    assert config.lora_r == 16
    assert config.lora_alpha == 32
    assert Path(config.data_path).is_absolute()
    assert config.eval_data_path


def test_qlora_defaults_to_paged_optimizer() -> None:
    config = TrainingConfig(
        name="q", output_dir="out", data_path="train.jsonl", model_name="base", use_4bit=True
    )
    assert config.optim == "paged_adamw_8bit"


def test_training_loader_rejects_near_train_and_empty_answers(tmp_path: Path) -> None:
    near = QAExample(
        id="near", question="问题", doc_id="doc", split="train", answer="答案", purpose="near_train"
    )
    write_jsonl(tmp_path / "near.jsonl", [near])
    with pytest.raises(ValueError, match="purpose=train"):
        load_training_examples(tmp_path / "near.jsonl")
    empty = QAExample(
        id="empty", question="问题", doc_id="doc", split="train", answer="", purpose="train"
    )
    write_jsonl(tmp_path / "empty.jsonl", [empty])
    with pytest.raises(ValueError, match="non-empty answer"):
        load_training_examples(tmp_path / "empty.jsonl")


def test_real_clean_training_file_is_accepted() -> None:
    examples = load_training_examples(ROOT / "data/processed/train.jsonl")
    assert len(examples) == 15


class FakeTokenizer:
    chat_template = None
    eos_token = "<eos>"

    def __call__(self, text: str, add_special_tokens: bool = False):
        assert not add_special_tokens
        return {"input_ids": [ord(char) % 251 for char in text]}


def test_sft_tokenization_masks_prompt_and_preserves_answer_eos() -> None:
    tokenizer = FakeTokenizer()
    example = QAExample(
        id="train",
        question="防护等级？",
        doc_id="doc",
        split="train",
        answer="IP67",
        purpose="train",
    )
    features = tokenize_sft_example(tokenizer, example, max_length=10_000)
    prompt_ids = tokenizer(format_sft_prompt(tokenizer, example))["input_ids"]
    answer_ids = tokenizer("IP67<eos>")["input_ids"]
    assert features["input_ids"] == prompt_ids + answer_ids
    assert features["labels"] == [-100] * len(prompt_ids) + answer_ids
    assert features["attention_mask"] == [1] * len(features["input_ids"])
    with pytest.raises(ValueError, match="Refusing to truncate"):
        tokenize_sft_example(tokenizer, example, max_length=10)


def test_custom_train_eval_files_require_document_and_question_isolation() -> None:
    train = QAExample(
        id="train",
        question="训练问题",
        doc_id="doc-a",
        split="train",
        answer="答案",
        purpose="train",
    )
    same_document = QAExample(
        id="eval", question="不同问题", doc_id="doc-a", split="test", answer="答案"
    )
    with pytest.raises(ValueError, match="document overlaps"):
        assert_train_eval_isolated([train], [same_document])
    same_question = QAExample(
        id="eval", question="训练问题。", doc_id="doc-b", split="test", answer="答案"
    )
    with pytest.raises(ValueError, match="question overlaps"):
        assert_train_eval_isolated([train], [same_question])
    near = QAExample(
        id="near",
        question="新的问题",
        doc_id="doc-a",
        split="train",
        answer="答案",
        purpose="near_train",
    )
    assert_train_eval_isolated([train], [near])


def test_training_config_rejects_invalid_precision_and_optimizer_settings() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        TrainingConfig(
            name="bad", output_dir="out", data_path="data", model_name="base", bf16=True, fp16=True
        )
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(
            name="bad", output_dir="out", data_path="data", model_name="base", learning_rate=0
        )
