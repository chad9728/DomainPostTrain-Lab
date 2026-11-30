from pathlib import Path

import pytest

from domainposttrain.backends import ExtractiveBackend
from domainposttrain.config import ExperimentConfig, ModelConfig
from domainposttrain.prompts import GenerationRequest, render_plain_prompt

ROOT = Path(__file__).resolve().parents[1]


def test_offline_config_resolves_paths_and_rag_flags() -> None:
    config = ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_rag.yaml")
    assert config.uses_rag
    assert not config.uses_sft
    assert Path(config.dataset).is_absolute()
    assert config.retrieval.top_k == 3


def test_offline_backend_cannot_fake_sft() -> None:
    with pytest.raises(ValueError, match="cannot simulate SFT"):
        ExperimentConfig(name="invalid", dataset="test.jsonl", system="sft")


def test_hf_sft_requires_adapter() -> None:
    with pytest.raises(ValueError, match="adapter_path"):
        ExperimentConfig(
            name="invalid",
            dataset="test.jsonl",
            system="sft",
            model=ModelConfig(backend="hf", model_name="base"),
        )


def test_base_and_rag_reject_adapter_contamination() -> None:
    for system in ("base", "rag"):
        with pytest.raises(ValueError, match="must not load"):
            ExperimentConfig(
                name="invalid",
                dataset="test.jsonl",
                corpus="docs.jsonl" if system == "rag" else None,
                system=system,
                model=ModelConfig(backend="hf", model_name="base", adapter_path="adapter"),
            )


def test_prompt_rendering_keeps_system_context_and_question() -> None:
    request = GenerationRequest(question="问题", context="[doc] 证据")
    messages = request.messages()
    assert messages[0]["role"] == "system"
    assert "[doc] 证据" in messages[1]["content"]
    rendered = render_plain_prompt(request)
    assert "System:" in rendered
    assert "Reference documents:\n[doc] 证据" in rendered
    assert rendered.endswith("Assistant:\n")


def test_extractive_backend_refuses_without_context_and_extracts_field() -> None:
    backend = ExtractiveBackend()
    request = GenerationRequest(question="防护等级是多少？")
    refusal = backend.generate(request, max_new_tokens=10, temperature=0, seed=42)
    assert "无法确定" in refusal.text
    request = GenerationRequest(
        question="AQ300 的防护等级是多少？",
        context="[aq300] AQ300 规格\n防护等级：IP67。\n整机重量：680 g。",
    )
    answer = backend.generate(request, max_new_tokens=10, temperature=0, seed=42)
    assert answer.text == "IP67"
    assert not backend.describe()["research_valid"]
