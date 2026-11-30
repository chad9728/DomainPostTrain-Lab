"""Validated YAML configuration for reproducible evaluation runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .io import read_yaml


def _known_fields(cls: type, values: dict[str, Any], label: str) -> dict[str, Any]:
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")
    return values


def _relative_path(value: str | None, base: Path) -> str | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


@dataclass
class ModelConfig:
    backend: str = "extractive"
    model_name: str = "offline-extractive-v1"
    revision: str | None = None
    tokenizer_name: str | None = None
    adapter_path: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    trust_remote_code: bool = False
    load_in_4bit: bool = False


@dataclass
class RetrievalConfig:
    top_k: int = 3
    k1: float = 1.5
    b: float = 0.75


@dataclass
class GenerationConfig:
    max_new_tokens: int = 96
    temperature: float = 0.0


@dataclass
class ExperimentConfig:
    name: str
    dataset: str
    system: str
    corpus: str | None = None
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    SYSTEMS = {"base", "sft", "rag", "sft_rag"}

    def __post_init__(self) -> None:
        if self.system not in self.SYSTEMS:
            raise ValueError(f"system must be one of {sorted(self.SYSTEMS)}")
        if not self.name.strip() or not self.dataset:
            raise ValueError("Experiment name and dataset are required")
        if self.retrieval.top_k <= 0:
            raise ValueError("retrieval.top_k must be positive")
        if self.generation.max_new_tokens <= 0:
            raise ValueError("generation.max_new_tokens must be positive")
        if self.generation.temperature < 0:
            raise ValueError("generation.temperature cannot be negative")
        if self.model.backend not in {"extractive", "hf"}:
            raise ValueError("model.backend must be 'extractive' or 'hf'")
        if self.uses_rag and not self.corpus:
            raise ValueError("RAG systems require a corpus")
        if self.model.backend == "hf" and not self.model.model_name:
            raise ValueError("Hugging Face systems require model.model_name")
        if self.uses_sft and self.model.backend == "hf" and not self.model.adapter_path:
            raise ValueError("SFT systems require model.adapter_path")
        if not self.uses_sft and self.model.adapter_path:
            raise ValueError("Base and RAG systems must not load an SFT adapter")
        if self.uses_sft and self.model.backend == "extractive":
            raise ValueError("The offline backend cannot simulate SFT; use backend: hf")

    @property
    def uses_rag(self) -> bool:
        return self.system in {"rag", "sft_rag"}

    @property
    def uses_sft(self) -> bool:
        return self.system in {"sft", "sft_rag"}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        source = Path(path).resolve()
        raw = _known_fields(cls, read_yaml(source), "experiment")
        model_values = dict(raw.get("model", {}))
        retrieval_values = dict(raw.get("retrieval", {}))
        generation_values = dict(raw.get("generation", {}))
        model = ModelConfig(**_known_fields(ModelConfig, model_values, "model"))
        retrieval = RetrievalConfig(**_known_fields(RetrievalConfig, retrieval_values, "retrieval"))
        generation = GenerationConfig(
            **_known_fields(GenerationConfig, generation_values, "generation")
        )
        model.adapter_path = _relative_path(model.adapter_path, source.parent)
        return cls(
            name=raw["name"],
            dataset=_relative_path(raw["dataset"], source.parent) or "",
            corpus=_relative_path(raw.get("corpus"), source.parent),
            system=raw["system"],
            seed=raw.get("seed", 42),
            model=model,
            retrieval=retrieval,
            generation=generation,
        )
