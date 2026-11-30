"""Small, dependency-free schemas used at dataset and evaluation boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    topic: str
    split: str
    source: str = "original-synthetic"
    license: str = "CC0-1.0"
    url: str | None = None
    VALID_SPLITS: ClassVar[set[str]] = {"train", "validation", "test"}

    def __post_init__(self) -> None:
        for name in ("doc_id", "title", "text", "topic"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"Document.{name} must be a non-empty string")
        if self.split not in self.VALID_SPLITS:
            raise ValueError(f"Unsupported document split: {self.split}")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Document:
        allowed = {item.name for item in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown Document fields: {sorted(unknown)}")
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QAExample:
    id: str
    question: str
    doc_id: str
    split: str
    answer: str = ""
    acceptable_answers: list[str] = field(default_factory=list)
    topic: str = "general"
    answerable: bool = True
    difficulty: str = "medium"
    purpose: str = "evaluation"
    evaluation_scope: str = "held_out"
    task: str = "domain"
    source: str = "original-synthetic"
    license: str = "CC0-1.0"
    VALID_SPLITS: ClassVar[set[str]] = {"train", "validation", "test", "general"}
    VALID_PURPOSES: ClassVar[set[str]] = {"train", "near_train", "evaluation"}

    def __post_init__(self) -> None:
        if not self.id.strip() or not isinstance(self.question, str):
            raise ValueError("QAExample.id must be non-empty and question must be a string")
        if self.split not in self.VALID_SPLITS:
            raise ValueError(f"Unsupported QA split: {self.split}")
        if self.purpose not in self.VALID_PURPOSES:
            raise ValueError(f"Unsupported QA purpose: {self.purpose}")
        if not isinstance(self.answerable, bool):
            raise ValueError("QAExample.answerable must be a boolean")
        if self.task not in {"domain", "general"}:
            raise ValueError(f"Unsupported task: {self.task}")

    @property
    def references(self) -> list[str]:
        candidates = [self.answer, *self.acceptable_answers]
        return list(dict.fromkeys(item for item in candidates if item))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> QAExample:
        allowed = {item.name for item in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown QAExample fields: {sorted(unknown)}")
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
