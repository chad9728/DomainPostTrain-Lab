"""Generation backends with explicit research-validity metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .prompts import GenerationRequest
from .text import tokenize


@dataclass(frozen=True)
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str


class GenerationBackend(Protocol):
    def generate(
        self,
        request: GenerationRequest,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> GenerationResult: ...

    def describe(self) -> dict[str, Any]: ...


class ExtractiveBackend:
    """A transparent offline baseline, not a language model or an SFT substitute."""

    REFUSAL = "根据已提供的信息，无法确定。"

    def generate(
        self,
        request: GenerationRequest,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> GenerationResult:
        del max_new_tokens, temperature, seed
        if not request.context.strip():
            return self._result(request, self.REFUSAL)
        question_terms = set(tokenize(request.question))
        candidates: list[tuple[float, int, str]] = []
        order = 0
        for block in request.context.split("\n\n"):
            lines = block.splitlines()
            for line in lines[1:]:
                line = line.strip()
                if not line:
                    continue
                terms = set(tokenize(line.split("：", 1)[0].split(":", 1)[0]))
                overlap = len(question_terms & terms)
                score = overlap / max(1, len(question_terms | terms))
                candidates.append((score, -order, line))
                order += 1
        if not candidates:
            return self._result(request, self.REFUSAL)
        score, _, best_line = max(candidates)
        if score <= 0:
            return self._result(request, self.REFUSAL)
        parts = re.split(r"[:：]", best_line, maxsplit=1)
        answer = parts[1] if len(parts) == 2 else best_line
        answer = answer.strip().rstrip("。；; ")
        return self._result(request, answer or self.REFUSAL)

    def _result(self, request: GenerationRequest, text: str) -> GenerationResult:
        return GenerationResult(
            text=text,
            input_tokens=len(tokenize(request.question + request.context)),
            output_tokens=len(tokenize(text)),
            model_id="offline-extractive-v1",
        )

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "extractive",
            "model_id": "offline-extractive-v1",
            "research_valid": False,
            "warning": (
                "Offline pipeline check only; not an LLM and not evidence for SFT/RAG claims."
            ),
        }


def create_backend(model_config: Any) -> GenerationBackend:
    if model_config.backend == "extractive":
        return ExtractiveBackend()
    if model_config.backend == "hf":
        from .hf_backend import HuggingFaceBackend

        return HuggingFaceBackend(model_config)
    raise ValueError(f"Unknown model backend: {model_config.backend}")
