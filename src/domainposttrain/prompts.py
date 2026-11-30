"""Versioned prompt construction shared by training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

PROMPT_VERSION = "domain-qa-v1"
DEFAULT_SYSTEM = (
    "You are a precise domain question-answering assistant. "
    "Answer in the language of the question. When reference documents are provided, "
    "use only those documents. If the answer is not supported, say that it cannot be determined. "
    "Do not invent specifications."
)


@dataclass(frozen=True)
class GenerationRequest:
    question: str
    context: str = ""
    system: str = DEFAULT_SYSTEM

    def messages(self) -> list[dict[str, str]]:
        user = self.question.strip()
        if self.context:
            user = f"Reference documents:\n{self.context}\n\nQuestion: {user}"
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user},
        ]


def render_plain_prompt(request: GenerationRequest) -> str:
    sections = [f"System:\n{request.system}"]
    if request.context:
        sections.append(f"Reference documents:\n{request.context}")
    sections.append(f"User:\n{request.question.strip()}")
    sections.append("Assistant:\n")
    return "\n\n".join(sections)
