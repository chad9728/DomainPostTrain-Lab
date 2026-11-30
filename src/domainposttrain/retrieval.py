"""A deterministic, dependency-free BM25 retriever for controlled RAG ablations."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .schemas import Document
from .text import tokenize

_RETRIEVAL_STOPWORDS = {
    "的",
    "了",
    "吗",
    "呢",
    "呀",
    "什",
    "么",
    "什么",
    "说",
    "明",
    "说明",
    "多少",
    "如何",
    "怎样",
    "是否",
    "哪个",
    "哪些",
    "哪种",
    "请",
    "回答",
    "介绍",
}


def _retrieval_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in _RETRIEVAL_STOPWORDS]


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    text: str
    topic: str
    split: str
    score: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "topic": self.topic,
            "split": self.split,
            "score": self.score,
        }


class BM25Retriever:
    def __init__(
        self,
        documents: Iterable[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.documents = sorted(documents, key=lambda item: item.doc_id)
        if not self.documents:
            raise ValueError("BM25Retriever requires at least one document")
        if len({doc.doc_id for doc in self.documents}) != len(self.documents):
            raise ValueError("BM25Retriever document IDs must be unique")
        self.k1 = k1
        self.b = b
        self._tokens = [_retrieval_tokens(f"{doc.title}\n{doc.text}") for doc in self.documents]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = sum(self._lengths) / len(self._lengths)
        if self._average_length == 0:
            raise ValueError("BM25Retriever documents contain no searchable tokens")
        self._frequencies = [Counter(tokens) for tokens in self._tokens]
        document_frequency: Counter[str] = Counter()
        for tokens in self._tokens:
            document_frequency.update(set(tokens))
        total = len(self.documents)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, *, top_k: int = 3, topic: str | None = None) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_terms = _retrieval_tokens(query)
        if not query_terms:
            return []
        hits: list[SearchHit] = []
        for index, document in enumerate(self.documents):
            if topic is not None and document.topic != topic:
                continue
            score = 0.0
            length_ratio = self._lengths[index] / self._average_length
            denominator_norm = self.k1 * (1 - self.b + self.b * length_ratio)
            for term in query_terms:
                frequency = self._frequencies[index].get(term, 0)
                if frequency:
                    score += (
                        self._idf[term] * frequency * (self.k1 + 1) / (frequency + denominator_norm)
                    )
            if score > 0:
                hits.append(
                    SearchHit(
                        doc_id=document.doc_id,
                        title=document.title,
                        text=document.text,
                        topic=document.topic,
                        split=document.split,
                        score=score,
                    )
                )
        hits.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return hits[:top_k]


def format_context(hits: Iterable[SearchHit]) -> str:
    return "\n\n".join(f"[{hit.doc_id}] {hit.title}\n{hit.text}" for hit in hits)


def hits_to_dict(hits: Iterable[SearchHit]) -> list[dict[str, str | float]]:
    return [hit.to_dict() for hit in hits]
