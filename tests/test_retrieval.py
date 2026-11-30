from pathlib import Path

import pytest

from domainposttrain.io import read_jsonl
from domainposttrain.retrieval import BM25Retriever, format_context
from domainposttrain.schemas import Document

ROOT = Path(__file__).resolve().parents[1]


def retriever() -> BM25Retriever:
    documents = [
        Document.from_dict(row) for row in read_jsonl(ROOT / "data/processed/documents.jsonl")
    ]
    return BM25Retriever(documents)


def test_error_code_outranks_generic_instruction_words() -> None:
    hits = retriever().search("AQ300 出现 E13 说明什么？", top_k=3)
    assert hits[0].doc_id == "aq300-troubleshooting"


def test_retrieval_and_context_keep_source_metadata() -> None:
    hits = retriever().search("AQ300 默认使用哪个 TCP 端口？", top_k=1)
    assert [hit.doc_id for hit in hits] == ["aq300-connectivity"]
    context = format_context(hits)
    assert "[aq300-connectivity]" in context
    assert "502" in context


def test_empty_query_and_invalid_top_k() -> None:
    assert retriever().search("？？", top_k=3) == []
    with pytest.raises(ValueError, match="top_k"):
        retriever().search("AQ300", top_k=0)


def test_unsearchable_and_duplicate_documents_are_rejected() -> None:
    stopword_doc = Document(doc_id="stop", title="说明", text="什么", topic="one", split="test")
    with pytest.raises(ValueError, match="searchable tokens"):
        BM25Retriever([stopword_doc])
    duplicate = Document(doc_id="same", title="A", text="有效内容", topic="one", split="test")
    with pytest.raises(ValueError, match="unique"):
        BM25Retriever([duplicate, duplicate])


def test_ties_are_deterministic_and_topic_filter_is_applied() -> None:
    documents = [
        Document(doc_id="b", title="B", text="共同内容", topic="two", split="test"),
        Document(doc_id="a", title="A", text="共同内容", topic="one", split="test"),
    ]
    engine = BM25Retriever(documents)
    assert [hit.doc_id for hit in engine.search("共同内容", top_k=2)] == ["a", "b"]
    assert [hit.doc_id for hit in engine.search("共同内容", top_k=2, topic="two")] == ["b"]
