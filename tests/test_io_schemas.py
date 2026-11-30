from pathlib import Path

import pytest

from domainposttrain.io import read_jsonl, read_yaml, sha256_file, write_jsonl
from domainposttrain.schemas import Document, QAExample


def test_jsonl_round_trip_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [{"text": "中文", "value": 1}])
    assert read_jsonl(path) == [{"text": "中文", "value": 1}]
    assert len(sha256_file(path)) == 64


def test_jsonl_errors_include_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{}\nnot-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2"):
        read_jsonl(path)


def test_schema_rejects_unknown_fields_and_bad_split() -> None:
    with pytest.raises(ValueError, match="Unknown Document"):
        Document.from_dict(
            {"doc_id": "a", "title": "A", "text": "T", "topic": "x", "split": "test", "extra": 1}
        )
    with pytest.raises(ValueError, match="split"):
        QAExample(id="a", question="q", doc_id="d", split="unknown")


def test_yaml_must_be_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        read_yaml(path)
