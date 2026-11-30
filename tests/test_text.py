from domainposttrain.text import (
    is_refusal,
    jaccard_similarity,
    normalize_answer,
    token_f1,
    tokenize,
)


def test_normalize_answer_handles_width_case_and_punctuation() -> None:
    assert normalize_answer(" Ｍｏｄｂｕｓ　ＲＴＵ。 ") == "modbus rtu"
    assert normalize_answer("IP67") == normalize_answer("ip67。")


def test_tokenize_includes_cjk_bigrams_and_decimal() -> None:
    tokens = tokenize("温度 0.5")
    assert "温" in tokens
    assert "温度" in tokens
    assert "0.5" in tokens


def test_token_f1_is_counter_based_and_handles_empty() -> None:
    assert token_f1("24 V DC", "24 V DC") == 1.0
    assert 0 < token_f1("24 V", "24 V DC") < 1
    assert token_f1("", "") == 1.0
    assert token_f1("", "answer") == 0.0


def test_refusal_detection_is_multilingual() -> None:
    assert is_refusal("根据文档，无法确定。")
    assert is_refusal("There is insufficient information.")
    assert not is_refusal("防护等级为 IP67。")


def test_character_similarity_is_symmetric() -> None:
    left = "AQ100 的整机重量是多少？"
    right = "AQ100 的整机重量是多少呀？"
    assert jaccard_similarity(left, right) == jaccard_similarity(right, left)
    assert jaccard_similarity(left, right) > 0.9
