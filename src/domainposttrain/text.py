"""Shared text normalization, tokenization, and similarity functions."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_ASCII_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_SPACE_RE = re.compile(r"\s+")

REFUSAL_PHRASES = (
    "无法确定",
    "无法回答",
    "不能确定",
    "没有足够信息",
    "未提供相关信息",
    "我不知道",
    "cannot determine",
    "cannot answer",
    "do not know",
    "don't know",
    "insufficient information",
    "not enough information",
)


def normalize_space(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip()


def normalize_answer(text: str) -> str:
    """Normalize answers without treating an empty string as a valid answer."""
    text = unicodedata.normalize("NFKC", text).casefold()
    chars: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        chars.append(" " if category.startswith(("P", "S")) or char.isspace() else char)
    return normalize_space("".join(chars))


def tokenize(text: str, *, cjk_bigrams: bool = True) -> list[str]:
    """Tokenize Latin words/numbers and CJK characters with optional bigrams."""
    text = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    position = 0
    pattern = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u3400-\u9fff]+")
    for match in pattern.finditer(text):
        value = match.group(0)
        if _ASCII_RE.fullmatch(value):
            tokens.append(value)
        else:
            chars = list(value)
            tokens.extend(chars)
            if cjk_bigrams:
                tokens.extend("".join(chars[i : i + 2]) for i in range(len(chars) - 1))
        position = match.end()
    # Keeping this assignment explicit documents that all other Unicode symbols are ignored.
    _ = position
    return tokens


def character_ngrams(text: str, n: int = 3) -> set[str]:
    normalized = normalize_answer(text).replace(" ", "")
    if not normalized:
        return set()
    if len(normalized) < n:
        return {normalized}
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def jaccard_similarity(left: str, right: str) -> float:
    left_ngrams = character_ngrams(left)
    right_ngrams = character_ngrams(right)
    if not left_ngrams or not right_ngrams:
        return 0.0
    return len(left_ngrams & right_ngrams) / len(left_ngrams | right_ngrams)


def token_f1(prediction: str, reference: str) -> float:
    prediction_tokens = tokenize(normalize_answer(prediction), cjk_bigrams=False)
    reference_tokens = tokenize(normalize_answer(reference), cjk_bigrams=False)
    if not prediction_tokens or not reference_tokens:
        return float(prediction_tokens == reference_tokens)
    common = Counter(prediction_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def is_refusal(text: str) -> bool:
    normalized = normalize_answer(text)
    return any(normalize_answer(phrase) in normalized for phrase in REFUSAL_PHRASES)
