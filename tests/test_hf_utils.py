from types import SimpleNamespace

from domainposttrain.hf_backend import _tokenizer_source


def test_adapter_uses_its_saved_tokenizer() -> None:
    config = SimpleNamespace(
        adapter_path="artifacts/adapter",
        tokenizer_name="custom/tokenizer",
        model_name="base/model",
        revision="abc123",
    )
    assert _tokenizer_source(config) == ("artifacts/adapter", None)


def test_base_model_supports_matching_custom_tokenizer() -> None:
    config = SimpleNamespace(
        adapter_path=None,
        tokenizer_name="custom/tokenizer",
        model_name="base/model",
        revision="abc123",
    )
    assert _tokenizer_source(config) == ("custom/tokenizer", "abc123")
