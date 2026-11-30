"""Optional Hugging Face causal-LM inference backend."""

from __future__ import annotations

from typing import Any

from .backends import GenerationResult
from .prompts import GenerationRequest, render_plain_prompt


def _tokenizer_source(config: Any) -> tuple[str, str | None]:
    """Reuse the adapter's saved tokenizer; allow the same override for base arms."""
    if config.adapter_path:
        return config.adapter_path, None
    return config.tokenizer_name or config.model_name, config.revision


class HuggingFaceBackend:
    def __init__(self, config: Any) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face inference requires: pip install -e '.[train]'"
            ) from exc
        self.torch = torch
        self.config = config
        tokenizer_source, tokenizer_revision = _tokenizer_source(config)
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            revision=tokenizer_revision,
            trust_remote_code=config.trust_remote_code,
        )
        if self.tokenizer.eos_token_id is None:
            raise ValueError("The inference tokenizer must define an EOS token")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = self._dtype(config.dtype)
        kwargs: dict[str, Any] = {
            "revision": config.revision,
            "trust_remote_code": config.trust_remote_code,
            "torch_dtype": dtype,
        }
        if config.load_in_4bit:
            from transformers import BitsAndBytesConfig

            if not torch.cuda.is_available():
                raise RuntimeError("4-bit inference requires a CUDA device")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"
        elif config.device == "auto" and torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(config.model_name, **kwargs)
        self.resolved_base_revision = (
            getattr(self.model.config, "_commit_hash", None) or config.revision
        )
        if config.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Loading a LoRA adapter requires peft") from exc
            self.model = PeftModel.from_pretrained(self.model, config.adapter_path)
        if not hasattr(self.model, "hf_device_map"):
            self.model.to(self._device(config.device))
        self.model.eval()

    def _device(self, requested: str) -> Any:
        if requested == "auto":
            requested = "cuda" if self.torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not self.torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return self.torch.device(requested)

    def _dtype(self, requested: str) -> Any:
        if requested == "auto":
            if self.torch.cuda.is_available():
                return (
                    self.torch.bfloat16
                    if self.torch.cuda.is_bf16_supported()
                    else self.torch.float16
                )
            return self.torch.float32
        mapping = {
            "float32": self.torch.float32,
            "float16": self.torch.float16,
            "bfloat16": self.torch.bfloat16,
        }
        if requested not in mapping:
            raise ValueError(f"Unsupported dtype: {requested}")
        return mapping[requested]

    def _render(self, request: GenerationRequest) -> str:
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                request.messages(),
                tokenize=False,
                add_generation_prompt=True,
            )
        return render_plain_prompt(request)

    def generate(
        self,
        request: GenerationRequest,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> GenerationResult:
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)
        # Match training: chat templates own special tokens; fallback adds EOS to answers only.
        encoded = self.tokenizer(
            self._render(request), return_tensors="pt", add_special_tokens=False
        )
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        input_tokens = encoded["input_ids"].shape[1]
        kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
        with self.torch.inference_mode():
            output = self.model.generate(**kwargs)
        generated = output[0, input_tokens:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return GenerationResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=len(generated),
            model_id=self.describe()["model_id"],
        )

    def describe(self) -> dict[str, Any]:
        model_id = self.config.model_name
        if self.config.adapter_path:
            model_id += f"+adapter:{self.config.adapter_path}"
        return {
            "backend": "hf",
            "model_id": model_id,
            "base_model": self.config.model_name,
            "requested_revision": self.config.revision,
            "resolved_base_revision": self.resolved_base_revision,
            "tokenizer_source": _tokenizer_source(self.config)[0],
            "adapter_path": self.config.adapter_path,
            "dtype": str(next(self.model.parameters()).dtype),
            "device": str(self.model.device),
            "trust_remote_code": self.config.trust_remote_code,
            "research_valid": True,
        }
