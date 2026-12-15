"""Offline unit tests for LoRA catalog, GenerationParams, and LoRAEngine."""

from __future__ import annotations

import contextlib
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from lora_assemble.catalog import ADAPTERS, BASE_MODEL, DEFAULT_ADAPTER_ID, get_adapter
from lora_assemble.engine import (
    EngineConfig,
    GenerationParams,
    HuggingFaceBackend,
    LoRAEngine,
    MockBackend,
    _dtype_kwarg_name,
    _peft_adapter_name,
)


def test_catalog_preserves_all_eleven_adapters() -> None:
    assert len(ADAPTERS) == 11
    assert DEFAULT_ADAPTER_ID in ADAPTERS
    spec = get_adapter("predibase/wikisql")
    assert spec.name == "SQL Query Generation"
    assert "SQL" in spec.example

    with pytest.raises(ValueError, match="Unknown adapter"):
        get_adapter("predibase/does-not-exist")


def test_generation_params_greedy_vs_sampling_kwargs() -> None:
    greedy = GenerationParams(temperature=0.0, max_new_tokens=64)
    greedy_kwargs = greedy.to_generate_kwargs(pad_token_id=0, eos_token_id=2)
    assert greedy_kwargs["do_sample"] is False
    assert "temperature" not in greedy_kwargs
    assert "top_p" not in greedy_kwargs

    sampled = GenerationParams(temperature=0.6, max_new_tokens=128, top_p=0.95)
    sampled_kwargs = sampled.to_generate_kwargs(pad_token_id=0, eos_token_id=2)
    assert sampled_kwargs["do_sample"] is True
    assert sampled_kwargs["temperature"] == 0.6
    assert sampled_kwargs["top_p"] == 0.95

    with pytest.raises(ValueError, match="temperature"):
        GenerationParams(temperature=2.5).validate()
    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationParams(max_new_tokens=0).validate()


def test_generation_params_rejects_non_finite_and_bool() -> None:
    for bad_temp in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="temperature"):
            GenerationParams(temperature=bad_temp).validate()

    for bad_top_p in (math.nan, math.inf):
        with pytest.raises(ValueError, match="top_p"):
            GenerationParams(top_p=bad_top_p).validate()

    for bad_rep in (math.nan, math.inf, 0.0, -1.0):
        with pytest.raises(ValueError, match="repetition_penalty"):
            GenerationParams(repetition_penalty=bad_rep).validate()

    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationParams(max_new_tokens=True).validate()


def test_peft_adapter_name_and_dtype_kwarg_helpers() -> None:
    peft_names = [_peft_adapter_name(adapter_id) for adapter_id in ADAPTERS]
    assert len(set(peft_names)) == len(ADAPTERS)
    assert all("/" not in name and name.isidentifier() for name in peft_names)

    assert _dtype_kwarg_name("4.40.0") == "torch_dtype"
    assert _dtype_kwarg_name("4.55.2") == "torch_dtype"
    assert _dtype_kwarg_name("4.56.0") == "dtype"
    assert _dtype_kwarg_name("5.0.0") == "dtype"


def _install_hf_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_cuda: bool,
    has_mps: bool = False,
    transformers_version: str = "4.56.0",
    block_bitsandbytes: bool = True,
) -> dict[str, Any]:
    recorded: dict[str, Any] = {
        "tokenizer_calls": [],
        "model_calls": [],
        "peft_calls": [],
        "eval_calls": 0,
        "inference_mode_entries": 0,
    }

    torch_mod = ModuleType("torch")
    torch_mod.float16 = "torch.float16"  # type: ignore[attr-defined]
    torch_mod.float32 = "torch.float32"  # type: ignore[attr-defined]
    torch_mod.cuda = SimpleNamespace(is_available=lambda: has_cuda)  # type: ignore[attr-defined]
    torch_mod.backends = SimpleNamespace(  # type: ignore[attr-defined]
        mps=SimpleNamespace(is_available=lambda: has_mps)
    )

    @contextlib.contextmanager
    def _inference_mode() -> Any:
        recorded["inference_mode_entries"] += 1
        yield

    torch_mod.inference_mode = _inference_mode  # type: ignore[attr-defined]

    class _FakeEncoded(dict[str, Any]):
        pass

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], items: list[int] | None = None) -> None:
            self.shape = shape
            self._items = items or []

        def to(self, _device: Any) -> _FakeTensor:
            return self

        def __getitem__(self, item: Any) -> Any:
            return self._items[item]

    class _FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, prompt: str, **_kwargs: Any) -> _FakeEncoded:
            return _FakeEncoded({"input_ids": _FakeTensor((1, 3))})

        def decode(self, tokens: list[int], **_kwargs: Any) -> str:
            return f"decoded:{len(tokens)}"

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(repo_id: str, **kwargs: Any) -> _FakeTokenizer:
            recorded["tokenizer_calls"].append((repo_id, kwargs))
            return _FakeTokenizer()

    class _FakeBaseModel:
        def to(self, device: str) -> _FakeBaseModel:
            recorded["base_to"] = device
            return self

    class _AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo_id: str, **kwargs: Any) -> _FakeBaseModel:
            recorded["model_calls"].append((repo_id, kwargs))
            return _FakeBaseModel()

    class _BitsAndBytesConfig:
        def __init__(self, **kwargs: Any) -> None:
            recorded["bnb_config"] = kwargs

    transformers_mod = ModuleType("transformers")
    transformers_mod.__version__ = transformers_version  # type: ignore[attr-defined]
    transformers_mod.AutoTokenizer = _AutoTokenizer  # type: ignore[attr-defined]
    transformers_mod.AutoModelForCausalLM = _AutoModelForCausalLM  # type: ignore[attr-defined]
    transformers_mod.BitsAndBytesConfig = _BitsAndBytesConfig  # type: ignore[attr-defined]

    class _FakePeftModel:
        device = "cuda:0" if has_cuda else "cpu"

        @classmethod
        def from_pretrained(cls, base_model: Any, adapter_id: str, **kwargs: Any) -> _FakePeftModel:
            recorded["peft_calls"].append(("from_pretrained", adapter_id, kwargs))
            return cls()

        def load_adapter(self, adapter_id: str, **kwargs: Any) -> None:
            recorded["peft_calls"].append(("load_adapter", adapter_id, kwargs))

        def set_adapter(self, adapter_name: str) -> None:
            recorded["peft_calls"].append(("set_adapter", adapter_name, {}))

        def eval(self) -> _FakePeftModel:
            recorded["eval_calls"] += 1
            return self

        def generate(self, **_kwargs: Any) -> list[_FakeTensor]:
            return [_FakeTensor((5,), [10, 11, 12, 13, 14])]

    peft_mod = ModuleType("peft")
    peft_mod.PeftModel = _FakePeftModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    if block_bitsandbytes:
        monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    return recorded


def test_hf_backend_cuda_fallback_dtype_and_peft_adapter_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = _install_hf_stubs(
        monkeypatch,
        has_cuda=True,
        transformers_version="4.56.0",
        block_bitsandbytes=True,
    )
    cfg = EngineConfig(cache_dir=tmp_path / "cache", use_4bit=None)
    backend = HuggingFaceBackend(cfg)

    backend.ensure_adapter("predibase/magicoder")
    backend.ensure_adapter("predibase/wikisql")
    out = backend.generate("Write SQL", "predibase/wikisql", GenerationParams(temperature=0.0))

    assert out == "decoded:2"
    assert backend.device_info() == ("cuda", False)
    assert backend.loaded_adapters() == ["predibase/magicoder", "predibase/wikisql"]
    assert recorded["eval_calls"] == 2
    assert recorded["inference_mode_entries"] == 1

    tok_repo, tok_kwargs = recorded["tokenizer_calls"][0]
    assert tok_repo == BASE_MODEL
    assert tok_kwargs["cache_dir"] == str(cfg.models_cache_dir)
    assert tok_kwargs["trust_remote_code"] is False

    mod_repo, mod_kwargs = recorded["model_calls"][0]
    assert mod_repo == BASE_MODEL
    assert mod_kwargs["cache_dir"] == str(cfg.models_cache_dir)
    assert mod_kwargs["trust_remote_code"] is False
    assert mod_kwargs["dtype"] == "torch.float16"
    assert "torch_dtype" not in mod_kwargs
    assert "quantization_config" not in mod_kwargs

    assert recorded["peft_calls"][0] == (
        "from_pretrained",
        "predibase/magicoder",
        {"adapter_name": "predibase_magicoder", "cache_dir": str(cfg.adapters_cache_dir)},
    )
    assert recorded["peft_calls"][1] == ("set_adapter", "predibase_magicoder", {})
    assert recorded["peft_calls"][2] == (
        "load_adapter",
        "predibase/wikisql",
        {"adapter_name": "predibase_wikisql", "cache_dir": str(cfg.adapters_cache_dir)},
    )
    assert recorded["peft_calls"][3] == ("set_adapter", "predibase_wikisql", {})


def test_hf_backend_explicit_4bit_errors_without_cuda_or_bitsandbytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_hf_stubs(monkeypatch, has_cuda=False, block_bitsandbytes=True)
    backend_no_cuda = HuggingFaceBackend(EngineConfig(cache_dir=tmp_path / "c1", use_4bit=True))
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        backend_no_cuda.ensure_adapter("predibase/magicoder")

    _install_hf_stubs(monkeypatch, has_cuda=True, block_bitsandbytes=True)
    backend_no_bnb = HuggingFaceBackend(EngineConfig(cache_dir=tmp_path / "c2", use_4bit=True))
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        backend_no_bnb.ensure_adapter("predibase/magicoder")


def test_engine_prefetch_switch_and_generate_with_unified_cache(tmp_path: Path) -> None:
    cfg = EngineConfig(cache_dir=tmp_path / "lora_cache")
    backend = MockBackend(cfg)
    engine = LoRAEngine(backend=backend)

    prefetched = engine.prefetch(
        adapter_ids=["predibase/magicoder", "predibase/wikisql"],
        include_base=True,
    )
    assert BASE_MODEL in prefetched
    assert str(cfg.models_cache_dir) in prefetched[BASE_MODEL]
    assert str(cfg.adapters_cache_dir) in prefetched["predibase/magicoder"]

    engine.switch_adapter("predibase/magicoder")
    engine.switch_adapter("predibase/wikisql")
    assert engine.loaded_adapters() == ["predibase/magicoder", "predibase/wikisql"]
    assert backend.active_adapter == "predibase/wikisql"

    result = engine.generate(
        "Show all customers from New York",
        "predibase/wikisql",
        GenerationParams(temperature=0.0, max_new_tokens=100),
    )
    assert result.adapter_id == "predibase/wikisql"
    assert result.base_model == BASE_MODEL
    assert "greedy" in result.text
    assert result.device == "mock-cpu"
    assert result.quantized_4bit is False

    with pytest.raises(ValueError, match="Prompt must not be empty"):
        engine.generate("   ", "predibase/wikisql")
