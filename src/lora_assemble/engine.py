"""Thread-safe LoRA adapter inference engine with unified caching and hardware fallback."""

from __future__ import annotations

import importlib
import math
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from lora_assemble.catalog import ADAPTERS, BASE_MODEL, get_adapter

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "lora_assemble"


def _peft_adapter_name(adapter_id: str) -> str:
    """Sanitize a Hugging Face adapter repo ID for PEFT ModuleDict keys."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", adapter_id)


def _dtype_kwarg_name(transformers_version: str) -> str:
    """Return `dtype` for transformers >= 4.56 and `torch_dtype` for older releases."""
    match = re.match(r"^(\d+)\.(\d+)", transformers_version)
    if match is not None and (int(match.group(1)), int(match.group(2))) >= (4, 56):
        return "dtype"
    return "torch_dtype"


@dataclass(slots=True)
class EngineConfig:
    """Configuration for model loading, caching, and quantization."""

    base_model: str = BASE_MODEL
    cache_dir: Path = field(default_factory=lambda: DEFAULT_CACHE_DIR)
    use_4bit: bool | None = None
    trust_remote_code: bool = False
    max_input_length: int = 2048

    @property
    def models_cache_dir(self) -> Path:
        return self.cache_dir / "models"

    @property
    def adapters_cache_dir(self) -> Path:
        return self.cache_dir / "adapters"


@dataclass(slots=True)
class GenerationParams:
    """Sampling and decoding parameters for text generation."""

    temperature: float = 0.7
    max_new_tokens: int = 200
    top_p: float = 0.9
    repetition_penalty: float = 1.1

    def validate(self) -> None:
        if not math.isfinite(self.temperature) or not (0.0 <= self.temperature <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {self.temperature}")
        if isinstance(self.max_new_tokens, bool) or not (1 <= self.max_new_tokens <= 4096):
            raise ValueError(
                f"max_new_tokens must be between 1 and 4096, got {self.max_new_tokens}"
            )
        if not math.isfinite(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be positive, got {self.repetition_penalty}")

    def to_generate_kwargs(
        self, *, pad_token_id: int | None, eos_token_id: int | None
    ) -> dict[str, Any]:
        """Build clean kwargs for transformers `model.generate`, avoiding greedy-mode warnings."""
        self.validate()
        do_sample = self.temperature > 0.0
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(self.max_new_tokens),
            "do_sample": do_sample,
            "repetition_penalty": float(self.repetition_penalty),
            "pad_token_id": pad_token_id,
            "eos_token_id": eos_token_id,
        }
        if do_sample:
            kwargs["temperature"] = float(self.temperature)
            kwargs["top_p"] = float(self.top_p)
        return kwargs


@dataclass(slots=True)
class GenerationResult:
    """Structured output returned by `LoRAEngine.generate`."""

    adapter_id: str
    adapter_name: str
    base_model: str
    prompt: str
    text: str
    device: str
    quantized_4bit: bool
    latency_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "adapter_name": self.adapter_name,
            "base_model": self.base_model,
            "prompt": self.prompt,
            "text": self.text,
            "device": self.device,
            "quantized_4bit": self.quantized_4bit,
            "latency_seconds": round(self.latency_seconds, 4),
        }


class InferenceBackend(Protocol):
    """Protocol implemented by HuggingFaceBackend and offline test/mock backends."""

    config: EngineConfig

    def prefetch(
        self,
        adapter_ids: Sequence[str],
        *,
        include_base: bool = True,
    ) -> dict[str, str]: ...

    def ensure_adapter(self, adapter_id: str) -> None: ...

    def generate(self, prompt: str, adapter_id: str, params: GenerationParams) -> str: ...

    def loaded_adapters(self) -> list[str]: ...

    def device_info(self) -> tuple[str, bool]: ...


class MockBackend:
    """Deterministic offline backend for tests and `--mock` CLI verification."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config if config is not None else EngineConfig()
        self._loaded: list[str] = []
        self.active_adapter: str | None = None
        self.prefetched: list[str] = []

    def prefetch(
        self,
        adapter_ids: Sequence[str],
        *,
        include_base: bool = True,
    ) -> dict[str, str]:
        status: dict[str, str] = {}
        if include_base:
            self.prefetched.append(self.config.base_model)
            status[self.config.base_model] = f"cached:{self.config.models_cache_dir}"
        for adapter_id in adapter_ids:
            self.prefetched.append(adapter_id)
            status[adapter_id] = f"cached:{self.config.adapters_cache_dir}"
        return status

    def ensure_adapter(self, adapter_id: str) -> None:
        if adapter_id not in self._loaded:
            self._loaded.append(adapter_id)
        self.active_adapter = adapter_id

    def generate(self, prompt: str, adapter_id: str, params: GenerationParams) -> str:
        self.ensure_adapter(adapter_id)
        spec = get_adapter(adapter_id)
        mode = "sample" if params.temperature > 0.0 else "greedy"
        return (
            f"[Mock {spec.name} ({adapter_id}) | {mode}, temp={params.temperature}, "
            f"max_tokens={params.max_new_tokens}] Response to: {prompt.strip()}"
        )

    def loaded_adapters(self) -> list[str]:
        return list(self._loaded)

    def device_info(self) -> tuple[str, bool]:
        return ("mock-cpu", False)


class HuggingFaceBackend:
    """Lazy-loading PyTorch + Transformers + PEFT backend with unified cache_dir."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config if config is not None else EngineConfig()
        self._base_model: Any = None
        self._peft_model: Any = None
        self._tokenizer: Any = None
        self._loaded_adapters: list[str] = []
        self._active_adapter: str | None = None
        self._device_name: str = "uninitialized"
        self._quantized_4bit: bool = False

    def prefetch(
        self,
        adapter_ids: Sequence[str],
        *,
        include_base: bool = True,
    ) -> dict[str, str]:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required for prefetching. Install with: pip install 'lora-assemble[ml]'"
            ) from exc

        self.config.models_cache_dir.mkdir(parents=True, exist_ok=True)
        self.config.adapters_cache_dir.mkdir(parents=True, exist_ok=True)

        results: dict[str, str] = {}
        if include_base:
            local_path = snapshot_download(
                repo_id=self.config.base_model,
                cache_dir=str(self.config.models_cache_dir),
            )
            results[self.config.base_model] = str(local_path)

        for adapter_id in adapter_ids:
            local_path = snapshot_download(
                repo_id=adapter_id,
                cache_dir=str(self.config.adapters_cache_dir),
            )
            results[adapter_id] = str(local_path)
        return results

    def _ensure_base_model(self) -> None:
        if self._base_model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and Transformers are required for live inference. "
                "Install with: pip install 'lora-assemble[ml]'"
            ) from exc

        self.config.models_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = str(self.config.models_cache_dir)

        has_cuda = bool(torch.cuda.is_available())
        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

        if self.config.use_4bit is True and not has_cuda:
            raise RuntimeError("4-bit quantization requires a CUDA GPU.")

        quantization_config: Any = None
        should_try_4bit = has_cuda if self.config.use_4bit is None else bool(self.config.use_4bit)
        if should_try_4bit and has_cuda:
            try:
                importlib.import_module("bitsandbytes")
                from transformers import BitsAndBytesConfig

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                self._quantized_4bit = True
            except (ImportError, OSError) as exc:
                if self.config.use_4bit is True:
                    raise RuntimeError(
                        "4-bit quantization requires bitsandbytes. "
                        "Install with: pip install 'lora-assemble[quant]'"
                    ) from exc
                quantization_config = None
                self._quantized_4bit = False
        else:
            self._quantized_4bit = False

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model,
            cache_dir=cache_dir,
            trust_remote_code=self.config.trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype_kwarg = _dtype_kwarg_name(getattr(transformers, "__version__", "4.40.0"))
        load_kwargs: dict[str, Any] = {
            "cache_dir": cache_dir,
            "trust_remote_code": self.config.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
            load_kwargs["device_map"] = "auto"
            self._device_name = "cuda"
        elif has_cuda:
            load_kwargs[dtype_kwarg] = torch.float16
            load_kwargs["device_map"] = "auto"
            self._device_name = "cuda"
        elif has_mps:
            load_kwargs[dtype_kwarg] = torch.float16
            self._device_name = "mps"
        else:
            load_kwargs[dtype_kwarg] = torch.float32
            self._device_name = "cpu"

        model = AutoModelForCausalLM.from_pretrained(self.config.base_model, **load_kwargs)
        if self._device_name == "mps":
            model = model.to("mps")

        self._tokenizer = tokenizer
        self._base_model = model

    def ensure_adapter(self, adapter_id: str) -> None:
        self._ensure_base_model()
        if self._active_adapter == adapter_id and self._peft_model is not None:
            return

        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError(
                "peft is required for LoRA adapter loading. Install with: pip install 'lora-assemble[ml]'"
            ) from exc

        self.config.adapters_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = str(self.config.adapters_cache_dir)
        peft_name = _peft_adapter_name(adapter_id)

        if self._peft_model is None:
            self._peft_model = PeftModel.from_pretrained(
                self._base_model,
                adapter_id,
                adapter_name=peft_name,
                cache_dir=cache_dir,
            )
            self._loaded_adapters.append(adapter_id)
        elif adapter_id not in self._loaded_adapters:
            self._peft_model.load_adapter(
                adapter_id,
                adapter_name=peft_name,
                cache_dir=cache_dir,
            )
            self._loaded_adapters.append(adapter_id)

        self._peft_model.set_adapter(peft_name)
        if hasattr(self._peft_model, "eval"):
            self._peft_model.eval()
        self._active_adapter = adapter_id

    def generate(self, prompt: str, adapter_id: str, params: GenerationParams) -> str:
        import torch

        self.ensure_adapter(adapter_id)
        assert self._peft_model is not None
        assert self._tokenizer is not None

        encoded = self._tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_input_length,
        )
        input_len = int(encoded["input_ids"].shape[1])
        model_device = getattr(self._peft_model, "device", self._device_name)
        inputs = {k: v.to(model_device) for k, v in encoded.items()}

        gen_kwargs = params.to_generate_kwargs(
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        with torch.inference_mode():
            outputs = self._peft_model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][input_len:]
        return str(self._tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    def loaded_adapters(self) -> list[str]:
        return list(self._loaded_adapters)

    def device_info(self) -> tuple[str, bool]:
        return (self._device_name, self._quantized_4bit)


class LoRAEngine:
    """Thread-safe coordinator for prefetching, hot-swapping, and generating with LoRA adapters."""

    def __init__(self, backend: InferenceBackend | None = None) -> None:
        self._lock = threading.RLock()
        self.backend: InferenceBackend = backend if backend is not None else HuggingFaceBackend()

    def prefetch(
        self,
        adapter_ids: Sequence[str] | None = None,
        *,
        include_base: bool = True,
    ) -> dict[str, str]:
        targets = (
            list(ADAPTERS)
            if adapter_ids is None
            else [get_adapter(a).adapter_id for a in adapter_ids]
        )
        with self._lock:
            return self.backend.prefetch(targets, include_base=include_base)

    def switch_adapter(self, adapter_id: str) -> str:
        spec = get_adapter(adapter_id)
        with self._lock:
            self.backend.ensure_adapter(spec.adapter_id)
            return spec.adapter_id

    def loaded_adapters(self) -> list[str]:
        with self._lock:
            return self.backend.loaded_adapters()

    def generate(
        self,
        prompt: str,
        adapter_id: str,
        params: GenerationParams | None = None,
    ) -> GenerationResult:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Prompt must not be empty.")
        spec = get_adapter(adapter_id)
        gen_params = params if params is not None else GenerationParams()
        gen_params.validate()

        start = time.perf_counter()
        with self._lock:
            text = self.backend.generate(cleaned_prompt, spec.adapter_id, gen_params)
            device, quantized = self.backend.device_info()

        return GenerationResult(
            adapter_id=spec.adapter_id,
            adapter_name=spec.name,
            base_model=self.backend.config.base_model,
            prompt=cleaned_prompt,
            text=text,
            device=device,
            quantized_4bit=quantized,
            latency_seconds=time.perf_counter() - start,
        )
