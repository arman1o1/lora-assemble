"""LoRA Assemble: hot-swap 11 Predibase LoRA adapters on Mistral-7B."""

from lora_assemble.catalog import (
    ADAPTERS,
    BASE_MODEL,
    DEFAULT_ADAPTER_ID,
    AdapterSpec,
    get_adapter,
    list_adapters,
)
from lora_assemble.engine import (
    DEFAULT_CACHE_DIR,
    EngineConfig,
    GenerationParams,
    GenerationResult,
    HuggingFaceBackend,
    LoRAEngine,
    MockBackend,
)

__all__ = [
    "ADAPTERS",
    "BASE_MODEL",
    "DEFAULT_ADAPTER_ID",
    "DEFAULT_CACHE_DIR",
    "AdapterSpec",
    "EngineConfig",
    "GenerationParams",
    "GenerationResult",
    "HuggingFaceBackend",
    "LoRAEngine",
    "MockBackend",
    "get_adapter",
    "list_adapters",
]

__version__ = "0.2.0"
