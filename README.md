# LoRA Assemble

Hot-swap **11 specialized Predibase LoRA adapters** on **`mistralai/Mistral-7B-v0.1`** via a typed Python engine, unified CLI, and optional Gradio web UI.

![App Demo Interface](demo.png)

## Features

- **11 Specialized LoRA Adapters:** Summarization, NER, code generation, SQL generation, customer support, toxicity detection, and more.
- **Clean Multi-Adapter Hot-Swapping:** Uses PEFT `load_adapter` + `set_adapter` behind a thread-safe `LoRAEngine` without reloading or re-wrapping the base model.
- **Unified Local Cache:** `prefetch` and model/adapter loaders share the same `cache_dir` (`~/.cache/lora_assemble/` by default) so weights are never downloaded twice.
- **Hardware-Aware Loading:** Uses 4-bit NF4 quantization (`bitsandbytes`) automatically when CUDA is available, and falls back cleanly to MPS or CPU.
- **Exact Token-Offset Decoding:** Slices generated tokens directly after the prompt length rather than relying on fragile string prefix stripping.
- **Modular Extras & Offline Mode:** Core package + CLI + `--mock` mode run with zero heavy ML dependencies installed.

## Available Adapters

| Adapter | Use Case |
| :--- | :--- |
| `predibase/cnn` | News summarization (CNN/DailyMail style) |
| `predibase/conllpp` | Named Entity Recognition |
| `predibase/magicoder` | Code generation |
| `predibase/agnews_explained` | News classification with explanations |
| `predibase/customer_support` | Customer support responses |
| `predibase/tldr_headline_gen` | Headline generation |
| `predibase/tldr_content_gen` | TL;DR summarization |
| `predibase/wikisql` | Natural language to SQL |
| `predibase/hellaswag` | Commonsense reasoning |
| `predibase/jigsaw` | Toxicity detection |
| `predibase/drop_explained` | Reading comprehension |

## Installation

Requires Python 3.10+.

```bash
# Core package + CLI (lightweight, supports --mock offline mode)
uv venv && uv pip install -e .

# Live local inference (PyTorch + Transformers + PEFT + Accelerate + Hugging Face Hub)
uv pip install -e ".[ml]"

# Optional 4-bit CUDA quantization + Gradio UI
uv pip install -e ".[all]"

# Development tools (pytest, ruff, mypy)
uv pip install -e ".[dev]"
```

Standard `pip` works the same way (`pip install -e ".[all]"`).

## Usage

### CLI

```bash
# List all 11 supported adapters
lora-assemble adapters

# Optionally pre-download base model and selected adapters to ~/.cache/lora_assemble
lora-assemble prefetch --adapters predibase/magicoder,predibase/wikisql

# Generate text (pass --mock to test offline without downloading weights)
lora-assemble generate "Write a Python function to compute factorial." --adapter predibase/magicoder --mock

# Launch the Gradio web UI (requires `pip install -e ".[ui]"`)
lora-assemble ui --host 127.0.0.1 --port 7860
```

### Python API

```python
from lora_assemble import GenerationParams, LoRAEngine

engine = LoRAEngine()
result = engine.generate(
    "Convert to SQL: Show all customers from New York with orders over $100",
    adapter_id="predibase/wikisql",
    params=GenerationParams(temperature=0.2, max_new_tokens=128),
)
print(result.text)
```

## Development & Verification

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest
```

## License & Credits

- **Repository Code:** MIT License – see [LICENSE](LICENSE).
- **Base Model:** [`mistralai/Mistral-7B-v0.1`](https://huggingface.co/mistralai/Mistral-7B-v0.1) (Mistral AI, Apache 2.0).
- **LoRA Adapters:** [Predibase](https://huggingface.co/predibase) (check individual adapter licenses).
