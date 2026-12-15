"""Command-line interface for LoRA Assemble."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from lora_assemble.catalog import BASE_MODEL, DEFAULT_ADAPTER_ID, list_adapters
from lora_assemble.engine import (
    DEFAULT_CACHE_DIR,
    EngineConfig,
    GenerationParams,
    HuggingFaceBackend,
    InferenceBackend,
    LoRAEngine,
    MockBackend,
)


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and (stream.encoding or "").lower() != "utf-8":
            stream.reconfigure(encoding="utf-8", errors="replace")


def _make_engine(*, cache_dir: Path, mock: bool) -> LoRAEngine:
    config = EngineConfig(base_model=BASE_MODEL, cache_dir=cache_dir)
    backend: InferenceBackend = MockBackend(config) if mock else HuggingFaceBackend(config)
    return LoRAEngine(backend=backend)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-assemble",
        description="Hot-swap 11 Predibase LoRA adapters on Mistral-7B via CLI or Gradio UI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    adapters_parser = subparsers.add_parser("adapters", help="List available LoRA adapters.")
    adapters_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    prefetch_parser = subparsers.add_parser(
        "prefetch", help="Pre-download the base model and selected adapters to the local cache."
    )
    prefetch_parser.add_argument(
        "--adapters",
        default=None,
        help="Comma-separated adapter IDs (default: all 11 adapters).",
    )
    prefetch_parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip downloading the base model.",
    )
    prefetch_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory.",
    )
    prefetch_parser.add_argument(
        "--mock",
        action="store_true",
        help="Simulate prefetching offline without network downloads.",
    )
    prefetch_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    gen_parser = subparsers.add_parser("generate", help="Generate text with a chosen LoRA adapter.")
    gen_parser.add_argument("prompt", help="Input prompt text.")
    gen_parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER_ID,
        help=f"LoRA adapter ID (default: {DEFAULT_ADAPTER_ID}).",
    )
    gen_parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    gen_parser.add_argument("--max-tokens", type=int, default=200, help="Maximum new tokens.")
    gen_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory.",
    )
    gen_parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline with MockBackend instead of loading Mistral-7B weights.",
    )
    gen_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    ui_parser = subparsers.add_parser("ui", help="Launch the Gradio web UI.")
    ui_parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    ui_parser.add_argument("--port", type=int, default=7860, help="Port to listen on.")
    ui_parser.add_argument(
        "--share", action="store_true", help="Create a public Gradio share link."
    )
    ui_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory.",
    )
    ui_parser.add_argument(
        "--mock",
        action="store_true",
        help="Launch the UI backed by MockBackend (no GPU/weights required).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "adapters":
        items = [
            {
                "adapter_id": spec.adapter_id,
                "name": spec.name,
                "description": spec.description,
                "example": spec.example,
            }
            for spec in list_adapters()
        ]
        if args.json:
            print(
                json.dumps({"base_model": BASE_MODEL, "adapters": items}, indent=2, allow_nan=False)
            )
        else:
            print(f"Base Model: {BASE_MODEL}")
            for spec in list_adapters():
                print(f"- {spec.adapter_id} ({spec.name}): {spec.description}")
        return 0

    if args.command == "prefetch":
        engine = _make_engine(cache_dir=args.cache_dir, mock=args.mock)
        adapter_ids: list[str] | None
        if args.adapters is not None:
            adapter_ids = [item.strip() for item in args.adapters.split(",") if item.strip()]
            if not adapter_ids:
                print("--adapters must contain at least one adapter ID.", file=sys.stderr)
                return 2
        else:
            adapter_ids = None
        try:
            status = engine.prefetch(adapter_ids=adapter_ids, include_base=not args.skip_base)
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

        if args.json:
            print(json.dumps(status, indent=2, allow_nan=False))
        else:
            for repo_id, path in status.items():
                print(f"{repo_id} -> {path}")
        return 0

    if args.command == "generate":
        engine = _make_engine(cache_dir=args.cache_dir, mock=args.mock)
        try:
            result = engine.generate(
                args.prompt,
                args.adapter,
                GenerationParams(temperature=args.temperature, max_new_tokens=args.max_tokens),
            )
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

        if args.json:
            print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        else:
            print(f"Adapter: {result.adapter_name} ({result.adapter_id}) [{result.device}]")
            print(result.text)
        return 0

    if args.command == "ui":
        from lora_assemble.ui import launch_app

        engine = _make_engine(cache_dir=args.cache_dir, mock=args.mock)
        try:
            launch_app(host=args.host, port=args.port, share=args.share, engine=engine)
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0

    return 2
