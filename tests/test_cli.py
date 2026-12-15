"""Offline CLI tests for lora-assemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from lora_assemble.catalog import ADAPTERS, BASE_MODEL
from lora_assemble.cli import main


def test_cli_adapters_prefetch_and_generate_mock(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["adapters", "--json"]) == 0
    adapters_out = json.loads(capsys.readouterr().out)
    assert adapters_out["base_model"] == BASE_MODEL
    assert len(adapters_out["adapters"]) == len(ADAPTERS)

    assert (
        main(
            [
                "prefetch",
                "--adapters",
                "predibase/cnn,predibase/magicoder",
                "--cache-dir",
                str(tmp_path),
                "--mock",
                "--json",
            ]
        )
        == 0
    )
    prefetch_out = json.loads(capsys.readouterr().out)
    assert BASE_MODEL in prefetch_out
    assert "predibase/cnn" in prefetch_out
    assert "predibase/magicoder" in prefetch_out

    assert (
        main(
            [
                "generate",
                "Write a Python factorial function",
                "--adapter",
                "predibase/magicoder",
                "--temperature",
                "0.2",
                "--max-tokens",
                "128",
                "--mock",
                "--json",
            ]
        )
        == 0
    )
    gen_out = json.loads(capsys.readouterr().out)
    assert gen_out["adapter_id"] == "predibase/magicoder"
    assert gen_out["device"] == "mock-cpu"
    assert "Write a Python factorial function" in gen_out["text"]

    assert main(["generate", "Hello", "--adapter", "predibase/invalid", "--mock"]) == 2


def test_cli_error_exit_codes_for_empty_prefetch_and_missing_gradio(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["prefetch", "--adapters", " , ", "--mock"]) == 2
    assert "--adapters must contain at least one adapter ID." in capsys.readouterr().err

    monkeypatch.setitem(sys.modules, "gradio", None)
    assert main(["ui", "--mock"]) == 2
    assert "Gradio is not installed" in capsys.readouterr().err
