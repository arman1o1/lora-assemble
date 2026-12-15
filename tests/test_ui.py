"""Offline Gradio compatibility tests for lora_assemble.ui."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from lora_assemble.engine import LoRAEngine, MockBackend
from lora_assemble.ui import _blocks_accepts_param, build_app


class _FakeContext:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    def __enter__(self) -> _FakeContext:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class _FakeWidget:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def change(self, **_kwargs: Any) -> None:
        return None

    def click(self, **_kwargs: Any) -> None:
        return None


def _make_fake_gradio(*, blocks_accepts_theme_css: bool) -> ModuleType:
    gr_mod = ModuleType("gradio")

    if blocks_accepts_theme_css:

        class _BlocksV4(_FakeContext):
            def __init__(
                self,
                *,
                title: str = "",
                theme: Any = None,
                css: str | None = None,
            ) -> None:
                super().__init__()
                self.init_kwargs = {"title": title, "theme": theme, "css": css}

        gr_mod.Blocks = _BlocksV4  # type: ignore[attr-defined]
    else:

        class _BlocksV6(_FakeContext):
            def __init__(self, *, title: str = "") -> None:
                super().__init__()
                self.init_kwargs = {"title": title}

        gr_mod.Blocks = _BlocksV6  # type: ignore[attr-defined]

    gr_mod.themes = SimpleNamespace(Soft=lambda **_kwargs: "soft-theme")  # type: ignore[attr-defined]
    gr_mod.HTML = _FakeWidget  # type: ignore[attr-defined]
    gr_mod.Row = _FakeContext  # type: ignore[attr-defined]
    gr_mod.Column = _FakeContext  # type: ignore[attr-defined]
    gr_mod.Group = _FakeContext  # type: ignore[attr-defined]
    gr_mod.Markdown = _FakeWidget  # type: ignore[attr-defined]
    gr_mod.Dropdown = _FakeWidget  # type: ignore[attr-defined]
    gr_mod.Textbox = _FakeWidget  # type: ignore[attr-defined]
    gr_mod.Slider = _FakeWidget  # type: ignore[attr-defined]
    gr_mod.Button = _FakeWidget  # type: ignore[attr-defined]
    return gr_mod


def test_ui_routes_theme_and_css_for_gradio_4_5_vs_6(monkeypatch: pytest.MonkeyPatch) -> None:
    gr4 = _make_fake_gradio(blocks_accepts_theme_css=True)
    assert _blocks_accepts_param(gr4, "theme") is True
    assert _blocks_accepts_param(gr4, "css") is True
    monkeypatch.setitem(sys.modules, "gradio", gr4)
    demo4, launch_kwargs4 = build_app(engine=LoRAEngine(MockBackend()))
    assert demo4.init_kwargs["theme"] == "soft-theme"
    assert isinstance(demo4.init_kwargs["css"], str)
    assert launch_kwargs4 == {}

    gr6 = _make_fake_gradio(blocks_accepts_theme_css=False)
    assert _blocks_accepts_param(gr6, "theme") is False
    assert _blocks_accepts_param(gr6, "css") is False
    monkeypatch.setitem(sys.modules, "gradio", gr6)
    demo6, launch_kwargs6 = build_app(engine=LoRAEngine(MockBackend()))
    assert demo6.init_kwargs == {"title": "LoRA Assemble"}
    assert launch_kwargs6["theme"] == "soft-theme"
    assert isinstance(launch_kwargs6["css"], str)
