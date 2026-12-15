"""Optional Gradio web UI for LoRA Assemble (lazy-imports gradio)."""

from __future__ import annotations

import inspect
from typing import Any

from lora_assemble.catalog import ADAPTERS, BASE_MODEL, DEFAULT_ADAPTER_ID
from lora_assemble.engine import GenerationParams, LoRAEngine

CUSTOM_CSS = """
.main-header {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 1rem;
    margin-bottom: 1.5rem;
}
.main-header h1 {
    color: white;
    margin: 0;
    font-size: 2.2rem;
}
.main-header p {
    color: rgba(255, 255, 255, 0.9);
    margin-top: 0.5rem;
}
.adapter-card {
    background: linear-gradient(145deg, #f0f4ff, #e8eeff);
    border-radius: 0.75rem;
    padding: 1rem;
    border-left: 4px solid #667eea;
}
"""


def _blocks_accepts_param(gr_module: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(gr_module.Blocks.__init__)
        return param_name in sig.parameters
    except (TypeError, ValueError):
        return False


def build_app(engine: LoRAEngine | None = None) -> tuple[Any, dict[str, Any]]:
    """Build the Gradio Blocks app and return `(demo, extra_launch_kwargs)`."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Gradio is not installed. Install UI dependencies with: pip install 'lora-assemble[ui]'"
        ) from exc

    active_engine = engine if engine is not None else LoRAEngine()
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="purple", neutral_hue="slate")
    default_spec = ADAPTERS[DEFAULT_ADAPTER_ID]

    def update_info(adapter_id: str) -> tuple[str, str]:
        spec = ADAPTERS.get(adapter_id)
        if spec is None:
            return ("", "")
        return (spec.description, spec.example)

    def handle_generate(
        prompt: str,
        adapter_id: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        if not prompt.strip():
            return "Please enter a prompt."
        try:
            result = active_engine.generate(
                prompt,
                adapter_id,
                GenerationParams(temperature=float(temperature), max_new_tokens=int(max_tokens)),
            )
            return result.text
        except Exception as exc:
            return f"Error: {exc}"

    blocks_kwargs: dict[str, Any] = {"title": "LoRA Assemble"}
    launch_kwargs: dict[str, Any] = {}
    for key, value in (("theme", theme), ("css", CUSTOM_CSS)):
        if _blocks_accepts_param(gr, key):
            blocks_kwargs[key] = value
        else:
            launch_kwargs[key] = value

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="main-header">
                <h1>LoRA Assemble</h1>
                <p>Hot-swap 11 specialized Predibase LoRA adapters on Mistral-7B</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Configuration")
                adapter_dropdown = gr.Dropdown(
                    choices=[(spec.name, spec.adapter_id) for spec in ADAPTERS.values()],
                    value=DEFAULT_ADAPTER_ID,
                    label="Select LoRA Adapter",
                    info="Adapters load on demand and stay cached in memory",
                )
                with gr.Group():
                    gr.Markdown("**Adapter Info**", elem_classes=["adapter-card"])
                    adapter_desc = gr.Textbox(
                        label="Description",
                        value=default_spec.description,
                        interactive=False,
                        lines=2,
                    )
                    example_text = gr.Textbox(
                        label="Example Prompt",
                        value=default_spec.example,
                        interactive=False,
                        lines=2,
                    )

                gr.Markdown("### Generation Settings")
                temperature = gr.Slider(
                    minimum=0.0,
                    maximum=2.0,
                    value=0.7,
                    step=0.1,
                    label="Temperature",
                    info="0.0 = greedy decoding; higher = more creative",
                )
                max_tokens = gr.Slider(
                    minimum=50,
                    maximum=500,
                    value=200,
                    step=25,
                    label="Max Tokens",
                    info="Maximum length of generated response",
                )

            with gr.Column(scale=2):
                gr.Markdown("### Input & Output")
                prompt_input = gr.Textbox(
                    label="Your Prompt",
                    placeholder="Enter your prompt here...",
                    lines=5,
                )
                generate_btn = gr.Button("Generate Response", variant="primary", size="lg")
                output = gr.Textbox(label="Generated Response", lines=12)

        gr.Markdown(
            f"**Base Model**: `{BASE_MODEL}` | **Adapters by**: [Predibase](https://huggingface.co/predibase)"
        )

        adapter_dropdown.change(
            fn=update_info,
            inputs=[adapter_dropdown],
            outputs=[adapter_desc, example_text],
        )
        generate_btn.click(
            fn=handle_generate,
            inputs=[prompt_input, adapter_dropdown, temperature, max_tokens],
            outputs=[output],
        )

    return demo, launch_kwargs


def launch_app(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    engine: LoRAEngine | None = None,
) -> None:
    """Build and launch the Gradio web UI."""
    demo, extra_launch_kwargs = build_app(engine=engine)
    demo.launch(server_name=host, server_port=port, share=share, **extra_launch_kwargs)
