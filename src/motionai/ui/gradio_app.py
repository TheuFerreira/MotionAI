"""Gradio interface bound exclusively to the local machine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from motionai.config import AppConfig, load_config
from motionai.services import LocalMotionSession


def _gradio() -> Any:
    try:
        import gradio as gr
    except ImportError as error:
        raise RuntimeError(
            "The local UI is not installed. Install requirements/ui.txt first."
        ) from error
    return gr


def build_local_app(config: AppConfig | None = None) -> Any:
    """Build a queued Gradio app around one persistent MoMask session."""
    gr = _gradio()
    active_config = config or load_config()
    session = LocalMotionSession(active_config)

    def initialize() -> str:
        session.load()
        return f"Ready on {session.backend.device}. MoMask is loaded."

    def generate(
        prompt: str,
        duration: float,
        seed: float,
        correct_feet: bool,
        progress: Any = gr.Progress(),
    ) -> tuple[str, str, str]:
        if not prompt.strip():
            raise gr.Error("Enter an English motion description.")

        stages = {
            "Loading MoMask models...": (0.05, "Checking loaded models"),
            "Generating 3D motion...": (0.2, "Generating motion"),
            "Correcting foot contact...": (0.6, "Locking feet and applying IK"),
            "Rendering MP4...": (0.7, "Rendering video"),
            "Saving artifacts...": (0.9, "Saving files"),
            "Generation completed.": (1.0, "Completed"),
        }

        def report(message: str) -> None:
            value, description = stages.get(message, (0.0, message))
            progress(value, desc=description)

        try:
            result = session.generate(
                prompt,
                float(duration),
                int(seed),
                correct_foot_contact=bool(correct_feet),
                progress=report,
            )
        except Exception as error:
            raise gr.Error(str(error)) from error
        metadata_path = result.directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        summary = (
            f"Generation: {result.generation_seconds:.2f}s | "
            f"Render: {result.render_seconds:.2f}s | "
            f"Model load/check: {result.load_seconds:.2f}s"
        )
        return str(result.video_path), json.dumps(metadata, indent=2), summary

    with gr.Blocks(title="MotionAI") as app:
        gr.Markdown("# MotionAI\nGenerate local 3D human motion from an English description.")
        status = gr.Textbox(label="Status", value="Loading MoMask...", interactive=False)
        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Motion description",
                    value="A person walks forward and waves with the right hand.",
                    lines=3,
                )
                duration = gr.Slider(
                    minimum=0.4,
                    maximum=9.8,
                    value=active_config.generation.default_duration_seconds,
                    step=0.2,
                    label="Duration (seconds)",
                )
                seed = gr.Number(
                    value=active_config.generation.default_seed,
                    precision=0,
                    minimum=0,
                    label="Seed",
                )
                correct_feet = gr.Checkbox(
                    value=active_config.postprocessing.foot_contact_correction,
                    label="Reduce foot sliding (IK)",
                    info="Locks feet during ground contact and preserves bone lengths.",
                )
                generate_button = gr.Button("Generate MP4", variant="primary")
            with gr.Column(scale=3):
                video = gr.Video(label="Generated motion", format="mp4", autoplay=True)
                timing = gr.Textbox(label="Performance", interactive=False)
                metadata = gr.Code(label="Metadata", language="json")

        app.load(initialize, outputs=status)
        generate_button.click(
            fn=generate,
            inputs=[prompt, duration, seed, correct_feet],
            outputs=[video, metadata, timing],
            concurrency_limit=1,
            concurrency_id="motionai-gpu",
            show_progress="full",
            api_name=False,
        )
        app.unload(session.close)
    return app.queue(max_size=8, api_open=False, default_concurrency_limit=1)


def launch_local_app(config_directory: Path = Path("configs"), port: int = 7860) -> None:
    """Launch MotionAI on loopback only, without public sharing."""
    app = build_local_app(load_config(config_directory))
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=True,
        show_error=True,
    )
