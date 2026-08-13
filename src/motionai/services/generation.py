"""Application service orchestrating model inference and output artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

from motionai.backends import MoMaskBackend
from motionai.config import AppConfig
from motionai.domain import GenerationRequest
from motionai.rendering import HumanML3DMp4Renderer
from motionai.storage import create_run_directory, save_motion_artifacts


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class GenerationResult:
    run_id: str
    directory: Path
    video_path: Path
    load_seconds: float
    generation_seconds: float
    render_seconds: float


class GenerationService:
    """Coordinate one complete text-to-motion generation."""

    def __init__(self, config: AppConfig, progress: ProgressCallback | None = None) -> None:
        self.config = config
        self.progress = progress or (lambda _: None)

    def run(
        self,
        request: GenerationRequest,
        output_path: Path | None = None,
        backend: MoMaskBackend | None = None,
    ) -> GenerationResult:
        run = create_run_directory(self.config.output.directory, request.prompt)
        video_path = output_path or run.path / "motion.mp4"
        active_backend = backend or MoMaskBackend(self.config.momask)
        owns_backend = backend is None
        try:
            self.progress("Loading MoMask models...")
            started = time.perf_counter()
            active_backend.load()
            load_seconds = time.perf_counter() - started

            self.progress("Generating 3D motion...")
            started = time.perf_counter()
            motion = active_backend.generate(request)
            generation_seconds = time.perf_counter() - started

            if not self.config.output.render_mp4:
                raise ValueError("MP4 rendering is disabled by the active configuration.")
            self.progress("Rendering MP4...")
            started = time.perf_counter()
            rendered = HumanML3DMp4Renderer().render(
                motion, video_path, title=request.prompt
            )
            render_seconds = time.perf_counter() - started

            self.progress("Saving artifacts...")
            save_motion_artifacts(
                motion,
                rendered.parent,
                {
                    "run_id": run.run_id,
                    "requested_duration_seconds": request.duration_seconds,
                    "load_seconds": load_seconds,
                    "generation_seconds": generation_seconds,
                    "render_seconds": render_seconds,
                },
                save_npy=self.config.output.save_motion_npy,
                save_json=self.config.output.save_metadata_json,
            )
            self.progress("Generation completed.")
            return GenerationResult(
                run_id=run.run_id,
                directory=rendered.parent,
                video_path=rendered,
                load_seconds=load_seconds,
                generation_seconds=generation_seconds,
                render_seconds=render_seconds,
            )
        finally:
            if owns_backend:
                active_backend.unload()

