"""Application service orchestrating model inference and output artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

from motionai.backends import MoMaskBackend
from motionai.config import AppConfig
from motionai.domain import GenerationRequest
from motionai.postprocessing import MoMaskFootContactCorrector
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
        correct_foot_contact: bool | None = None,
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

            correction_enabled = (
                self.config.postprocessing.foot_contact_correction
                if correct_foot_contact is None
                else correct_foot_contact
            )
            foot_metrics: dict[str, float | bool] = {
                "foot_contact_correction": correction_enabled
            }
            if correction_enabled:
                self.progress("Correcting foot contact...")
                correction_started = time.perf_counter()
                correction = MoMaskFootContactCorrector(
                    self.config.momask.source_directory,
                    iterations=self.config.postprocessing.foot_ik_iterations,
                ).correct(motion)
                motion = correction.motion
                foot_metrics.update(
                    {
                        "foot_contact_correction_seconds": time.perf_counter()
                        - correction_started,
                        "foot_sliding_before": correction.sliding_before,
                        "foot_sliding_after": correction.sliding_after,
                        "foot_sliding_improvement_percent": correction.improvement_percent,
                    }
                )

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
                    **foot_metrics,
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
