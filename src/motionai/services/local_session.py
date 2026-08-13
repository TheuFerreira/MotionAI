"""Long-lived local model session for interactive applications."""

from __future__ import annotations

from threading import Lock

from motionai.backends import MoMaskBackend
from motionai.config import AppConfig
from motionai.domain import GenerationRequest
from motionai.services.generation import GenerationResult, GenerationService, ProgressCallback


class LocalMotionSession:
    """Keep MoMask resident in memory and serialize all GPU work."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.backend = MoMaskBackend(config.momask)
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self.backend.is_loaded

    def load(self) -> None:
        with self._lock:
            self.backend.load()

    def generate(
        self,
        prompt: str,
        duration_seconds: float,
        seed: int,
        correct_foot_contact: bool = True,
        progress: ProgressCallback | None = None,
    ) -> GenerationResult:
        with self._lock:
            service = GenerationService(self.config, progress=progress)
            return service.run(
                GenerationRequest(
                    prompt=prompt,
                    duration_seconds=duration_seconds,
                    seed=seed,
                ),
                backend=self.backend,
                correct_foot_contact=correct_foot_contact,
            )

    def close(self) -> None:
        with self._lock:
            self.backend.unload()

    def __enter__(self) -> "LocalMotionSession":
        self.load()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
