"""Common interface implemented by text-to-motion backends."""

from abc import ABC, abstractmethod

from motionai.domain.motion import GenerationRequest, Motion


class TextToMotionBackend(ABC):
    """Lifecycle and generation contract for pretrained model adapters."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return whether all models are loaded and ready."""

    @abstractmethod
    def load(self) -> None:
        """Load model code and pretrained weights."""

    @abstractmethod
    def generate(self, request: GenerationRequest) -> Motion:
        """Generate one normalized motion."""

    @abstractmethod
    def unload(self) -> None:
        """Release models and accelerator memory."""

