"""Application-specific exceptions."""


class MotionAIError(Exception):
    """Base exception for MotionAI."""


class BackendConfigurationError(MotionAIError):
    """Raised when a backend is not ready to run."""


class BackendNotLoadedError(MotionAIError):
    """Raised when generation is requested before loading a backend."""

