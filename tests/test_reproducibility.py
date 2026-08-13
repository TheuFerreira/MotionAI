import numpy as np

from motionai.backends.base import TextToMotionBackend
from motionai.domain import GenerationRequest, Motion
from motionai.services import verify_reproducibility


class DeterministicBackend(TextToMotionBackend):
    @property
    def is_loaded(self) -> bool:
        return True

    def load(self) -> None:
        pass

    def generate(self, request: GenerationRequest) -> Motion:
        positions = np.full((4, 22, 3), request.seed, dtype=np.float32)
        return Motion(positions=positions, fps=20)

    def unload(self) -> None:
        pass


def test_detects_reproducible_backend() -> None:
    result = verify_reproducibility(
        DeterministicBackend(), GenerationRequest(prompt="A person walks.", seed=42)
    )

    assert result.reproducible
    assert result.first_sha256 == result.second_sha256
    assert result.maximum_absolute_difference == 0.0
