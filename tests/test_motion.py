import numpy as np
import pytest

from motionai.domain import GenerationRequest, Motion


def test_generation_request_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError, match="prompt"):
        GenerationRequest(prompt="  ")


def test_motion_normalizes_positions_to_float32() -> None:
    motion = Motion(positions=np.zeros((120, 22, 3)), fps=20)

    assert motion.positions.dtype == np.float32
    assert motion.duration_seconds == 6.0


def test_motion_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        Motion(positions=np.zeros((120, 66)), fps=20)

