import numpy as np
import pytest

from motionai.domain import Motion
from motionai.rendering import HumanML3DMp4Renderer


def test_renderer_rejects_non_humanml3d_skeleton(tmp_path) -> None:  # type: ignore[no-untyped-def]
    motion = Motion(positions=np.zeros((4, 21, 3)), fps=20)

    with pytest.raises(ValueError, match="22 joints"):
        HumanML3DMp4Renderer().render(motion, tmp_path / "invalid.mp4")

