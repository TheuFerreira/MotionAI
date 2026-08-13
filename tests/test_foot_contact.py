import numpy as np
import pytest
from pathlib import Path

from motionai.domain import Motion
from motionai.postprocessing import detect_foot_contacts, foot_sliding_distance


def test_sliding_metric_detects_horizontal_low_foot_motion() -> None:
    stationary = np.zeros((8, 22, 3), dtype=np.float32)
    sliding = stationary.copy()
    sliding[:, (7, 10, 8, 11), 0] = np.linspace(0.0, 0.7, 8)[:, None]
    contacts = np.ones((7, 4), dtype=np.bool_)

    assert foot_sliding_distance(stationary) == 0.0
    assert foot_sliding_distance(sliding, contacts) > 0.0


def test_contact_detector_returns_one_mask_per_foot_transition() -> None:
    positions = np.zeros((8, 22, 3), dtype=np.float32)

    contacts = detect_foot_contacts(positions)

    assert contacts.shape == (7, 4)
    assert contacts.all()


def test_correction_contract_requires_humanml3d_skeleton() -> None:
    with pytest.raises(ValueError, match="22-joint"):
        from motionai.postprocessing import MoMaskFootContactCorrector

        corrector = MoMaskFootContactCorrector(source_directory=Path("."))
        corrector.correct(Motion(np.zeros((4, 21, 3), dtype=np.float32), fps=20))
