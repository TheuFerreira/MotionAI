import json

import numpy as np

from motionai.domain import Motion
from motionai.storage import save_motion_artifacts


def test_saves_npy_and_json_in_same_directory(tmp_path) -> None:  # type: ignore[no-untyped-def]
    motion = Motion(
        positions=np.zeros((120, 22, 3), dtype=np.float32),
        fps=20,
        metadata={"backend": "momask"},
    )

    paths = save_motion_artifacts(motion, tmp_path, {"seed": 42})

    assert paths["npy"].parent == paths["json"].parent == tmp_path
    assert np.load(paths["npy"], allow_pickle=False).shape == (120, 22, 3)
    metadata = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert metadata["seed"] == 42
    assert metadata["actual_duration_seconds"] == 6.0
