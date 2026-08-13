from pathlib import Path

import pytest

from motionai.backends.momask import MoMaskBackend, MoMaskConfig
from motionai.domain import GenerationRequest
from motionai.exceptions import BackendConfigurationError, BackendNotLoadedError


def test_generate_requires_loaded_backend(tmp_path: Path) -> None:
    backend = MoMaskBackend(
        MoMaskConfig(
            source_directory=tmp_path / "source",
            checkpoint_directory=tmp_path / "checkpoints",
            device="cpu",
        )
    )

    with pytest.raises(BackendNotLoadedError, match="Load"):
        backend.generate(GenerationRequest(prompt="A person walks forward."))


def test_load_reports_missing_source(tmp_path: Path) -> None:
    backend = MoMaskBackend(
        MoMaskConfig(
            source_directory=tmp_path / "source",
            checkpoint_directory=tmp_path / "checkpoints",
            device="cpu",
        )
    )

    with pytest.raises(BackendConfigurationError, match="gen_t2m.py"):
        backend.load()

