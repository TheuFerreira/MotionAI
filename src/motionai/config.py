"""Typed loading of MotionAI YAML configuration files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from motionai.backends import MoMaskConfig
from motionai.exceptions import BackendConfigurationError


@dataclass(frozen=True)
class GenerationConfig:
    backend: str
    device: str
    fps: int
    batch_size: int
    default_duration_seconds: float
    default_seed: int


@dataclass(frozen=True)
class OutputConfig:
    directory: Path
    save_motion_npy: bool
    save_metadata_json: bool
    render_mp4: bool


@dataclass(frozen=True)
class PostprocessingConfig:
    foot_contact_correction: bool
    foot_ik_iterations: int


@dataclass(frozen=True)
class AppConfig:
    generation: GenerationConfig
    output: OutputConfig
    postprocessing: PostprocessingConfig
    momask: MoMaskConfig


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise BackendConfigurationError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise BackendConfigurationError(f"Configuration root must be a mapping: {path}")
    return data


def load_config(config_directory: Path = Path("configs")) -> AppConfig:
    """Load application and MoMask settings from the standard YAML files."""
    inference = _read_yaml(config_directory / "inference.yaml")
    models = _read_yaml(config_directory / "models.yaml")
    generation_data = inference["generation"]
    output_data = inference["output"]
    postprocessing_data = inference["postprocessing"]
    momask_data = models["momask"]
    generation = GenerationConfig(
        backend=str(generation_data["backend"]),
        device=str(generation_data["device"]),
        fps=int(generation_data["fps"]),
        batch_size=int(generation_data["batch_size"]),
        default_duration_seconds=float(generation_data["default_duration_seconds"]),
        default_seed=int(generation_data["default_seed"]),
    )
    if generation.backend != "momask":
        raise BackendConfigurationError(f"Unsupported backend: {generation.backend}")
    if generation.batch_size != 1:
        raise BackendConfigurationError("The initial MoMask backend requires batch_size 1.")
    output = OutputConfig(
        directory=Path(output_data["directory"]),
        save_motion_npy=bool(output_data["save_motion_npy"]),
        save_metadata_json=bool(output_data["save_metadata_json"]),
        render_mp4=bool(output_data["render_mp4"]),
    )
    postprocessing = PostprocessingConfig(
        foot_contact_correction=bool(postprocessing_data["foot_contact_correction"]),
        foot_ik_iterations=int(postprocessing_data["foot_ik_iterations"]),
    )
    momask = MoMaskConfig(
        source_directory=Path(momask_data["source_directory"]),
        checkpoint_directory=Path(momask_data["checkpoint_directory"]),
        cache_directory=Path(momask_data["cache_directory"]),
        transformer_name=str(momask_data["transformer_name"]),
        residual_name=str(momask_data["residual_name"]),
        checkpoint_file=str(momask_data["checkpoint_file"]),
        device=generation.device,
        fps=int(momask_data["fps"]),
        time_steps=int(momask_data["time_steps"]),
        cond_scale=float(momask_data["cond_scale"]),
    )
    return AppConfig(
        generation=generation,
        output=output,
        postprocessing=postprocessing,
        momask=momask,
    )
