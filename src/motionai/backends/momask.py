"""MoMask adapter isolated from the upstream research-code layout."""

from dataclasses import dataclass
from functools import partial
from importlib import import_module
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import random
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch

from motionai.backends.base import TextToMotionBackend
from motionai.domain.motion import GenerationRequest, Motion
from motionai.exceptions import BackendConfigurationError, BackendNotLoadedError


@dataclass(frozen=True)
class MoMaskConfig:
    """Locations and inference settings for the official MoMask artifacts."""

    source_directory: Path = Path("data/momask/source")
    checkpoint_directory: Path = Path("checkpoints/momask")
    cache_directory: Path = Path("data/momask/cache")
    dataset_name: str = "t2m"
    transformer_name: str = "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns"
    residual_name: str = "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw"
    checkpoint_file: str = "latest.tar"
    device: str = "auto"
    fps: int = 20
    time_steps: int = 10
    cond_scale: float = 4.0
    temperature: float = 1.0
    topk_filter_threshold: float = 0.9

    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise BackendConfigurationError("CUDA was requested but is unavailable.")
        return torch.device(self.device)


class MoMaskBackend(TextToMotionBackend):
    """Run official MoMask weights behind the MotionAI backend contract."""

    def __init__(self, config: MoMaskConfig | None = None) -> None:
        self.config = config or MoMaskConfig()
        self.device = self.config.resolved_device()
        self._legacy: ModuleType | None = None
        self._motion_process: ModuleType | None = None
        self._vq_model: Any = None
        self._transformer: Any = None
        self._residual: Any = None
        self._mean: NDArray[np.float32] | None = None
        self._std: NDArray[np.float32] | None = None

    @property
    def is_loaded(self) -> bool:
        return all(
            model is not None
            for model in (self._vq_model, self._transformer, self._residual)
        ) and self._mean is not None and self._std is not None

    def _validate_layout(self) -> None:
        source = self.config.source_directory.resolve()
        if not (source / "gen_t2m.py").is_file():
            raise BackendConfigurationError(
                f"MoMask source was not found at {source}. Expected gen_t2m.py."
            )

        transformer_root = (
            self.config.checkpoint_directory
            / self.config.dataset_name
            / self.config.transformer_name
        )
        required = [
            transformer_root / "opt.txt",
            transformer_root / "model" / self.config.checkpoint_file,
            self.config.checkpoint_directory
            / self.config.dataset_name
            / self.config.residual_name
            / "opt.txt",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise BackendConfigurationError(
                "MoMask checkpoints are incomplete. Missing: " + ", ".join(missing)
            )

    def load(self) -> None:
        if self.is_loaded:
            return
        self._validate_layout()
        source = str(self.config.source_directory.resolve())
        if source not in sys.path:
            sys.path.insert(0, source)

        cache = self.config.cache_directory.resolve()
        matplotlib_cache = cache / "matplotlib"
        clip_cache = cache / "clip"
        matplotlib_cache.mkdir(parents=True, exist_ok=True)
        clip_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

        clip: Any = import_module("clip")
        if not getattr(clip.load, "_motionai_cache_configured", False):
            cached_load = partial(clip.load, download_root=str(clip_cache))
            setattr(cached_load, "_motionai_cache_configured", True)
            clip.load = cached_load

        self._legacy = import_module("gen_t2m")
        self._motion_process = import_module("utils.motion_process")
        get_opt = import_module("utils.get_opt").get_opt

        root = (
            self.config.checkpoint_directory
            / self.config.dataset_name
            / self.config.transformer_name
        )
        model_opt = get_opt(str(root / "opt.txt"), device=self.device)
        model_opt.checkpoints_dir = str(self.config.checkpoint_directory.resolve())
        vq_root = (
            self.config.checkpoint_directory / self.config.dataset_name / model_opt.vq_name
        )
        vq_opt = get_opt(str(vq_root / "opt.txt"), device=self.device)
        vq_opt.checkpoints_dir = str(self.config.checkpoint_directory.resolve())
        vq_opt.dim_pose = 263

        self._vq_model, vq_opt = self._legacy.load_vq_model(vq_opt)
        model_opt.num_tokens = vq_opt.nb_code
        model_opt.num_quantizers = vq_opt.num_quantizers
        model_opt.code_dim = vq_opt.code_dim

        residual_root = (
            self.config.checkpoint_directory
            / self.config.dataset_name
            / self.config.residual_name
        )
        residual_opt = get_opt(str(residual_root / "opt.txt"), device=self.device)
        residual_opt.checkpoints_dir = str(self.config.checkpoint_directory.resolve())
        loader_options = SimpleNamespace(
            device=self.device,
            name=self.config.transformer_name,
        )
        self._residual = self._legacy.load_res_model(residual_opt, vq_opt, loader_options)
        self._transformer = self._legacy.load_trans_model(
            model_opt, loader_options, self.config.checkpoint_file
        )

        for model in (self._vq_model, self._transformer, self._residual):
            model.eval().to(self.device)
        self._mean = np.load(vq_root / "meta" / "mean.npy")
        self._std = np.load(vq_root / "meta" / "std.npy")

    def generate(self, request: GenerationRequest) -> Motion:
        if not self.is_loaded or self._motion_process is None:
            raise BackendNotLoadedError("Load the MoMask backend before generation.")

        self._seed_everything(request.seed)
        frame_count = max(4, round(request.duration_seconds * self.config.fps / 4) * 4)
        token_lengths = torch.tensor([frame_count // 4], device=self.device).long()
        captions = [request.prompt.strip()]

        with torch.inference_mode():
            token_ids = self._transformer.generate(
                captions,
                token_lengths,
                timesteps=self.config.time_steps,
                cond_scale=self.config.cond_scale,
                temperature=self.config.temperature,
                topk_filter_thres=self.config.topk_filter_threshold,
                gsample=True,
            )
            token_ids = self._residual.generate(
                token_ids, captions, token_lengths, temperature=1, cond_scale=5
            )
            encoded_motion = self._vq_model.forward_decoder(token_ids)[0, :frame_count]

        normalized = encoded_motion.detach().cpu().numpy()
        features = normalized * self._std + self._mean
        joints = self._motion_process.recover_from_ric(
            torch.from_numpy(features).float(), 22
        ).numpy()

        return Motion(
            positions=joints,
            fps=self.config.fps,
            metadata={
                "backend": "momask",
                "model": self.config.transformer_name,
                "prompt": request.prompt,
                "seed": request.seed,
                "device": str(self.device),
            },
        )

    def unload(self) -> None:
        self._vq_model = None
        self._transformer = None
        self._residual = None
        self._mean = None
        self._std = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
