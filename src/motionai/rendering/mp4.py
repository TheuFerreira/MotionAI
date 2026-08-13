"""MP4 stick-figure renderer for normalized MotionAI motions."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
from numpy.typing import NDArray

_MATPLOTLIB_CACHE = Path("data/motionai/cache/matplotlib").resolve()
_MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MATPLOTLIB_CACHE))

import matplotlib  # type: ignore[import-untyped]  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore[import-untyped]  # noqa: E402
import numpy as np  # noqa: E402

from motionai.domain import Motion  # noqa: E402
from motionai.rendering.humanml3d import (  # noqa: E402
    HUMANML3D_CHAIN_COLORS,
    HUMANML3D_KINEMATIC_CHAINS,
)


@dataclass(frozen=True)
class Mp4RenderConfig:
    """Visual and encoding settings for a stick-figure video."""

    width: int = 640
    height: int = 640
    dpi: int = 100
    codec: str = "libx264"
    quality: int = 8
    camera_radius: float = 1.0
    elevation: float = 120.0
    azimuth: float = -90.0


class HumanML3DMp4Renderer:
    """Render a 22-joint HumanML3D motion as an H.264 MP4."""

    def __init__(self, config: Mp4RenderConfig | None = None) -> None:
        self.config = config or Mp4RenderConfig()

    def render(self, motion: Motion, output_path: Path, title: str = "") -> Path:
        if motion.positions.shape[1] != 22:
            raise ValueError("The HumanML3D renderer requires exactly 22 joints.")

        output_path = output_path.with_suffix(".mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure = plt.figure(
            figsize=(self.config.width / self.config.dpi, self.config.height / self.config.dpi),
            dpi=self.config.dpi,
            facecolor="white",
        )
        axis = figure.add_subplot(111, projection="3d")
        figure.subplots_adjust(left=0, right=1, bottom=0, top=0.93)
        if title:
            figure.suptitle(title, fontsize=11)

        writer = imageio.get_writer(
            output_path,
            fps=motion.fps,
            codec=self.config.codec,
            quality=self.config.quality,
            macro_block_size=None,
            ffmpeg_log_level="error",
        )
        try:
            for frame in motion.positions:
                self._draw_frame(axis, frame, HUMANML3D_KINEMATIC_CHAINS)
                figure.canvas.draw()
                rgba = np.asarray(figure.canvas.buffer_rgba())
                writer.append_data(np.ascontiguousarray(rgba[:, :, :3]))
        finally:
            writer.close()
            plt.close(figure)

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"The MP4 renderer did not create {output_path}.")
        return output_path

    def _draw_frame(
        self,
        axis: Any,
        frame: NDArray[np.float32],
        chains: Sequence[Sequence[int]],
    ) -> None:
        axis.clear()
        root_x, _, root_z = frame[0]
        radius = self.config.camera_radius
        axis.set_xlim3d(root_x - radius, root_x + radius)
        axis.set_ylim3d(0.0, radius * 2.1)
        axis.set_zlim3d(root_z - radius, root_z + radius)
        axis.set_box_aspect((1.0, 1.2, 1.0))
        axis.view_init(elev=self.config.elevation, azim=self.config.azimuth)
        axis.set_axis_off()

        ground_x = np.array([root_x - radius, root_x + radius])
        ground_z = np.array([root_z - radius, root_z + radius])
        ground_x, ground_z = np.meshgrid(ground_x, ground_z)
        axis.plot_surface(
            ground_x,
            np.zeros_like(ground_x),
            ground_z,
            color="#e5e7eb",
            alpha=0.45,
            shade=False,
        )
        for chain, color in zip(chains, HUMANML3D_CHAIN_COLORS):
            points = frame[np.asarray(chain)]
            axis.plot3D(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                color=color,
                linewidth=4.0,
                solid_capstyle="round",
            )
        axis.scatter(
            frame[:, 0], frame[:, 1], frame[:, 2], color="#111827", s=12, depthshade=False
        )
