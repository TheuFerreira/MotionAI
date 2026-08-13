"""Command-line entry point for MotionAI."""

from __future__ import annotations

import argparse
from pathlib import Path

from motionai.backends import MoMaskBackend
from motionai.config import load_config
from motionai.domain import GenerationRequest
from motionai.rendering import HumanML3DMp4Renderer
from motionai.storage import create_run_directory, save_motion_artifacts


def build_parser() -> argparse.ArgumentParser:
    """Build the public MotionAI command-line parser."""
    parser = argparse.ArgumentParser(prog="motionai")
    subcommands = parser.add_subparsers(dest="command", required=True)
    generate = subcommands.add_parser("generate", help="Generate an MP4 motion from text.")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--duration", type=float)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--config-dir", type=Path, default=Path("configs"))
    generate.add_argument("--output", type=Path)
    return parser


def main() -> None:
    """Run the MotionAI command-line application."""
    arguments = build_parser().parse_args()
    if arguments.command == "generate":
        config = load_config(arguments.config_dir)
        duration = arguments.duration or config.generation.default_duration_seconds
        seed = arguments.seed if arguments.seed is not None else config.generation.default_seed
        run = create_run_directory(config.output.directory, arguments.prompt)
        output = arguments.output or run.path / "motion.mp4"
        backend = MoMaskBackend(config.momask)
        try:
            backend.load()
            motion = backend.generate(
                GenerationRequest(
                    prompt=arguments.prompt,
                    duration_seconds=duration,
                    seed=seed,
                )
            )
            rendered_output = HumanML3DMp4Renderer().render(
                motion, output, title=arguments.prompt
            )
            save_motion_artifacts(
                motion,
                rendered_output.parent,
                {
                    "run_id": run.run_id,
                    "requested_duration_seconds": duration,
                },
                save_npy=config.output.save_motion_npy,
                save_json=config.output.save_metadata_json,
            )
            print(rendered_output.resolve())
        finally:
            backend.unload()


if __name__ == "__main__":
    main()
