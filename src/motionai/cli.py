"""Command-line entry point for MotionAI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from motionai.backends import MoMaskBackend
from motionai.domain import GenerationRequest
from motionai.rendering import HumanML3DMp4Renderer


def build_parser() -> argparse.ArgumentParser:
    """Build the public MotionAI command-line parser."""
    parser = argparse.ArgumentParser(prog="motionai")
    subcommands = parser.add_subparsers(dest="command", required=True)
    generate = subcommands.add_parser("generate", help="Generate an MP4 motion from text.")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--duration", type=float, default=6.0)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    """Run the MotionAI command-line application."""
    arguments = build_parser().parse_args()
    if arguments.command == "generate":
        backend = MoMaskBackend()
        try:
            backend.load()
            motion = backend.generate(
                GenerationRequest(
                    prompt=arguments.prompt,
                    duration_seconds=arguments.duration,
                    seed=arguments.seed,
                )
            )
            output = HumanML3DMp4Renderer().render(
                motion, arguments.output, title=arguments.prompt
            )
            np.save(output.with_suffix(".npy"), motion.positions, allow_pickle=False)
            print(output.resolve())
        finally:
            backend.unload()


if __name__ == "__main__":
    main()
