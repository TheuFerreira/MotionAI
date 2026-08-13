"""Command-line entry point for MotionAI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from motionai.config import load_config
from motionai.domain import GenerationRequest
from motionai.exceptions import MotionAIError
from motionai.services import GenerationService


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
    app = subcommands.add_parser("app", help="Launch the local MotionAI interface.")
    app.add_argument("--port", type=int, default=7860)
    app.add_argument("--config-dir", type=Path, default=Path("configs"))
    return parser


def main() -> None:
    """Run the MotionAI command-line application."""
    try:
        arguments = build_parser().parse_args()
        if arguments.command == "generate":
            config = load_config(arguments.config_dir)
            duration = arguments.duration or config.generation.default_duration_seconds
            seed = arguments.seed if arguments.seed is not None else config.generation.default_seed
            service = GenerationService(config, progress=lambda message: print(f"[MotionAI] {message}"))
            result = service.run(
                GenerationRequest(
                    prompt=arguments.prompt,
                    duration_seconds=duration,
                    seed=seed,
                ),
                output_path=arguments.output,
            )
            print(f"Video: {result.video_path.resolve()}")
            print(
                "Timings: "
                f"load={result.load_seconds:.2f}s, "
                f"generation={result.generation_seconds:.2f}s, "
                f"render={result.render_seconds:.2f}s"
            )
        elif arguments.command == "app":
            from motionai.ui import launch_local_app

            launch_local_app(arguments.config_dir, arguments.port)
    except (MotionAIError, ValueError, KeyError, OSError, RuntimeError) as error:
        print(f"MotionAI error: {error}", file=sys.stderr)
        raise SystemExit(1) from error



if __name__ == "__main__":
    main()
