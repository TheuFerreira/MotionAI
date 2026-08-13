from pathlib import Path

from motionai.cli import build_parser


def test_generate_command_parses_public_arguments() -> None:
    arguments = build_parser().parse_args(
        [
            "generate",
            "--prompt",
            "A person walks.",
            "--duration",
            "4",
            "--seed",
            "7",
            "--output",
            "outputs/walk.mp4",
        ]
    )

    assert arguments.prompt == "A person walks."
    assert arguments.duration == 4.0
    assert arguments.seed == 7
    assert arguments.output == Path("outputs/walk.mp4")


def test_app_command_is_local_by_default() -> None:
    arguments = build_parser().parse_args(["app"])

    assert arguments.command == "app"
    assert arguments.port == 7860
    assert arguments.config_dir == Path("configs")
