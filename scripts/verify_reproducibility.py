"""Verify deterministic MoMask generation with a fixed seed."""

from motionai.backends import MoMaskBackend
from motionai.domain import GenerationRequest
from motionai.services import verify_reproducibility


def main() -> None:
    backend = MoMaskBackend()
    try:
        backend.load()
        result = verify_reproducibility(
            backend,
            GenerationRequest(
                prompt="A person walks forward and waves with the right hand.",
                duration_seconds=6.0,
                seed=42,
            ),
        )
        print(f"reproducible={result.reproducible}")
        print(f"first_sha256={result.first_sha256}")
        print(f"second_sha256={result.second_sha256}")
        print(f"maximum_absolute_difference={result.maximum_absolute_difference}")
        if not result.reproducible:
            raise SystemExit(1)
    finally:
        backend.unload()


if __name__ == "__main__":
    main()

