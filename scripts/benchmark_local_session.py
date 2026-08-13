"""Measure cold model loading and repeated warm local generations."""

from __future__ import annotations

import json
from pathlib import Path
import time

from motionai.config import load_config
from motionai.services import LocalMotionSession


def main() -> None:
    session = LocalMotionSession(load_config())
    try:
        started = time.perf_counter()
        session.load()
        cold_load_seconds = time.perf_counter() - started

        runs: list[dict[str, float | str]] = []
        for seed in (42, 43):
            started = time.perf_counter()
            result = session.generate(
                "A person takes two steps forward.",
                duration_seconds=0.4,
                seed=seed,
            )
            total_seconds = time.perf_counter() - started
            runs.append(
                {
                    "seed": str(seed),
                    "total_seconds": total_seconds,
                    "model_load_check_seconds": result.load_seconds,
                    "generation_seconds": result.generation_seconds,
                    "render_seconds": result.render_seconds,
                }
            )
        report = {
            "cold_load_seconds": cold_load_seconds,
            "backend_remained_loaded": session.is_loaded,
            "runs": runs,
        }
        output = Path("outputs/local-session-benchmark.json")
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"report={output.resolve()}")
    finally:
        session.close()


if __name__ == "__main__":
    main()

