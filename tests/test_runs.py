from datetime import datetime

from motionai.storage import create_run_directory


def test_creates_unique_descriptive_run_directory(tmp_path) -> None:  # type: ignore[no-untyped-def]
    run = create_run_directory(
        tmp_path,
        "A person walks forward!",
        now=datetime(2026, 8, 12, 21, 30, 0),
    )

    assert run.path.is_dir()
    assert run.run_id.startswith("20260812-213000-a-person-walks-forward-")
