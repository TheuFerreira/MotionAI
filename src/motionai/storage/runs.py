"""Creation and naming of isolated generation run directories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from uuid import uuid4


def _prompt_slug(prompt: str, limit: int = 32) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")
    return (slug[:limit].rstrip("-") or "motion")


@dataclass(frozen=True)
class RunDirectory:
    run_id: str
    path: Path


def create_run_directory(root: Path, prompt: str, now: datetime | None = None) -> RunDirectory:
    """Create a unique run directory below the configured output root."""
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    run_id = f"{timestamp}-{_prompt_slug(prompt)}-{uuid4().hex[:8]}"
    path = root / run_id
    path.mkdir(parents=True, exist_ok=False)
    return RunDirectory(run_id=run_id, path=path)

