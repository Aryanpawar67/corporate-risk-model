"""Append-only record of training runs: config, seed, data hash and metrics."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


def save_run(step: str, config: dict, data_hash: str, metrics: dict, runs_dir: Path = Path("runs")) -> Path:
    now = datetime.now(UTC)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{now:%Y%m%dT%H%M%S%f}_{step}.json"
    record = {"step": step, "time": now.isoformat(), "config": config, "data_sha256": data_hash, "metrics": metrics}
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path
