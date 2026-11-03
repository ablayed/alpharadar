"""Append-only experiment registry (``experiment_registry.jsonl``).

Every configuration is counted, failed ones included; P5 inherits the count for its deflated
statistics. An entry is identified by ``run_id`` = hash(configuration + metrics hash); an identical
re-run is not appended twice, a changed result is.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_sha(repo: Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                             check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True, check=True).stdout.strip()
        return out.stdout.strip() + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"


def run_id(config: dict[str, Any], metrics_sha256: str) -> str:
    body = json.dumps({"config": config, "metrics": metrics_sha256}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path: Path, entries: list[dict[str, Any]]) -> int:
    """Append entries whose ``run_id`` is new; returns how many were written."""
    existing = {e["run_id"] for e in read(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            if entry["run_id"] in existing:
                continue
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            existing.add(entry["run_id"])
            written += 1
    return written


def entry(
    config: dict[str, Any], *, metrics_sha256: str, versions: dict[str, Any], seeds: dict[str, Any],
    status: str = "COMPLETED", sha: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id(config, metrics_sha256), "git_sha": sha or git_sha(), "status": status,
        "versions": versions, "config": config, "seeds": seeds, "metrics_sha256": metrics_sha256,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
