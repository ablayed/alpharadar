"""Protocol integrity, candidate-budget, and holdout guards for P5 training/evaluation."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ..validation.holdout import HoldoutLocked, load_locked

ROOT = Path(".")
P5 = Path("artifacts/p5")
REGISTRY = P5 / "experiment_registry_v1.jsonl"
PROTOCOLS = {"A": P5 / "track_a_protocol_v1.json", "B": P5 / "track_b_protocol_v1.json",
             "holdout": P5 / "holdout_final_protocol_v1.json"}


class ProtocolGuardError(RuntimeError):
    """A registered protocol is missing, altered, or over budget."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry_entries(path: Path = REGISTRY) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _latest_protocol(track: str, registry: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = {"PROTOCOL_REGISTRATION", "PROTOCOL_AMENDMENT"}
    found = [e for e in registry if e.get("status") in statuses and e.get("config", {}).get("track") == track]
    if not found:
        raise ProtocolGuardError(f"no registered protocol for Track {track}")
    return found[-1]


def require_protocol(track: str, *, repo: Path = ROOT) -> dict[str, Any]:
    """Verify the current on-disk protocol matches the latest registered SHA-256."""
    if track not in PROTOCOLS:
        raise ValueError(f"unknown P5 track: {track}")
    reg_path = repo / REGISTRY
    protocol_path = repo / PROTOCOLS[track]
    if not protocol_path.exists():
        raise ProtocolGuardError(f"missing protocol file: {protocol_path}")
    entry = _latest_protocol(track, registry_entries(reg_path))
    expected = entry["config"].get("protocol_sha256")
    actual = sha256(protocol_path)
    if not expected or actual != expected:
        raise ProtocolGuardError(f"Track {track} protocol hash mismatch: expected {expected}, got {actual}")
    return cast(dict[str, Any], json.loads(protocol_path.read_text("utf-8")))


def register_candidate(track: str, candidate_id: str, *, repo: Path = ROOT,
                       config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a candidate registration or refuse a family larger than its active protocol budget."""
    protocol = require_protocol(track, repo=repo)
    registry_path = repo / REGISTRY
    entries = registry_entries(registry_path)
    prior = [e for e in entries if e.get("status") == "CANDIDATE_REGISTRATION"
             and e.get("config", {}).get("track") == track]
    if any(e.get("config", {}).get("candidate_id") == candidate_id for e in prior):
        return next(e for e in prior if e.get("config", {}).get("candidate_id") == candidate_id)
    count = len(prior)
    family = protocol.get("model", protocol)
    budget = int(family["candidate_budget"])
    cap = int(family.get("candidate_absolute_cap", protocol.get("candidate_absolute_cap", budget)))
    if count >= budget:
        raise ProtocolGuardError(
            f"Track {track} candidate budget exhausted ({budget}); amend and register the protocol first")
    if count >= cap:
        raise ProtocolGuardError(f"Track {track} absolute candidate cap exhausted ({cap})")
    entry = {"status": "CANDIDATE_REGISTRATION", "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "config": {"track": track, "candidate_id": candidate_id, **(config or {})},
             "protocol_sha256": sha256(repo / PROTOCOLS[track])}
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def tb3_degeneracy(predictions: Any, leaf_counts: list[int], *, threshold: float = 1e-4) -> bool:
    """True means the candidate is degenerate under the Track B registered rule."""
    import numpy as np

    values = np.asarray(predictions, dtype=float)
    return bool(values.size == 0 or float(np.std(values)) < threshold
                or (leaf_counts and all(int(count) < 2 for count in leaf_counts)))


def open_p5_holdout(*, command: str, user_approved: bool, reason: str,
                    manifest_path: Path = P5 / "holdout_model_manifest_v1.json",
                    holdout_path: Path = Path("data/research/labels/labels_v1_holdout_locked.parquet"),
                    now: datetime | None = None) -> dict[str, Any]:
    """Guard the single later final-evaluation opening and then reuse the P4a access logger."""
    if command != "p5-final-evaluate" or not user_approved:
        raise HoldoutLocked("P5 holdout may open only from p5-final-evaluate after explicit user approval")
    if not manifest_path.exists():
        raise HoldoutLocked("holdout_model_manifest_v1.json is required before opening")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    opened_at = now or datetime.now(UTC)
    created = datetime.fromisoformat(str(manifest.get("created_utc", "")).replace("Z", "+00:00"))
    if created.tzinfo is None or created >= opened_at:
        raise HoldoutLocked("model manifest must predate holdout opening")
    hashes = manifest.get("sha256", {})
    if not hashes:
        raise HoldoutLocked("model manifest has no artifact hashes")
    for name, expected in hashes.items():
        path = Path(name)
        if not path.exists() or sha256(path) != expected:
            raise HoldoutLocked(f"model manifest hash mismatch: {name}")
    if not reason.strip():
        raise HoldoutLocked("holdout opening requires a reason")
    return load_locked(holdout_path, open_holdout=True, reason=reason)


def verify_all_registered_protocols(repo: Path = ROOT) -> dict[str, str]:
    """Verify all three immutable P5.0 registrations."""
    results: dict[str, str] = {}
    for track in PROTOCOLS:
        entry = _latest_protocol(track, registry_entries(repo / REGISTRY))
        protocol_path = repo / PROTOCOLS[track]
        if not protocol_path.exists() or sha256(protocol_path) != entry["config"].get("protocol_sha256"):
            raise ProtocolGuardError(f"protocol integrity check failed for {track}")
        results[track] = sha256(protocol_path)
    return results


__all__ = ["ProtocolGuardError", "require_protocol", "register_candidate", "tb3_degeneracy",
           "open_p5_holdout", "verify_all_registered_protocols"]
