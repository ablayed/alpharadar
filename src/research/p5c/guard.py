"""Durable one-time holdout-opening guard (implemented in P5C-1, never activated on live data).

Order of a real opening: verify preconditions 1-9 (metadata only) -> create an exclusive,
persistent claim file -> append and fsync the registry reservation -> only then return an
``OpeningClaim``, which is the sole key to HOLDOUT-mode data access. An interrupted attempt leaves
the claim file in place and is never retried automatically.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..p5b import protocol as P
from . import constants as K


class OpeningRefused(RuntimeError):
    """A precondition failed; no claim was created."""


@dataclass(frozen=True)
class OpeningClaim:
    claim_id: str
    manifest_sha256: str
    spec_sha256: str
    claimed_utc: str


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(manifest_path: Path, root: Path = Path(".")) -> dict[str, Any]:
    """Preconditions 1-2: manifest exists, parses, every listed file hash matches, environment matches."""
    if not manifest_path.exists():
        raise OpeningRefused("final manifest is missing")
    try:
        manifest: dict[str, Any] = json.loads(manifest_path.read_text("utf-8"))
        files = manifest["files"]
        manifest["created_utc"]
    except (ValueError, KeyError) as exc:
        raise OpeningRefused(f"final manifest is invalid: {exc}") from exc
    for rel, entry in files.items():
        target = root / rel
        if not target.exists() or _sha(target) != entry["sha256"]:
            raise OpeningRefused(f"hash mismatch for {rel}")
    return manifest


def default_environment_check(manifest: dict[str, Any]) -> None:
    recorded = manifest.get("environment", {})
    actual = P.verify_locked_environment()
    for key, value in recorded.items():
        if key in actual and actual[key] != value:
            raise OpeningRefused(f"environment contract mismatch for {key}: {actual[key]} != {value}")


def registry_flags(rows: list[dict[str, Any]]) -> dict[str, bool]:
    return {"opening_record": any(str(r.get("status", "")).startswith("HOLDOUT_OPENING") for r in rows)}


def append_durable(entry: dict[str, Any], registry: Path) -> None:
    line = (json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(registry, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def authoritative_freeze(registry: Path = K.REGISTRY) -> dict[str, Any] | None:
    """Latest registered freeze whose manifest is not marked superseded (None if none registered).

    The registry holds the manifest hash; the manifest never contains the registry hash, so there is
    no circular dependency."""
    rows = P.registry_rows(registry)
    regs = [r["config"] for r in rows if r.get("status") == "P5C_FREEZE_REGISTRATION"]
    superseded = {r["config"]["superseded_manifest_sha256"] for r in rows
                  if r.get("status") == "P5C_FREEZE_SUPERSEDED"}
    if not regs:
        return None
    live = [c for c in regs if c["manifest_sha256"] not in superseded]
    if not live:
        raise OpeningRefused("every registered freeze is marked superseded")
    out: dict[str, Any] = live[-1]
    return out


def open_holdout(token: str, requested: dict[str, Any], *, now: str | None = None,
                 registry: Path = K.REGISTRY, claim_path: Path = K.CLAIM_PATH,
                 manifest_path: Path | None = None, spec_path: Path | None = None,
                 root: Path = Path("."), metadata_readiness: Callable[[], tuple[bool, str]] | None = None,
                 environment_check: Callable[[dict[str, Any]], None] = default_environment_check
                 ) -> OpeningClaim:
    now = now or K.utc_now()
    freeze = authoritative_freeze(registry)
    if manifest_path is None:
        if freeze is None:
            raise OpeningRefused("no registered freeze; the authoritative manifest cannot be resolved")
        manifest_path = root / freeze["manifest_path"]
        spec_path = spec_path or root / freeze["spec_path"]
    elif freeze is not None and (not manifest_path.exists() or _sha(manifest_path) != freeze["manifest_sha256"]):
        raise OpeningRefused("the supplied manifest is not the authoritative (registered, non-superseded) one")
    spec_path = spec_path or K.SPEC_PATH
    manifest = verify_manifest(manifest_path, root)                      # 1, 2
    if not spec_path.exists():
        raise OpeningRefused("evaluation spec is missing")
    environment_check(manifest)                                          # 2 (environment contracts)
    if not manifest["created_utc"] < now:                                # 3
        raise OpeningRefused("manifest was not created before the attempted opening")
    rows = P.registry_rows(registry)
    if registry_flags(rows)["opening_record"]:                           # 4
        raise OpeningRefused("registry already holds a holdout-opening record")
    if claim_path.exists():                                              # 5
        raise OpeningRefused("a durable opening claim already exists; potentially opened, no retry")
    manifest_sha, spec_sha = _sha(manifest_path), _sha(spec_path)
    auth = [r for r in rows if r.get("status") == "HOLDOUT_AUTHORISATION"]
    if not auth:                                                         # 6
        raise OpeningRefused("no HOLDOUT_AUTHORISATION record in the registry")
    record = auth[-1]["config"] if "config" in auth[-1] else auth[-1]
    if record.get("manifest_sha256") != manifest_sha or record.get("spec_sha256") != spec_sha:
        raise OpeningRefused("authorisation does not match the manifest and spec hashes")
    if not str(record.get("authorised_utc", "")) > manifest["created_utc"]:
        raise OpeningRefused("authorisation predates the manifest")
    if not isinstance(token, str) or not token:                          # 7
        raise OpeningRefused("authorisation token missing")
    if not hmac.compare_digest(token_hash(token), str(record.get("token_sha256", ""))):
        raise OpeningRefused("authorisation token does not match the recorded hash")
    spec = json.loads(spec_path.read_text("utf-8"))                      # 8
    if requested != spec["windows"]["holdout"]:
        raise OpeningRefused("requested evaluation dates differ from the frozen specification")
    if metadata_readiness is not None:                                   # 9 (metadata-only part)
        ok, why = metadata_readiness()
        if not ok:
            raise OpeningRefused(f"data-readiness gate failed: {why}")
    # ---- durable claim: exclusive create, then fsync'd registry reservation, then permit reads
    claim_id = hashlib.sha256(f"{manifest_sha}:{spec_sha}:{now}".encode()).hexdigest()[:24]
    body = (json.dumps({"claim_id": claim_id, "manifest_sha256": manifest_sha, "spec_sha256": spec_sha,
                        "claimed_utc": now, "state": "RESERVED_POTENTIALLY_OPENED"},
                       sort_keys=True) + "\n").encode("utf-8")
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise OpeningRefused("opening claim already exists (concurrent or earlier attempt)") from exc
    try:
        os.write(fd, body)
        os.fsync(fd)
    finally:
        os.close(fd)
    append_durable({"run_id": "p5c2-holdout-opening", "status": "HOLDOUT_OPENING_RESERVED",
                    "timestamp_utc": now, "claim_id": claim_id, "manifest_sha256": manifest_sha,
                    "spec_sha256": spec_sha}, registry)
    return OpeningClaim(claim_id, manifest_sha, spec_sha, now)
