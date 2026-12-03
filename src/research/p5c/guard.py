"""Durable one-time holdout-opening guard (P5C-1c hardening; never activated on live data in P5C-1).

Order of a real opening: pre-claim checks (metadata only, repeated by the launcher right before it
writes the authorisation record) -> authorisation validation (exactly one record, bound to this
process run) -> exclusive persistent claim file -> fsync'd registry reservation -> ``OpeningClaim``,
the sole key to HOLDOUT-mode data access.

Failure classification (``OpeningError.classification``):
  PRE_CLAIM   - ``OpeningRefused``: nothing durable was created for this attempt; the holdout is intact.
  POST_CLAIM  - ``ClaimConsumed``: the claim file exists; the holdout is potentially opened and is
                never retried automatically.
Raw errors raised by a pre-claim check (KeyError, PermissionError, JSONDecodeError, OSError,
FileExistsError, ...) are wrapped in ``OpeningRefused``.

Production entry points (``opening.open_holdout`` / the launcher) accept no override argument. A
non-production ``Context`` is refused unless ``pytest`` is loaded (``assert_context``).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..p5b import protocol as P
from . import constants as K
from .context import Context

BINARY = getattr(os, "O_BINARY", 0)      # Windows: without it os.write translates LF to CRLF
TOKEN_RE = re.compile(r"[0-9a-f]{64}")
NONCE_RE = re.compile(r"[0-9a-f]{32}")


class OpeningError(RuntimeError):
    classification = "UNKNOWN"


class OpeningRefused(OpeningError):
    """A precondition failed; no claim was created (PRE_CLAIM)."""

    classification = "PRE_CLAIM"


class ClaimConsumed(OpeningError):
    """The claim file exists but the opening did not complete (POST_CLAIM); never retried."""

    classification = "POST_CLAIM"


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
    """Manifest exists, parses, and every listed file hash matches."""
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
    fd = os.open(registry, os.O_WRONLY | os.O_APPEND | os.O_CREAT | BINARY, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def _freeze_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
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


def authoritative_freeze(registry: Path = K.REGISTRY) -> dict[str, Any] | None:
    """Latest registered freeze whose manifest is not marked superseded (None if none registered).

    The registry holds the manifest hash; the manifest never contains the registry hash, so there is
    no circular dependency."""
    return _freeze_from_rows(P.registry_rows(registry))


# ----------------------------------------------------------------------------------- context rules
def is_production(ctx: Context) -> bool:
    return bool(ctx.root == Path(".") and ctx.registry == K.REGISTRY and ctx.claim_path == K.CLAIM_PATH
                and ctx.out_dir == K.HOLDOUT_OUT and ctx.labels_locked == K.LABELS_LOCKED
                and ctx.hourly_manifest == K.HOURLY_MANIFEST and ctx.identity_record == K.IDENTITY_RECORD
                and ctx.amendment_path == K.SPEC_AMENDMENT_PATH and ctx.spec_path is None
                and ctx.manifest_path is None and ctx.enforce_repo_cwd
                and ctx.environment_check is default_environment_check
                and ctx.readiness is not None and getattr(ctx.readiness, "__name__", "") == "run_checks")


def assert_context(ctx: Context) -> None:
    """Production path: no override of the environment check, readiness, claim path or any input path."""
    if is_production(ctx):
        return
    if "pytest" not in sys.modules:
        raise OpeningRefused("a non-production opening context is refused outside the test harness")


# ------------------------------------------------------------------------------------ pre-claim
def _auth_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("status") == "HOLDOUT_AUTHORISATION"]


def _preclaim(ctx: Context, now: str, expected_auth: int, readiness_fatal: bool) -> dict[str, Any]:
    rows = P.registry_rows(ctx.registry)
    freeze = _freeze_from_rows(rows)
    manifest_path, spec_path = ctx.manifest_path, ctx.spec_path
    if manifest_path is None:
        if freeze is None:
            raise OpeningRefused("no registered freeze; the authoritative manifest cannot be resolved")
        manifest_path = ctx.root / freeze["manifest_path"]
        spec_path = spec_path or ctx.root / freeze["spec_path"]
    elif freeze is not None and (not manifest_path.exists() or _sha(manifest_path) != freeze["manifest_sha256"]):
        raise OpeningRefused("the supplied manifest is not the authoritative (registered, non-superseded) one")
    spec_path = spec_path or ctx.root / K.SPEC_PATH
    manifest = verify_manifest(manifest_path, ctx.root)                  # manifest + every dependency hash
    if not spec_path.exists():
        raise OpeningRefused("evaluation spec is missing")
    ctx.environment_check(manifest)                                      # environment contracts
    if not manifest["created_utc"] < now:
        raise OpeningRefused("manifest was not created before the attempted opening")
    if registry_flags(rows)["opening_record"]:
        raise OpeningRefused("registry already holds a holdout-opening record")
    if ctx.claim_path.exists():
        raise OpeningRefused("a durable opening claim already exists; potentially opened, no retry")
    manifest_sha, spec_sha = _sha(manifest_path), _sha(spec_path)
    if freeze is not None and freeze.get("spec_sha256") != spec_sha:
        raise OpeningRefused("the evaluation spec differs from the registered freeze")
    n_auth = len(_auth_rows(rows))
    if n_auth != expected_auth:
        raise OpeningRefused(f"the registry holds {n_auth} HOLDOUT_AUTHORISATION records; exactly "
                             f"{expected_auth} is required at this stage (a later record can never shadow another)")
    spec = json.loads(spec_path.read_text("utf-8"))
    if ctx.readiness is None:
        raise OpeningRefused("the metadata readiness hook is mandatory")
    checks = ctx.readiness(ctx)
    failed = [c["name"] for c in checks if c.get("status") != "PASS"]
    if failed and readiness_fatal:
        raise OpeningRefused("pre-claim readiness failed: " + ", ".join(failed))
    return {"rows": rows, "freeze": freeze, "manifest": manifest, "manifest_path": manifest_path,
            "spec_path": spec_path, "spec": spec, "manifest_sha256": manifest_sha, "spec_sha256": spec_sha,
            "checks": checks, "failed_checks": failed, "now": now}


def preclaim_checks(ctx: Context, *, now: str | None = None, expected_auth_records: int = 0,
                    readiness_fatal: bool = True) -> dict[str, Any]:
    """Every check that needs no authorisation record. Raw errors become ``OpeningRefused`` (PRE_CLAIM)."""
    assert_context(ctx)
    now = now or K.utc_now()
    try:
        return _preclaim(ctx, now, expected_auth_records, readiness_fatal)
    except OpeningError:
        raise
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        raise OpeningRefused(f"{type(exc).__name__} in a pre-claim check: {str(exc)[:200]}") from exc


# ----------------------------------------------------------------------------------- authorisation
def append_authorisation(ctx: Context, *, token: str, run_nonce: str, now: str, manifest_sha256: str,
                         spec_sha256: str, window: dict[str, Any], risk_text: str) -> None:
    """Append the single HOLDOUT_AUTHORISATION record (hash of the token only; never the token)."""
    assert_context(ctx)
    if not (isinstance(token, str) and TOKEN_RE.fullmatch(token) and NONCE_RE.fullmatch(run_nonce)):
        raise OpeningRefused("authorisation token or run nonce has the wrong format")
    append_durable({"run_id": "p5c2-holdout-authorisation", "status": "HOLDOUT_AUTHORISATION", "track": "P5C",
                    "timestamp_utc": now,
                    "config": {"token_sha256": token_hash(token), "manifest_sha256": manifest_sha256,
                               "spec_sha256": spec_sha256, "window_start": window["start"],
                               "window_end": window["end"], "authorised_utc": now, "run_nonce": run_nonce,
                               "process_id": os.getpid(),
                               "accepted_risk_text_sha256": hashlib.sha256(risk_text.encode("utf-8")).hexdigest(),
                               "accepted_risk_text": risk_text,
                               "confirmation": "typed local acknowledgement (not a cryptographic identity)"}},
                   ctx.registry)


def _validate_authorisation(info: dict[str, Any], token: str, requested: dict[str, Any], run_nonce: str,
                            now: str) -> None:
    if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
        raise OpeningRefused("authorisation token must be exactly 64 lowercase hexadecimal characters")
    if not isinstance(run_nonce, str) or not NONCE_RE.fullmatch(run_nonce):
        raise OpeningRefused("run nonce has the wrong format")
    record = _auth_rows(info["rows"])[0].get("config")
    if not isinstance(record, dict):
        raise OpeningRefused("the authorisation record is malformed")
    window = info["spec"]["windows"]["holdout"]
    if record.get("manifest_sha256") != info["manifest_sha256"] or record.get("spec_sha256") != info["spec_sha256"]:
        raise OpeningRefused("authorisation does not match the manifest and spec hashes")
    if (record.get("window_start"), record.get("window_end")) != (window["start"], window["end"]):
        raise OpeningRefused("authorisation window differs from the frozen specification")
    authorised = str(record.get("authorised_utc", ""))
    if not authorised > info["manifest"]["created_utc"]:
        raise OpeningRefused("authorisation predates the manifest")
    if authorised > now:
        raise OpeningRefused("authorisation is dated after the opening attempt")
    if not hmac.compare_digest(str(record.get("run_nonce", "")), run_nonce) or record.get("process_id") != os.getpid():
        raise OpeningRefused("the authorisation record was not written by this process run")
    if not hmac.compare_digest(token_hash(token), str(record.get("token_sha256", ""))):
        raise OpeningRefused("authorisation token does not match the recorded hash")
    if requested != window:
        raise OpeningRefused("requested evaluation dates differ from the frozen specification")


def open_core(ctx: Context, token: str, requested: dict[str, Any], run_nonce: str, *,
              now: str | None = None) -> OpeningClaim:
    """Pre-claim checks (all repeated here), authorisation validation, then the durable claim."""
    now = now or K.utc_now()
    info = preclaim_checks(ctx, now=now, expected_auth_records=1)
    try:
        _validate_authorisation(info, token, requested, run_nonce, now)
    except OpeningError:
        raise
    except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
        raise OpeningRefused(f"{type(exc).__name__} while validating the authorisation record") from exc
    manifest_sha, spec_sha = info["manifest_sha256"], info["spec_sha256"]
    claim_id = hashlib.sha256(f"{manifest_sha}:{spec_sha}:{now}".encode()).hexdigest()[:24]
    body = (json.dumps({"claim_id": claim_id, "manifest_sha256": manifest_sha, "spec_sha256": spec_sha,
                        "claimed_utc": now, "state": "RESERVED_POTENTIALLY_OPENED"},
                       sort_keys=True) + "\n").encode("utf-8")
    try:
        ctx.claim_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(ctx.claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | BINARY, 0o644)
    except FileExistsError as exc:
        raise OpeningRefused("opening claim already exists (concurrent or earlier attempt)") from exc
    except OSError as exc:                                    # no claim file was created
        raise OpeningRefused(f"{type(exc).__name__} while creating the claim location") from exc
    # ---- from here the claim file exists: every failure is POST_CLAIM and never retried
    try:
        try:
            os.write(fd, body)
            os.fsync(fd)
        finally:
            os.close(fd)
        append_durable({"run_id": "p5c2-holdout-opening", "status": "HOLDOUT_OPENING_RESERVED",
                        "timestamp_utc": now, "claim_id": claim_id, "manifest_sha256": manifest_sha,
                        "spec_sha256": spec_sha}, ctx.registry)
    except Exception as exc:
        raise ClaimConsumed(f"{type(exc).__name__} after the claim file was created; the holdout is "
                            "potentially opened and is never retried automatically") from exc
    return OpeningClaim(claim_id, manifest_sha, spec_sha, now)
