"""P5B frozen-protocol checks, append-only registry helpers and the six-candidate budget."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRACK_B = Path("artifacts/p5/track_b_protocol_v1.json")
HOLDOUT_PROTOCOL = Path("artifacts/p5/holdout_final_protocol_v1.json")
TRACK_A = Path("artifacts/p5/track_a_protocol_v1.json")
REGISTRY = Path("artifacts/p5/experiment_registry_v1.jsonl")
OUT = Path("artifacts/p5b")

EXPECTED_TRACK_B = "376bc4ef7305a169803ba7a840857317f3c0cff34f17dc091d817e90c840d0a6"
EXPECTED_HOLDOUT = "2db3f3b9103d447126cbbd3d84e08341f15f8ea090c5447ef7a8f722eb70fafa"
EXPECTED_TRACK_A = "ae1d29d63fe63f5b65c8be13fe3f83329598ce999234b71d082e23f31e407949"

CANDIDATES = ("TB1", "TB2", "TB3", "TB4", "TB5", "TB6")
CANDIDATE_BUDGET = 6
CANDIDATE_RUN_PREFIX = "p5b-candidate-"
SEEDS = {"bootstrap": 20260303, "random": 20260402}
# Frozen simulator inputs reused unchanged (hash-checked against the P5A economic check).
SIMULATOR_SOURCES = ("src/research/economics/sim.py", "src/research/economics/v11.py",
                     "src/research/economics/v12.py", "src/research/economics/v12_r1.py",
                     "src/research/economics/market.py", "src/research/economics/policies.py")
LOCK_FILE = Path("requirements-research.lock.txt")
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
            "scikit_learn": "scikit-learn", "lightgbm": "lightgbm", "scipy": "scipy"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    """Deterministic LF-terminated JSON used for every P5B JSON artifact."""
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def verify_protocols() -> dict[str, str]:
    """Fail closed when any frozen protocol differs from its registered SHA-256."""
    actual = {str(TRACK_B): sha256_file(TRACK_B), str(HOLDOUT_PROTOCOL): sha256_file(HOLDOUT_PROTOCOL),
              str(TRACK_A): sha256_file(TRACK_A)}
    expected = {str(TRACK_B): EXPECTED_TRACK_B, str(HOLDOUT_PROTOCOL): EXPECTED_HOLDOUT,
                str(TRACK_A): EXPECTED_TRACK_A}
    for name, value in expected.items():
        if actual[name] != value:
            raise RuntimeError(f"frozen protocol changed: {name}: {actual[name]} != {value}")
    return actual


def environment() -> dict[str, str]:
    """Installed research packages (checked against the lock) plus mypy/ruff recorded separately."""
    out = {key: importlib.metadata.version(dist) for key, dist in PACKAGES.items()}
    for tool in ("mypy", "ruff", "pytest"):
        try:
            out[tool] = importlib.metadata.version(tool)
        except importlib.metadata.PackageNotFoundError:
            out[tool] = "NOT_INSTALLED"
    out["python_executable"] = sys.executable
    out["python"] = sys.version.split()[0]
    return out


def verify_locked_environment() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in LOCK_FILE.read_text("utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#") and "==" in value:
            name, version = value.split("==", 1)
            pins[name.lower().replace("_", "-")] = version
    installed = environment()
    bad = {dist: (installed[key], pins.get(dist)) for key, dist in PACKAGES.items()
           if pins.get(dist) != installed[key]}
    if bad:
        raise RuntimeError(f"research dependency lock mismatch: {bad}")
    if ".venv" not in installed["python_executable"].replace("\\", "/"):
        raise RuntimeError("P5B must run through .venv/Scripts/python.exe")
    return installed


# --------------------------------------------------------------------------- registry
def registry_rows(path: Path = REGISTRY) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def append_registry(entry: dict[str, Any], path: Path = REGISTRY) -> None:
    """Append one JSON line. The existing bytes are never rewritten (checked after the write)."""
    before = path.read_bytes() if path.exists() else b""
    line = (json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as handle:
        handle.write(line)
    after = path.read_bytes()
    if not after.startswith(before) or after[len(before):] != line:
        raise RuntimeError("experiment registry is append-only; the existing content changed")


def enforce_candidate_budget(candidate_id: str, path: Path = REGISTRY) -> None:
    """Refuse a seventh (or any unregistered-name) Track B candidate."""
    if candidate_id not in CANDIDATES:
        raise RuntimeError(f"{candidate_id} is not a registered Track B candidate; the budget is "
                           f"{CANDIDATE_BUDGET} (TB1-TB6)")
    registered = {str(row.get("candidate_id")) for row in registry_rows(path)
                  if row.get("status") == "RUN_STARTED"
                  and str(row.get("run_id", "")).startswith(CANDIDATE_RUN_PREFIX)}
    if candidate_id not in registered and len(registered) >= CANDIDATE_BUDGET:
        raise RuntimeError(f"Track B candidate budget is {CANDIDATE_BUDGET}; refusing {candidate_id}")


def frozen_input_hashes() -> dict[str, str]:
    """Expected hashes of the frozen P5A inputs, read from the P5A registry entries."""
    started = [r for r in registry_rows() if str(r.get("run_id", "")).startswith("p5a-candidate-")
               and r.get("status") == "RUN_STARTED"]
    if not started:
        raise RuntimeError("P5A candidate registration is missing from the registry")
    return {str(k): str(v) for k, v in started[0]["input_sha256"].items()}


def frozen_simulator_hashes() -> dict[str, str]:
    for row in registry_rows():
        if row.get("run_id") == "p5a-economic-check-v2" and row.get("status") == "RUN_STARTED":
            return {str(k): str(v) for k, v in row["config"]["simulator_source_sha256"].items()}
    raise RuntimeError("P5A economic-check registration is missing from the registry")
