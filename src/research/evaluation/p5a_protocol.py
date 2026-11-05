"""P5A amendment registration and integrity helpers."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(".")
REGISTRY = ROOT / "artifacts/p5/experiment_registry_v1.jsonl"
OUT = ROOT / "artifacts/p5a"
TRACK_A = ROOT / "artifacts/p5/track_a_protocol_v1.json"
EXPECTED_TRACK_A = "ae1d29d63fe63f5b65c8be13fe3f83329598ce999234b71d082e23f31e407949"
SOURCES = {
    "artifacts/p4a/p5_gate_v1.json": "d2892be483eb0f0e1f334b11d2d752c2215e1ad0af23fa903e325e7aafaac18f",
    "artifacts/p4b/p5_gate_v1.1.json": "67c7aa1f1612b9ae5eced626636bb2b338026dc492440bce6437321b0496f174",
    "artifacts/p5/track_a_protocol_v1.json": EXPECTED_TRACK_A,
}

DECISIONS: dict[str, Any] = {
    "A1": {
        "development_familywise_alpha": 0.05,
        "sidedness": "one-sided",
        "reason": "The registered p5_gate_v1.1 defines Holm alpha but not component sidedness.",
        "v1_sidedness": "two-sided by inference from the 1.96 SE interval and two-sided critical value; the new one-sided rule is more lenient than v1.",
        "holdout_track_a_alpha_unchanged": 0.025,
    },
    "C1": "Logistic candidates C=.01 and C=1 use sklearn LogisticRegression, lbfgs, multinomial three-class behavior, L2, max_iter=5000; complete-case rows only and standardization on complete-case train rows only; no imputation.",
    "C2": "Controlled comparisons pair on candidate-scoreable rows; common per-date k at registered coverage; natural comparisons retain actual score availability and count missing scores as abstentions against the full eligible universe; logistic selection requires at least 90% primary-cell complete-case coverage; report common-population sensitivity.",
    "C3": "Economic forecast rows cover every date in each fold test calendar including purge-tail dates; they are excluded from statistical evaluation.",
    "C4": {
        "bootstrap": {"evaluation": "evaluation_v1.1", "block_days": 28, "replicates": 1000, "seed": 20260101},
        "component_p": "z=lift/bootstrap_SE; p=scipy.stats.norm.sf(z); zero or non-finite SE gives p=1 with diagnostic",
        "joint": "max(p_controlled,p_natural)",
        "multiplicity": "Holm over 18 primary-cell candidates at one-sided development alpha .05",
        "intervals": "95% bootstrap-SE intervals are descriptive, not the development gate",
    },
    "C5": {
        "outer_replicates": 1000,
        "generator": "Two symmetric independent noisy copies of one underlying B3 score process; noise SD equals 1.0 times underlying B3 score SD.",
        "thresholds": "Selector-specific thresholds are fitted on independently perturbed selection-partition scores, without outcomes, then frozen for test.",
        "natural": "Keep the historical calendar, eligible population, outcomes and target coverage; do not force equal realized coverage.",
    },
    "C6": {
        "outer_replicates": 1000,
        "seed": 20260202,
        "family": "One shared synthetic B3 comparator and 18 independently noise-perturbed candidates per replicate; preserve shared dates, outcomes, eligible populations and dependencies; calculate component p, p_joint=max, and Holm over 18 at .05.",
        "familywise_interval": "Two-sided 95% Clopper-Pearson exact binomial interval on k/1000; PASS iff lower bound <= .05.",
        "report": "observed rate, rejected replicate count, both interval bounds; conservative rates below .05 are acceptable.",
    },
    "D1": {
        "volume_change": "log(mean_recent / mean_trailing90), with trailing90 inclusive of recent period, for 7d and 28d.",
        "relative_volume": "log(trailing30_mean_volume / same_date_eligible_median_trailing30_mean_volume).",
        "trade_count_change": "log(sum_last28 / sum_previous28).",
        "invalid_ratio": "If either operand is non-positive, missing or non-finite, emit NaN; never infinity or imputation.",
        "daily_prices": "Use existing as-of panel.Reference shared by labels_v1 and B3; do not build a parallel daily-bar path.",
        "regression": "r28, r90 and z28 match B3 inputs within atol=1e-12 on identical valid rows.",
        "dispersion": "Cross-sectional sample standard deviation of finite eligible r28, ddof=1.",
        "listing_age": "Elapsed days since symbol first archived candle.",
        "ranks": "Average-tie percentile rank divided by number of finite eligible observations.",
        "remaining": "Use the other approved preflight feature formulas; missing observations remain NaN.",
    },
    "D2": {
        "rule": "Reuse the existing P4a harness integer-k rule wherever defined. For candidate-specific paired populations without a harness rule, k=floor(coverage*n+0.5), applied identically to B3 and candidate on paired rows.",
        "zero": "k=0 contributes no selections; do not force one.",
    },
    "D3": {
        "rule": "Apply registered tie-breaks first; residual exact tie prefers smaller C between logistic candidates, then logistic over LightGBM.",
        "scope": "Deterministic final fallback only; does not override primary lift or registered tie-breaks.",
    },
    "R5": {
        "procedure": "Regenerate B3 with existing P4a/P4b code; reconstruct frozen aggregate metrics; preserve P4a files.",
        "numeric_tolerance": {"atol": 1e-12, "rtol": 1e-10},
        "exact": ["counts", "eligible populations", "fold membership", "categorical classifications"],
        "repeat": "Two reconstructions must produce identical prediction arrays and hashes; do not claim identity with a historical score artifact that does not exist.",
    },
    "economic_check": {
        "simulator": "portfolio_sim_v1.2",
        "successor_coverage": "versioned portfolio_sim_v1.2_r1 successor-data coverage",
        "scope": "Preserve v1.2 code and fee assumptions; record simulator and input dataset hashes; keep economics separate from Track A selection.",
    },
    "environment": {
        "python": ".venv/Scripts/python.exe",
        "versions": {name: importlib.metadata.version(package) for name, package in {
            "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
            "scikit_learn": "scikit-learn", "lightgbm": "lightgbm", "scipy": "scipy",
            "mypy": "mypy",
        }.items()},
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def verify_sources() -> dict[str, str]:
    actual = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in SOURCES}
    for name, expected in SOURCES.items():
        if actual[name] != expected:
            raise RuntimeError(f"frozen source hash changed: {name}: {actual[name]} != {expected}")
    track_hash = hashlib.sha256(TRACK_A.read_bytes()).hexdigest()
    if track_hash != EXPECTED_TRACK_A:
        raise RuntimeError("Track A protocol hash changed")
    return actual


def verify_track_a_protocol() -> str:
    actual = hashlib.sha256(TRACK_A.read_bytes()).hexdigest()
    if actual != EXPECTED_TRACK_A:
        raise RuntimeError(f"Track A protocol changed: {actual} != {EXPECTED_TRACK_A}")
    return actual


def candidate_family() -> list[dict[str, Any]]:
    """Construct the fixed 18 configurations directly from the immutable protocol JSON."""
    verify_track_a_protocol()
    protocol = json.loads(TRACK_A.read_text("utf-8"))
    model = protocol["model"]
    grid = model["lightgbm_grid"]
    fixed = dict(grid["fixed"])
    candidates: list[dict[str, Any]] = []
    for leaves in grid["num_leaves"]:
        for minimum in grid["min_data_in_leaf"]:
            for l2 in grid["lambda_l2"]:
                for calibration in model["calibration"]:
                    config = {"family": "lightgbm", "objective": "multiclass", "num_class": 3,
                              "num_leaves": leaves, "min_data_in_leaf": minimum,
                              "lambda_l2": l2, **fixed, "calibration": calibration}
                    candidates.append({"candidate_id": f"lgb_l{leaves}_m{minimum}_l2{l2}_{calibration}",
                                      "config": config})
    for c in model["logistic_regression"]["C"]:
        config = {"family": "sklearn_logistic", "solver": "lbfgs", "multi_class": "multinomial",
                  "penalty": "l2", "C": c, "max_iter": 5000, "calibration": "raw"}
        candidates.append({"candidate_id": f"logistic_c{c:g}", "config": config})
    if len(candidates) != 18 or len({x["candidate_id"] for x in candidates}) != 18:
        raise RuntimeError("registered Track A candidate family is not exactly 18 unique configurations")
    return candidates


def enforce_candidate_budget(candidate_id: str, *, primary_cell: bool = True) -> None:
    """Refuse candidate 19 before registering any primary-cell result."""
    verify_track_a_protocol()
    if not primary_cell:
        return
    rows = [json.loads(line) for line in REGISTRY.read_text("utf-8").splitlines() if line.strip()]
    registered = {row.get("candidate_id") or row.get("config", {}).get("candidate_id")
                  for row in rows if row.get("status") == "RUN_STARTED"
                  and row.get("run_id", "").startswith("p5a-candidate-")
                  and row.get("primary_cell", True)}
    registered.discard(None)
    if candidate_id not in registered and len(registered) >= 18:
        raise RuntimeError("Track A primary-cell candidate budget is 18; amend protocol before candidate 19")


def environment_versions() -> dict[str, str]:
    packages = {name: importlib.metadata.version(package) for name, package in {
        "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
        "scikit_learn": "scikit-learn", "lightgbm": "lightgbm", "scipy": "scipy",
        "mypy": "mypy",
    }.items()}
    return {"python_executable": sys.executable, **packages}


def verify_locked_environment() -> dict[str, str]:
    """Fail closed if installed research packages differ from the project lock."""
    lock = Path("requirements-research.lock.txt")
    pins: dict[str, str] = {}
    for line in lock.read_text("utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#") and "==" in value:
            name, version = value.split("==", 1)
            pins[name.lower().replace("_", "-")] = version
    installed = environment_versions()
    distribution_names = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
                          "scikit_learn": "scikit-learn", "lightgbm": "lightgbm",
                          "scipy": "scipy"}
    mismatches = {dist: (installed[key], pins.get(dist)) for key, dist in distribution_names.items()
                  if pins.get(dist) != installed[key]}
    if mismatches:
        raise RuntimeError(f"research dependency lock mismatch: {mismatches}")
    return installed


def append_registration() -> dict[str, Any]:
    hashes = verify_sources()
    timestamp = utc_now()
    OUT.mkdir(parents=True, exist_ok=True)
    amendment = {
        "amendment_id": "p5a_statistical_method_amendment_v1",
        "registered_utc": timestamp,
        "development_alpha": {"value": 0.05, "sidedness": "one-sided"},
        "holdout_track_a_alpha": {"value": 0.025, "unchanged": True},
        "why": "p5_gate_v1.1 specifies Holm alpha=.05 but not component sidedness; this pre-training amendment explicitly sets development alpha=.05 one-sided.",
        "original_v1_sidedness": "two-sided by inference from its 95% +/-1.96 bootstrap-SE interval and two-sided critical value; the amendment is more lenient than v1.",
        "source_sha256": hashes,
        "track_a_protocol_sha256": EXPECTED_TRACK_A,
        "decisions": DECISIONS,
        "training_status_at_registration": "NO_P5A_MODEL_RESULTS_EXIST",
    }
    body = canonical_json(amendment)
    target = OUT / "protocol_amendment_v1.json"
    if target.exists() and target.read_bytes() != body:
        raise RuntimeError("protocol_amendment_v1.json already exists with different content")
    with target.open("wb") as handle:
        handle.write(body)
    amendment_hash = sha256_bytes(body)
    clarifications_hash = sha256_bytes(canonical_json(DECISIONS))
    entries = [
        {
            "status": "PROTOCOL_AMENDMENT",
            "run_id": "p5a-statistical-method-amendment-v1",
            "timestamp_utc": timestamp,
            "git_sha": "0041a252be487a0ecc211106b580f369f74e28ed",
            "metrics_sha256": amendment_hash,
            "versions": {"track_a_protocol": "track_a_protocol_v1", "amendment": "v1"},
            "seeds": {"bootstrap": 20260101, "null": 20260202},
            "config": {
                "track": "A",
                "protocol_sha256": EXPECTED_TRACK_A,
                "amendment_file": "artifacts/p5a/protocol_amendment_v1.json",
                "amendment_sha256": amendment_hash,
                "source_sha256": hashes,
                "development_alpha": 0.05,
                "development_sidedness": "one-sided",
                "holdout_alpha": 0.025,
            },
        },
        {
            "status": "PROTOCOL_CLARIFICATION",
            "run_id": "p5a-clarifications-c1-c6-d1-d3-r5-v1",
            "timestamp_utc": timestamp,
            "git_sha": "0041a252be487a0ecc211106b580f369f74e28ed",
            "metrics_sha256": clarifications_hash,
            "versions": {"clarifications": "C1-C6,D1-D3,R5,v1"},
            "seeds": {"bootstrap": 20260101, "null": 20260202},
            "config": {
                "track": "A",
                "protocol_sha256": EXPECTED_TRACK_A,
                "amendment_file": "artifacts/p5a/protocol_amendment_v1.json",
                "amendment_sha256": amendment_hash,
                "clarifications_sha256": clarifications_hash,
                "decisions": DECISIONS,
            },
        },
    ]
    existing = [json.loads(line) for line in REGISTRY.read_text("utf-8").splitlines() if line.strip()]
    existing_ids = {entry.get("run_id") for entry in existing}
    for entry in entries:
        if entry["run_id"] in existing_ids:
            continue
        with REGISTRY.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return {"timestamp_utc": timestamp, "amendment_sha256": amendment_hash,
            "clarifications_sha256": clarifications_hash, "source_sha256": hashes}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["register-amendment"])
    args = parser.parse_args()
    del args
    print(json.dumps(append_registration(), sort_keys=True))
