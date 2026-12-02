"""Fixed, CPU-only conditional breakout ML rehearsal on already-seen data."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import zipfile
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from scripts.research.phase2_backtest import HOUR, SYMBOLS, Hour, archive_month, epoch
from scripts.research.phase3a_development import MONTHS, REFERENCE
from scripts.research.phase3a_replay import COST_BPS, EXTRA_DELAY_HOURS, Signal, replay, signals

DAY = 24 * HOUR
FIRST = epoch("2024-07-01")
LAST = epoch("2025-01-01")
FOLDS = tuple(
    (epoch(s), epoch(e))
    for s, e in (
        ("2024-10-01", "2024-11-01"),
        ("2024-11-01", "2024-12-01"),
        ("2024-12-01", "2025-01-01"),
    )
)
LABEL_HOURS = 25  # 1 additional approval hour and at most 24 hours in a position.
PURGE_HOURS = 27  # Also covers the longest stress delay; use strict boundary exclusion.
THRESHOLD = 0.55
SEED = 7301
MODELS = ("logistic", "lightgbm")


@dataclass(frozen=True)
class Candidate:
    symbol: str
    ready: int
    x: tuple[float, ...]
    y: int


def target(opens: dict[int, float], ready: int, extra_delay: int = 1, bps: int = 15) -> int:
    entry_time = ready + extra_delay * HOUR
    entry = opens[entry_time]
    exit_price = entry
    for t in range(entry_time + HOUR, entry_time + 25 * HOUR, HOUR):
        exit_price = opens[t]
        if exit_price <= 0.98 * entry or exit_price >= 1.04 * entry:
            break
    cost = bps / 10_000
    return int(exit_price * (1 - cost) > entry * (1 + cost))


def build_candidates(
    market: dict[str, list[Hour]], panel: dict[str, dict[int, Signal]]
) -> list[Candidate]:
    result: list[Candidate] = []
    for s, bars in sorted(market.items()):
        index = {bar.ts: j for j, bar in enumerate(bars)}
        opens = {bar.ts: bar.open for bar in bars}
        for ready, obs in sorted(panel[s].items()):
            if not (FIRST <= ready and ready + LABEL_HOURS * HOUR < LAST):
                continue
            if not (obs.eligible and obs.breakout):
                continue
            # Phase 2 emits at bar-close + 1h; latest lawful close is at ready - 1h.
            last = index[ready - 2 * HOUR]
            if last < 24:
                continue
            history = bars[last - 24 : last + 1]
            if any(b.ts != history[0].ts + j * HOUR for j, b in enumerate(history)):
                raise ValueError("noncontiguous feature history")
            closes = [bar.close for bar in history]
            x = (
                obs.distance,
                math.log(closes[-1] / closes[-5]),
                math.log(closes[-1] / closes[0]),
                statistics.pstdev(math.log(b / a) for a, b in pairwise(closes)),
                math.log1p(sum(bar.quote_volume for bar in history[1:])),
            )
            if all(math.isfinite(v) for v in x):
                result.append(Candidate(s, ready, x, target(opens, ready)))
    return sorted(result, key=lambda row: (row.ready, row.symbol))


def split(
    rows: list[Candidate], start: int, end: int
) -> tuple[list[Candidate], list[Candidate], list[Candidate]]:
    calibrate_from = start - 21 * DAY
    purge = PURGE_HOURS * HOUR
    return (
        [r for r in rows if FIRST <= r.ready and r.ready + purge < calibrate_from],
        [r for r in rows if calibrate_from <= r.ready and r.ready + purge < start],
        [r for r in rows if start <= r.ready and r.ready + purge < end],
    )


def enough(rows: list[Candidate], n: int, each: int) -> bool:
    positives = sum(r.y for r in rows)
    return len(rows) >= n and min(positives, len(rows) - positives) >= each


def scores(prob: list[float], labels: list[int]) -> dict[str, float]:
    if not prob or len(prob) != len(labels):
        raise ValueError("empty or unpaired calibration inputs")
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(10)]
    for p, y in zip(prob, labels, strict=True):
        if not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("invalid probability or binary target")
        buckets[min(int(p * 10), 9)].append((p, y))
    return {
        "brier": sum((p - y) ** 2 for p, y in zip(prob, labels, strict=True)) / len(prob),
        "ece10": sum(abs(sum(p - y for p, y in b)) for b in buckets) / len(prob),
    }


def forecast(
    train: list[Candidate], cal: list[Candidate], evaluation: list[Candidate]
) -> dict[str, list[float]]:
    # Lazy imports keep failed data preflight dependency- and model-free.
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fit = [r.x for r in train]
    y = [r.y for r in train]
    calibration_x, test_x = [r.x for r in cal], [r.x for r in evaluation]
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1_000, random_state=SEED))
    lr.fit(fit, y)
    gbm = LGBMClassifier(
        n_estimators=40,
        max_depth=2,
        num_leaves=3,
        min_child_samples=15,
        learning_rate=0.05,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    gbm.fit(fit, y)
    raw = {
        "logistic": (lr.decision_function(calibration_x), lr.decision_function(test_x)),
        "lightgbm": (
            gbm.booster_.predict(calibration_x, raw_score=True),
            gbm.booster_.predict(test_x, raw_score=True),
        ),
    }
    result = {}
    for name, (cal_scores, test_scores) in raw.items():
        mapper = LogisticRegression(C=1, max_iter=1_000, random_state=SEED)
        mapper.fit([[float(v)] for v in cal_scores], [r.y for r in cal])
        result[name] = [
            float(row[1]) for row in mapper.predict_proba([[float(v)] for v in test_scores])
        ]
    return result


def load_development(cache: Path) -> tuple[dict[str, list[Hour]], dict[str, str]]:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["provenance"]["sha256"]
    market: dict[str, list[Hour]] = {s: [] for s in SYMBOLS}
    hashes: dict[str, str] = {}
    for s in SYMBOLS:
        for month in MONTHS:
            rows, digest = archive_month(cache, s, month, download=False)
            key = f"{s}:{month}"
            if reference[key] != digest:
                raise ValueError(f"Phase 2 published hash mismatch: {key}")
            market[s].extend(b for b in rows if b.ts <= LAST)
            hashes[key] = digest
    return market, hashes


def check(cache: Path) -> dict[str, Any]:
    market, hashes = load_development(cache)
    panel = {s: signals(s, bars) for s, bars in market.items()}
    rows = build_candidates(market, panel)
    folds = [split(rows, start, end) for start, end in FOLDS]
    counts = [
        {
            k: [len(x), sum(r.y for r in x)]
            for k, x in zip(("train", "cal", "eval"), split_rows, strict=True)
        }
        for split_rows in folds
    ]
    result: dict[str, Any] = {
        "status": "DEVELOPMENT_ML_NO_PROMOTION",
        "sha256": hashes,
        "fold_counts_total_and_positive": counts,
        "accept_probability": THRESHOLD,
        "chronology": FOLDS,
    }
    if any(not (enough(t, 50, 15) and enough(c, 20, 8) and enough(e, 20, 5)) for t, c, e in folds):
        return {**result, "status": "DEVELOPMENT_ML_INSUFFICIENT_SAMPLE_NO_PROMOTION"}
    evaluations = []
    pooled: dict[str, list[float]] = {name: [] for name in (*MODELS, "train_prevalence")}
    y_all: list[int] = []
    for (start, end), (train, cal, evaluation) in zip(FOLDS, folds, strict=True):
        probabilities = forecast(train, cal, evaluation)
        probabilities["train_prevalence"] = [statistics.mean(r.y for r in train)] * len(evaluation)
        y = [r.y for r in evaluation]
        y_all.extend(y)
        for model, prob in probabilities.items():
            pooled[model].extend(prob)
        allowed: dict[str, dict[str, dict[int, Signal]]] = {
            name: {s: {} for s in market} for name in ("breakout", *MODELS)
        }
        for i, row in enumerate(evaluation):
            signal = panel[row.symbol][row.ready]
            allowed["breakout"][row.symbol][row.ready] = signal
            for name in MODELS:
                if probabilities[name][i] >= THRESHOLD:
                    allowed[name][row.symbol][row.ready] = signal

        def scenario(
            selected: list[str],
            cost: int,
            delay: int,
            allowed: dict[str, dict[str, dict[int, Signal]]] = allowed,
            start: int = start,
            end: int = end,
        ) -> dict[str, Any]:
            selection = {s: market[s] for s in selected}
            return {
                name: asdict(
                    replay(
                        selection,
                        {s: allowed.get(name, {}).get(s, {}) for s in selected},
                        "cash" if name == "cash" else "breakout",
                        start,
                        end,
                        cost,
                        delay,
                    )
                )
                for name in ("cash", "breakout", *MODELS)
            }

        evaluations.append(
            {
                "start_end_epoch": [start, end],
                "calibration": {name: scores(prob, y) for name, prob in probabilities.items()},
                "accepted_signals": {
                    name: sum(len(v) for v in by_symbol.values())
                    for name, by_symbol in allowed.items()
                },
                "grid": {
                    f"{cost}bps/{delay}h": scenario(sorted(market), cost, delay)
                    for cost in COST_BPS
                    for delay in EXTRA_DELAY_HOURS
                },
                "leave_one_out": {
                    dropped: {
                        f"{cost}bps/{delay}h": scenario(
                            sorted(set(market) - {dropped}), cost, delay
                        )
                        for cost, delay in ((15, 1), (35, 2))
                    }
                    for dropped in sorted(market)
                },
            }
        )
    result["folds"] = evaluations

    def compounded(records: list[dict[str, Any]], name: str) -> float:
        return math.prod(1 + row[name]["net_return"] for row in records) - 1

    def pick_records(key: str, dropped: str | None = None) -> list[dict[str, Any]]:
        return [
            item["grid"][key] if dropped is None else item["leave_one_out"][dropped][key]
            for item in evaluations
        ]

    primary = pick_records("15bps/1h")
    stress = pick_records("35bps/2h")
    result["compounded_monthly_flat_reset"] = {
        f"{cost}bps/{delay}h": {
            name: compounded(pick_records(f"{cost}bps/{delay}h"), name)
            for name in ("cash", "breakout", *MODELS)
        }
        for cost in COST_BPS
        for delay in EXTRA_DELAY_HOURS
    }
    result["diagnostics_not_promotion"] = {}
    for name in MODELS:
        concentration = {
            dropped: compounded(pick_records("15bps/1h", dropped), name)
            - max(0.0, compounded(pick_records("15bps/1h", dropped), "breakout"))
            for dropped in sorted(market)
        }
        result["diagnostics_not_promotion"][name] = {
            "primary_excess_over_stronger_benchmark": (
                compounded(primary, name) - max(0.0, compounded(primary, "breakout"))
            ),
            "stress_excess_over_stronger_benchmark": (
                compounded(stress, name) - max(0.0, compounded(stress, "breakout"))
            ),
            "leave_one_asset_out_primary_excess": concentration,
            "completed_paper_trades_primary": sum(row[name]["trades"] for row in primary),
        }
    result["pooled_out_of_fold_calibration"] = {
        name: scores(prob, y_all) for name, prob in pooled.items()
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = check(args.cache)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, ImportError) as exc:
        result = {"status": "DEVELOPMENT_ML_PREFLIGHT_FAILED", "reason": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(result["status"])
    return 0 if result["status"] == "DEVELOPMENT_ML_NO_PROMOTION" else 2


if __name__ == "__main__":
    raise SystemExit(main())
