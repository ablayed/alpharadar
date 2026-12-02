from pathlib import Path

import pytest

from scripts.research import phase3a_ml as ml
from scripts.research.phase2_backtest import HOUR, epoch


def test_boundary_purge_is_strict():
    start, end = ml.FOLDS[0]
    c = start - 21 * ml.DAY
    horizon = ml.PURGE_HOURS * HOUR
    timestamps = [c - horizon - HOUR, c - horizon, c, start - horizon, start, end - horizon]
    rows = [ml.Candidate("TAO", ts, (0.1,), i % 2) for i, ts in enumerate(timestamps)]
    train, cal, evaluation = ml.split(rows, start, end)
    assert [r.ready for r in train] == [timestamps[0]]
    assert [r.ready for r in cal] == [c]
    assert [r.ready for r in evaluation] == [start]


def test_target_uses_delayed_entry_and_both_costs():
    prices = dict.fromkeys(range(30 * HOUR), 100.0)
    prices = {t: prices[t] for t in range(0, 30 * HOUR, HOUR)}
    prices[HOUR] = 105.0
    assert ml.target(prices, 0) == 0  # At the next hour, not at the signal.
    prices[HOUR] = 100.0
    prices[25 * HOUR] = 100.25
    assert ml.target(prices, 0, bps=0) == 1
    assert ml.target(prices, 0, bps=15) == 0


def test_calibration_math_and_class_guard():
    assert ml.scores([0, 1, 0.5, 0.5], [0, 1, 0, 1]) == {"brier": 0.125, "ece10": 0}
    all_positive = [ml.Candidate("SOL", ml.FIRST, (0.1,), 1)] * 20
    assert not ml.enough(all_positive, 20, 2)
    with pytest.raises(ValueError):
        ml.scores([1.01], [1])


def test_missing_cache_fails_without_creating_cache_or_training(tmp_path: Path):
    with pytest.raises(ValueError, match="not present"):
        ml.check(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


def test_both_models_compile_synthetic_cpu_predictions():
    pytest.importorskip("sklearn")
    pytest.importorskip("lightgbm")

    def batch(first, n):
        return [
            ml.Candidate(
                "SOL", epoch("2024-07-01") + (first + i) * HOUR, (float(i % 2), float(i) / n), i % 2
            )
            for i in range(n)
        ]

    result = ml.forecast(batch(0, 80), batch(500, 24), batch(1000, 20))
    assert set(result) == set(ml.MODELS)
    for probabilities in result.values():
        assert len(probabilities) == 20 and all(0 <= p <= 1 for p in probabilities)
        assert min(probabilities[1::2]) > max(probabilities[::2])


def test_full_report_from_synthetic_panel(monkeypatch, tmp_path: Path):
    from scripts.research.phase2_backtest import Hour
    from scripts.research.phase3a_replay import Signal

    pytest.importorskip("sklearn")
    pytest.importorskip("lightgbm")
    symbols = ("AAVE", "SOL")
    rows = []
    panel = {s: {} for s in symbols}
    for i, ts in enumerate(range(ml.FIRST + HOUR, ml.LAST, ml.DAY)):
        for j, symbol in enumerate(symbols):
            y = (i + j) % 2
            panel[symbol][ts] = Signal(True, True, 0.01)
            rows.append(ml.Candidate(symbol, ts, (float(y), float(i % 13)), y))
    history = [
        Hour(ts, 100.0, 100.0, 100.0, 100.0, 100.0)
        for ts in range(ml.FOLDS[0][0], ml.LAST + HOUR, HOUR)
    ]
    monkeypatch.setattr(
        ml,
        "load_development",
        lambda _: ({s: history for s in symbols}, {"synthetic": "not-market-data"}),
    )
    monkeypatch.setattr(ml, "signals", lambda s, _: panel[s])
    monkeypatch.setattr(ml, "build_candidates", lambda *_: rows)
    report = ml.check(tmp_path)
    assert report["status"] == "DEVELOPMENT_ML_NO_PROMOTION"
    assert len(report["folds"]) == 3
    assert len(report["compounded_monthly_flat_reset"]) == 6
    assert report["compounded_monthly_flat_reset"]["35bps/2h"]["cash"] == 0
    assert set(
        report["diagnostics_not_promotion"]["logistic"]["leave_one_asset_out_primary_excess"]
    ) == set(symbols)
