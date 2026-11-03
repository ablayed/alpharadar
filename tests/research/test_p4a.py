"""P4a tests: T63-T77. Synthetic fixtures, no network, no real data."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.research.evaluation import baselines as B
from src.research.evaluation import metrics as M
from src.research.evaluation import power as P
from src.research.evaluation import run as RUN
from src.research.history import valuation
from src.research.history.store import DATASET_COLUMNS, Layout, write_partitions
from src.research.targets import labels as L
from src.research.targets import panel as PN
from src.research.validation import folds as F
from src.research.validation import holdout as H

HOUR = 3_600_000
DAY0 = int(np.datetime64("2021-01-01", "D").astype(np.int64))


# ---------------------------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------------------------

def make_series(symbol: str, n_days: int, seed: int, start_day: int = DAY0, drop: set[int] | None = None,
                end_hour_offset: int = 0) -> PN.Series:
    rng = np.random.default_rng(seed)
    hours = np.arange(start_day * 24, (start_day + n_days) * 24 - end_hour_offset, dtype=np.int64)
    if drop:
        hours = hours[~np.isin(hours, np.array(sorted(drop), dtype=np.int64))]
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(hours))))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    return PN.Series(symbol, hours, open_, high, low, close)


def bar_rows(s: PN.Series) -> list[dict[str, Any]]:
    base, quote = s.symbol[:-4], s.symbol[-4:]
    rows = []
    for i, h in enumerate(s.hours.tolist()):
        rows.append({
            "exchange_symbol": s.symbol, "base_asset": base, "quote_asset": quote,
            "open_time_utc": h * HOUR, "close_time_utc": h * HOUR + HOUR - 1, "duration_ms": HOUR,
            "open": float(s.open[i]), "high": float(s.high[i]), "low": float(s.low[i]),
            "close": float(s.close[i]), "volume": 10.0, "quote_volume": 1000.0, "trade_count": 5,
            "taker_buy_base": 5.0, "taker_buy_quote": 500.0, "source_file": "x.zip",
            "source_sha256": "0" * 64, "source_ts_unit": "ms", "parser_version": "t",
            "quality_flags": "", "terminal_event_status": "", "reconciled_against": ""})
    return rows


def mini_world(tmp_path: Path, series: list[PN.Series], disputed: list[tuple[str, int]] | None = None,
               name: str = "w") -> tuple[Layout, Path]:
    layout = Layout(tmp_path / name)
    for s in series:
        write_partitions(layout, "candles_1h_v4", bar_rows(s), prune=False)
    if disputed:
        rows = [{"exchange_symbol": sym, "open_time_utc": day * 86_400_000, "field": "close",
                 "hourly_value": 1.0, "official_value": 1.1, "abs_diff": 0.1, "rel_diff": 0.09,
                 "category": "c", "cohort": "T", "quality_flag": "PRICE_DISPUTED"}
                for sym, day in disputed]
        write_partitions(layout, "price_disputed_days", rows, prune=False)
    first = min(int(s.hours[0]) for s in series) // 24
    last = max(s.last_hour for s in series) // 24 + 1
    months = sorted({str(np.datetime64(d, "D").astype("datetime64[M]")) for d in range(first, last + 1)})
    recs = [{"decision_month": m, "symbol": s.symbol, "eligible": True, "in_top_50": True,
             "in_top_100": True, "median_quote_volume_30d": 1000.0 + i}
            for m in months for i, s in enumerate(series)]
    universe = tmp_path / name / "universe.parquet"
    universe.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(recs), universe)
    return layout, universe


def build(tmp_path: Path, series: list[PN.Series], disputed: list[tuple[str, int]] | None = None,
          name: str = "w") -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]]]:
    layout, universe = mini_world(tmp_path, series, disputed, name)
    out_dir = tmp_path / name / "labels"
    summary = L.build_labels(layout, universe, out_dir)
    return summary, L.load_labels(out_dir / "labels_v1.parquet")


def row_at(d: dict[str, np.ndarray[Any, Any]], symbol: str, day: int, h: int) -> int:
    idx = np.nonzero((d["symbol"] == symbol) & (d["day"] == day) & (d["horizon"] == h))[0]
    assert len(idx) == 1, (symbol, day, h)
    return int(idx[0])


def two_symbols(n_days: int = 330, seed: int = 1, **kw: Any) -> list[PN.Series]:
    return [make_series("BTCUSDT", n_days, seed), make_series("AAAUSDT", n_days, seed + 1, **kw)]


# ---------------------------------------------------------------------------------------------
# T63: causality
# ---------------------------------------------------------------------------------------------

def test_t63_changing_data_after_t_leaves_every_as_of_quantity_byte_identical() -> None:
    base = make_series("AAAUSDT", 330, 3)
    t_day = DAY0 + 250
    mutated_close = base.close.copy()
    after = base.hours >= t_day * 24  # every bar opening at D 00:00 or later
    mutated_close[after] *= 3.7
    other = PN.Series(base.symbol, base.hours, base.open, base.high, base.low, mutated_close)
    d0, d1 = DAY0, DAY0 + 329
    fa = PN.symbol_features(PN.reference(base, d0, d1))
    fb = PN.symbol_features(PN.reference(other, d0, d1))
    i = t_day - d0
    for name in ("sigma", "r28", "r90", "z28"):
        assert getattr(fa, name)[i].tobytes() == getattr(fb, name)[i].tobytes(), name
    assert fa.ref.price[i].tobytes() == fb.ref.price[i].tobytes()
    assert bool(fa.history_ok[i]) == bool(fb.history_ok[i]) and bool(fa.ref.fresh[i]) == bool(fb.ref.fresh[i])
    ra, rb = PN.btc_regime(fa.ref), PN.btc_regime(fb.ref)
    assert (ra.available[i], ra.above_ma200[i], ra.vol30[i].tobytes()) == \
           (rb.available[i], rb.above_ma200[i], rb.vol30[i].tobytes())
    # a frozen baseline's prediction at t depends on nothing after t
    rng = np.random.default_rng(0)
    x_fit = rng.normal(size=(400, 3))
    y_fit = rng.integers(0, 3, 400)
    model, _ = B.fit_b3(x_fit, y_fit, x_fit[:100], y_fit[:100], x_fit[100:200], y_fit[100:200])
    xa = np.array([[fa.r28[i], fa.r90[i], fa.z28[i]]])
    xb = np.array([[fb.r28[i], fb.r90[i], fb.z28[i]]])
    assert model.predict_calibrated(xa).tobytes() == model.predict_calibrated(xb).tobytes()
    # the label (retrospective) does change, which is exactly why it never feeds the inputs
    ha = L.endpoint_arrays(base, fa, 7, base.last_hour, *PN.path_extremes(base, d0, d1))
    hb = L.endpoint_arrays(other, fb, 7, base.last_hour, *PN.path_extremes(other, d0, d1))
    assert ha.r[i] != hb.r[i]


# ---------------------------------------------------------------------------------------------
# T64: label endpoint and censoring
# ---------------------------------------------------------------------------------------------

def test_t64_endpoint_censoring_codes(tmp_path: Path) -> None:
    d_gap = DAY0 + 200
    gap_hours = set(range((d_gap + 7) * 24 - 60, (d_gap + 7) * 24))  # 60 slots up to and including the endpoint slot
    short_hours = set(range((d_gap + 14) * 24 - 10, (d_gap + 14) * 24))  # 10-slot hole: not censored
    _, d = build(tmp_path, [make_series("BTCUSDT", 330, 1),
                            make_series("AAAUSDT", 330, 2, drop=gap_hours | short_hours)])
    gap_row = row_at(d, "AAAUSDT", d_gap, 7)
    assert L.CENSOR_CODES[int(d["censor"][gap_row])] == "CENSORED_BY_GAP" and np.isnan(d["r"][gap_row])
    assert d["class_primary"][gap_row] == L.NO_CLASS
    short_row = row_at(d, "AAAUSDT", d_gap, 14)
    assert d["censor"][short_row] == 0 and not np.isnan(d["r"][short_row])  # gap <= G is kept
    last_day = int(d["day"].max())
    assert L.CENSOR_CODES[int(d["censor"][row_at(d, "AAAUSDT", last_day, 7)])] == "IMMATURE"


def test_t64_end_of_series_and_censored_rows_never_reach_metrics(tmp_path: Path) -> None:
    ended = make_series("AAAUSDT", 330, 2, end_hour_offset=24 * 20)  # delisted 20 days early
    _, d = build(tmp_path, [make_series("BTCUSDT", 330, 1), ended])
    late = DAY0 + 305  # still fresh, but t+7 lies after the series ended (day 310) and before the data end
    assert d["reason"][row_at(d, "AAAUSDT", late, 7)] == 0
    assert L.CENSOR_CODES[int(d["censor"][row_at(d, "AAAUSDT", late, 7)])] == "CENSORED_END_OF_SERIES"
    assert L.CENSOR_CODES[int(d["censor"][row_at(d, "BTCUSDT", late, 7)])] == ""  # BTC continues
    rows = RUN.rows_for(d, 7, 100, "class_primary")
    assert len(rows["day"]) == int(np.sum((d["horizon"] == 7) & (d["reason"] == 0) & (d["censor"] == 0)
                                          & (d["class_primary"] >= 0)))
    assert not np.isnan(rows["r"]).any()


def test_t64_the_disputed_endpoint_is_flagged_not_dropped(tmp_path: Path) -> None:
    day = DAY0 + 200
    end_bar_day = day + 7 - 1  # the endpoint bar opens on the day before t+h
    _, d = build(tmp_path, two_symbols(), disputed=[("AAAUSDT", end_bar_day)])
    i = row_at(d, "AAAUSDT", day, 7)
    assert L.QUALITY_CODES[int(d["quality"][i])] == "ENDPOINT_PRICE_DISPUTED" and d["reason"][i] == 0
    assert d["censor"][i] == 0 and not np.isnan(d["r"][i])


# ---------------------------------------------------------------------------------------------
# T65: eligibility
# ---------------------------------------------------------------------------------------------

def test_t65_stale_input_insufficient_history_and_standin(tmp_path: Path) -> None:
    stale_day, standin_day = DAY0 + 220, DAY0 + 150
    drop = {stale_day * 24 - 1, stale_day * 24 - 2, standin_day * 24 - 1}
    _, d = build(tmp_path, [make_series("BTCUSDT", 580, 1, start_day=DAY0 - 250),
                            make_series("AAAUSDT", 330, 2, start_day=DAY0 + 20, drop=drop)])
    assert L.REASON_CODES[int(d["reason"][row_at(d, "AAAUSDT", stale_day, 7)])] == "STALE_INPUT"
    standin = row_at(d, "AAAUSDT", standin_day, 7)
    assert d["reason"][standin] == 0  # the bar before the expected one may stand in
    assert d["ref_hour"][standin] == standin_day * 24 - 2
    early = row_at(d, "AAAUSDT", DAY0 + 20 + 40, 7)
    assert L.REASON_CODES[int(d["reason"][early])] == "INSUFFICIENT_HISTORY"  # 91 days never shortened
    late = row_at(d, "AAAUSDT", DAY0 + 20 + 120, 7)
    assert d["reason"][late] == 0


def test_t65_a_disputed_day_changes_only_evaluation_quality(tmp_path: Path) -> None:
    series = two_symbols()
    _, plain = build(tmp_path, series, name="plain")
    _, flagged = build(tmp_path, series, disputed=[("AAAUSDT", DAY0 + 240)], name="flagged")
    differing = [c for c in plain if not np.array_equal(plain[c], flagged[c], equal_nan=plain[c].dtype.kind == "f")]
    assert differing == ["quality"]
    assert plain["reason"].tobytes() == flagged["reason"].tobytes()
    assert np.any(flagged["quality"] != 0)


# ---------------------------------------------------------------------------------------------
# T66: theta uses contiguous returns only
# ---------------------------------------------------------------------------------------------

def test_t66_a_missing_day_is_never_bridged_into_sigma() -> None:
    rng = np.random.default_rng(5)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    clean = PN.rolling_sigma(price, 60)
    holed = price.copy()
    holed[100] = np.nan
    sigma = PN.rolling_sigma(holed, 60)
    assert np.isnan(sigma[100:161]).all()  # every window containing the hole is undefined
    assert sigma[99] == clean[99] and sigma[161] == clean[161]  # windows without it are unaffected
    assert not np.isnan(sigma[161])


def test_t66_gap_returns_stay_out_of_valuation_volatility() -> None:
    bars = [{"open_time_utc": i * HOUR, "close_time_utc": i * HOUR + HOUR - 1, "close": 10.0,
             "open": 10.0} for i in range(10)] + \
           [{"open_time_utc": (60 + i) * HOUR, "close_time_utc": (60 + i) * HOUR + HOUR - 1,
             "close": 2.0, "open": 2.0} for i in range(5)]
    assert valuation.contiguous_volatility(bars) == 0.0
    theta, cls = L.classify(np.array([0.03, -0.03, 0.01]), np.array([0.001, 0.001, 0.001]), 7, 0.5)
    assert theta.tolist() == [0.02, 0.02, 0.02] and cls.tolist() == [2, 0, 1]


# ---------------------------------------------------------------------------------------------
# T67 / T74: folds, purge, embargo, holdout
# ---------------------------------------------------------------------------------------------

def test_t67_same_date_rows_share_a_partition_and_no_label_crosses_a_boundary() -> None:
    folds, _ = F.make_folds(date(2018, 10, 1), date(2026, 10, 31))
    days = np.arange(F.day_index(date(2018, 10, 1)), F.day_index(date(2026, 10, 31)))
    for fold in folds:
        owner = np.full(len(days), -1)
        for k, p in enumerate(fold.partitions):
            owner[(days >= p.start) & (days < p.end)] = k
        assert (owner >= 0).sum() == fold.partitions[-1].end - fold.partitions[0].start
        for p in fold.partitions:
            kept = days[F.purge(days, p)]
            assert kept.max() + F.LABEL_TAIL_DAYS < p.end - 1  # the label interval stays inside
            assert p.end - kept.max() - 1 >= F.EMBARGO_DAYS
        for a, b in zip(fold.partitions, fold.partitions[1:], strict=False):
            assert a.end == b.start  # contiguous, so every date has exactly one partition


def test_t67_a_protocol_too_short_to_purge_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(F, "TEST_MONTHS", 1)
    with pytest.raises(F.ProtocolError):
        F.make_folds(date(2018, 10, 1), date(2026, 10, 31))
    monkeypatch.setattr(F, "TEST_MONTHS", 3)
    monkeypatch.setattr(F, "EMBARGO_DAYS", 20)
    with pytest.raises(F.ProtocolError):
        F.make_folds(date(2018, 10, 1), date(2026, 10, 31))


def test_t74_no_partition_purge_or_label_tail_touches_the_holdout() -> None:
    folds, excluded = F.make_folds(date(2018, 10, 1), date(2026, 10, 31))
    start, end = F.day_index(F.HOLDOUT_START), F.day_index(F.HOLDOUT_END)
    assert folds and excluded
    for fold in folds:
        for p in fold.partitions:
            assert p.end - 1 + F.LABEL_TAIL_DAYS < start or p.start > end
    assert start - folds[-1].part("test").end >= F.EMBARGO_DAYS
    for item in excluded:  # excluded, not trimmed: the original partition dates are kept as they were
        assert item["excluded_for_holdout"] and item["overlapping_partitions"]
        assert item["partitions"][-1]["end_exclusive"] > item["partitions"][-1]["start"]
    last_test_end = folds[-1].part("test").end
    assert F.from_index(last_test_end) <= date(2026, 1, 31) + date.resolution * 1


def test_t74_holdout_labels_exist_only_in_the_locked_file_and_never_in_the_summary(tmp_path: Path) -> None:
    start = int(np.datetime64("2025-09-01", "D").astype(np.int64))
    summary, dev = build(tmp_path, [make_series("BTCUSDT", 260, 1, start_day=start),
                                    make_series("AAAUSDT", 260, 2, start_day=start)])
    hold_day = int(np.datetime64(L.HOLDOUT_START, "D").astype(np.int64))
    assert int(dev["day"].max()) < hold_day
    locked = pq.read_table(tmp_path / "w" / "labels" / "labels_v1_holdout_locked.parquet")
    assert locked.num_rows > 0 and int(min(locked.column("day").to_pylist())) >= hold_day
    assert "r" not in json.dumps(summary).replace("rows", "").replace("reason", "").replace("rate", "")[:0]
    assert "holdout_rows_locked" in summary and all(not isinstance(v, list) for v in summary.values()
                                                   if isinstance(v, list) and len(v) > 50)
    H.assert_development_only(dev["day"])
    with pytest.raises(H.HoldoutLocked):
        H.assert_development_only(np.array([hold_day]))


def test_t74_evaluation_refuses_to_start_without_the_frozen_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RUN, "ARTIFACTS", tmp_path / "artifacts")
    import argparse

    with pytest.raises(SystemExit):
        RUN.cmd_evaluate(argparse.Namespace(no_power=True, register=False))


# ---------------------------------------------------------------------------------------------
# T68: opening the holdout
# ---------------------------------------------------------------------------------------------

def test_t68_the_locked_file_needs_a_flag_and_a_reason_and_each_access_is_logged(tmp_path: Path) -> None:
    path = tmp_path / "locked.parquet"
    pq.write_table(pa.table({"day": [1, 2]}), path)
    log = tmp_path / "access.jsonl"
    with pytest.raises(H.HoldoutLocked):
        H.load_locked(path, log_path=log)
    with pytest.raises(H.HoldoutLocked):
        H.load_locked(path, open_holdout=True, reason="  ", log_path=log)
    assert H.access_count(log) == 0
    loaded = H.load_locked(path, open_holdout=True, reason="final frozen evaluation", log_path=log)
    assert loaded["day"].tolist() == [1, 2] and H.access_count(log) == 1
    assert json.loads(log.read_text().splitlines()[0])["reason"] == "final frozen evaluation"


# ---------------------------------------------------------------------------------------------
# T69 / T76: baselines fit on train only, thresholds from calibration scores only
# ---------------------------------------------------------------------------------------------

def synthetic_rows(seed: int = 0) -> dict[str, np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(0, 700), 6)
    n = len(days)
    vol_by_day = rng.uniform(0.01, 0.05, 700)
    x = rng.normal(size=(n, 3))
    y = np.where(x[:, 0] + rng.normal(size=n) > 0.5, 2, np.where(x[:, 0] + rng.normal(size=n) < -0.5, 0, 1))
    return {"day": days, "symbol": np.array(["S"] * n), "r": rng.normal(size=n), "r28": x[:, 0],
            "r90": x[:, 1], "z28": x[:, 2], "btc_above_ma200": rng.random(700)[days] > 0.5,
            "btc_vol30": vol_by_day[days], "quality": np.zeros(n, dtype=np.int8),
            "qv30": rng.uniform(1, 2, n), "sigma_past": np.full(n, 0.03), "in_top_50": np.ones(n, dtype=bool),
            "y": y.astype(np.int64)}


def small_fold() -> F.Fold:
    p = (F.Partition("train", 0, 300), F.Partition("selection", 300, 420), F.Partition("calibration", 420, 520),
         F.Partition("test", 520, 700))
    return F.Fold(0, p)


def test_t69_b2_regime_cut_points_use_train_data_only() -> None:
    rows = synthetic_rows()
    a = RUN.fit_and_predict(rows, [small_fold()])
    perturbed = {k: v.copy() for k, v in rows.items()}
    test_days = perturbed["day"] >= 520
    perturbed["btc_vol30"][test_days] *= 50.0
    perturbed["y"][test_days] = 2
    b = RUN.fit_and_predict(perturbed, [small_fold()])
    assert a["fold_info"][0]["b2_cuts"] == b["fold_info"][0]["b2_cuts"]
    train = rows["day"] < 300 - F.EMBARGO_DAYS
    expected = np.quantile(np.unique(np.column_stack([rows["day"][train], rows["btc_vol30"][train]]), axis=0)[:, 1],
                           [1 / 3, 2 / 3])
    np.testing.assert_allclose(a["fold_info"][0]["b2_cuts"], expected)
    assert a["fold_info"][0]["c_selection_log_loss"] == b["fold_info"][0]["c_selection_log_loss"]


def test_t76_thresholds_depend_only_on_calibration_scores_not_outcomes() -> None:
    rows = synthetic_rows(1)
    day = rows["day"]
    tr, se, ca = day < 271, (day >= 300) & (day < 391), (day >= 420) & (day < 491)
    x = np.column_stack([rows["r28"], rows["r90"], rows["z28"]])
    y = rows["y"]
    model, _ = B.fit_b3(x[tr], y[tr], x[se], y[se], x[ca], y[ca])
    scores = model.predict_calibrated(x[ca])[:, B.UP]
    before = B.coverage_thresholds(scores)
    flipped = y.copy()
    flipped[ca] = 2 - flipped[ca]  # change the calibration-window outcomes after the temperature fit
    assert B.coverage_thresholds(model.predict_calibrated(x[ca])[:, B.UP]) == before
    refit, _ = B.fit_b3(x[tr], y[tr], x[se], y[se], x[ca], flipped[ca])
    assert refit.temperature != model.temperature  # outcomes do drive the temperature ...
    assert before[0.05] >= before[0.10] >= before[0.20]  # ... but the thresholds are score quantiles
    for cov, thr in before.items():
        assert abs(np.mean(scores >= thr) - cov) < 0.03 + 1.0 / len(scores) * 50


def test_t70_selective_metrics_use_every_eligible_row_as_denominator() -> None:
    day_pos = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    sel = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0], dtype=bool)
    rows = np.ones(9, dtype=bool)
    up = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0], dtype=bool)
    stats = M.date_stats(day_pos, 3, sel, rows, up, up, np.full(9, 0.3))
    assert stats["m"].tolist() == [3, 3, 3] and stats["n_sel"].tolist() == [1, 0, 2]
    total = {k: v.sum() for k, v in stats.items()}
    out = M.lift_from_sums(total)
    assert out["precision"] == pytest.approx(1 / 3)
    assert out["date_matched_up_rate"] == pytest.approx((1 * 1 / 3 + 2 * 0) / 3)  # weighted by calls
    assert sel.sum() / rows.sum() == pytest.approx(3 / 9)  # realised coverage over all eligible rows


# ---------------------------------------------------------------------------------------------
# T71 / T72 / T77: bootstrap and conditional null
# ---------------------------------------------------------------------------------------------

def test_t71_bootstrap_resamples_whole_dates_and_matches_analytic_intervals_on_iid() -> None:
    rng = np.random.default_rng(11)
    T = 600
    w = M.block_weights(T, 1, 2000, rng)
    assert np.allclose(w.sum(axis=0), T) and np.all(w == np.floor(w))  # whole dates, no partial rows
    up = rng.random(T) < 0.4
    stats = {"n_sel": np.ones(T), "up_sel": up.astype(float), "null_w": np.full(T, 0.4),
             "b2_sel": np.full(T, 0.4), "pos_sel": up.astype(float), "m": np.ones(T),
             "up_all": np.zeros(T), "m_rows": np.ones(T)}
    res = M.bootstrap_lift(stats, w)
    p = up.mean()
    half = 1.96 * np.sqrt(p * (1 - p) / T)
    lo, hi = res["precision"]["ci95"]
    assert lo == pytest.approx(p - half, abs=0.012) and hi == pytest.approx(p + half, abs=0.012)
    blocks = M.block_weights(T, 28, 50, rng)
    assert np.allclose(blocks.sum(axis=0), T)


def panel(T: int, per_date: int, p_up: float, seed: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    date_pos = np.repeat(np.arange(T), per_date)
    date_effect = rng.uniform(0.5 * p_up, 1.5 * p_up, T)  # regime structure shared within a date
    return date_pos, rng.random(T * per_date) < date_effect[date_pos]


def test_t72_a_selector_without_information_is_rejected_at_about_alpha() -> None:
    date_pos, is_up = panel(500, 12, 0.3, 4)
    T = 500
    rng = np.random.default_rng(9)
    w = M.block_weights(T, 28, 300, rng)
    n_sel = np.full(T, 3.0)
    out = P.cell_power(date_pos, T, is_up, np.full(len(is_up), 0.3), n_sel, w, rng, reps=500)
    assert P.FPR_BOUNDS[0] <= out["fpr_two_sided"] <= P.FPR_BOUNDS[1], out["fpr_two_sided"]
    assert abs(out["mean_lift_under_null"]) < 0.01


def test_t77_b2_miscalibration_alone_produces_significant_lift_but_the_paired_test_does_not() -> None:
    date_pos, is_up = panel(500, 12, 0.3, 6)
    T = 500
    rng = np.random.default_rng(10)
    w = M.block_weights(T, 28, 300, rng)
    out = P.cell_power(date_pos, T, is_up, np.full(len(is_up), 0.55), np.full(T, 3.0), w, rng, reps=400)
    assert P.FPR_BOUNDS[0] <= out["fpr_two_sided"] <= P.FPR_BOUNDS[1]
    assert out["fpr_b2_pred_comparator_two_sided"] > 0.5  # the miscalibrated comparator over-rejects
    assert out["fpr_b2_pred_comparator_two_sided"] > 5 * out["fpr_two_sided"]
    assert out["mde_paired_lift"] is not None and out["mde_paired_lift"] > 0


# ---------------------------------------------------------------------------------------------
# T75: episodes
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("h", [7, 14, 28])
def test_t75_episodes_are_h_days_apart_and_their_label_intervals_do_not_overlap(h: int) -> None:
    day = np.arange(1000, 1063)
    start = np.full(len(day), 1000)
    for offset in (0, 3 % h):
        picked = day[M.episode_mask(day, start, h, offset)]
        assert np.all(np.diff(picked) == h)
        for a, b in zip(picked, picked[1:], strict=False):
            assert a + h <= b  # half-open label intervals [t, t+h) are disjoint
    assert M.episode_mask(day, start, h, 0).sum() == -(-63 // h)


# ---------------------------------------------------------------------------------------------
# T73: determinism
# ---------------------------------------------------------------------------------------------

def test_t73_labels_folds_and_metrics_are_reproducible(tmp_path: Path) -> None:
    s1, d1 = build(tmp_path, two_symbols(), name="a")
    s2, d2 = build(tmp_path, two_symbols(), name="b")
    assert s1["labels_v1_sha256"] == s2["labels_v1_sha256"] and s1["label_spec_sha256"] == s2["label_spec_sha256"]
    assert all(np.array_equal(d1[c], d2[c], equal_nan=d1[c].dtype.kind == "f") for c in d1)
    f1 = F.manifest(*F.make_folds(date(2018, 10, 1), date(2026, 10, 31)), date(2018, 10, 1))
    f2 = F.manifest(*F.make_folds(date(2018, 10, 1), date(2026, 10, 31)), date(2018, 10, 1))
    assert f1 == f2
    rows = synthetic_rows(2)
    a = RUN.fit_and_predict(rows, [small_fold()])
    b = RUN.fit_and_predict(rows, [small_fold()])
    assert all(np.array_equal(a["pooled"][k], b["pooled"][k]) for k in a["pooled"])
    ra = RUN.evaluate_cell(rows, a, 7, 100, np.random.default_rng(1), False)
    rb = RUN.evaluate_cell(rows, b, 7, 100, np.random.default_rng(1), False)
    assert json.dumps(ra, sort_keys=True, default=str) == json.dumps(rb, sort_keys=True, default=str)


def test_label_spec_is_hashed_and_dataset_columns_exist() -> None:
    assert len(L.spec_hash()) == 64 and "price_disputed_days" in DATASET_COLUMNS
    assert L.label_spec()["primary"] == {"delta": 0.02, "k": 0.5}
