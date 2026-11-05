"""features_v1: registered as-of feature construction for P5A."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from scipy.stats import rankdata  # type: ignore[import-untyped]

from ..history.store import Layout, canonical_json
from ..targets import panel
from ..validation import holdout as H

NAMES = (
    "log_return_7d", "log_return_14d", "log_return_28d", "log_return_56d", "log_return_90d",
    "return_28d_over_sigma_past", "distance_from_90d_high", "price_over_sma_20d",
    "price_over_sma_50d", "price_over_sma_200d", "realised_volatility_14d_contiguous",
    "realised_volatility_60d_contiguous", "downside_volatility_60d", "maximum_drawdown_90d",
    "quote_volume_change_7d_vs_90d", "quote_volume_change_28d_vs_90d",
    "relative_volume_median_eligible_same_date", "relative_strength_btc_7d",
    "relative_strength_btc_28d", "relative_strength_btc_90d", "rank_return_28d_within_date",
    "rank_volatility_adjusted_momentum_within_date", "rank_relative_volume_within_date",
    "btc_log_return_28d", "btc_above_sma_200d", "btc_volatility_30d",
    "eligible_coin_breadth_above_sma_50d", "eligible_coin_dispersion_return_28d",
    "listing_age", "trade_count_change_28d",
)
FEATURE_HASH = hashlib.sha256((json.dumps(NAMES, separators=(",", ":"))).encode()).hexdigest()
HOLDOUT_START = int(np.datetime64("2026-03-01", "D").astype(np.int64))
DAY_MS = panel.DAY_MS


def _rolling_mean(x: np.ndarray[Any, Any], width: int) -> np.ndarray[Any, Any]:
    out = np.full(len(x), np.nan)
    if len(x) < width:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(x, width)
    good = np.isfinite(windows).all(axis=1)
    vals = np.full(len(windows), np.nan)
    vals[good] = windows[good].mean(axis=1)
    out[width - 1:] = vals
    return out


def _rolling_drawdown(price: np.ndarray[Any, Any], width: int = 90) -> np.ndarray[Any, Any]:
    out = np.full(len(price), np.nan)
    if len(price) < width:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(price, width)
    for i, window in enumerate(windows, width - 1):
        if np.isfinite(window).all() and (window > 0).all():
            peaks = np.maximum.accumulate(window)
            out[i] = float(np.min(window / peaks - 1.0))
    return out


def _distance_from_rolling_high(price: np.ndarray[Any, Any], width: int = 90) -> np.ndarray[Any, Any]:
    out = np.full(len(price), np.nan)
    if len(price) >= width:
        windows = np.lib.stride_tricks.sliding_window_view(price, width)
        good = np.isfinite(windows).all(axis=1)
        vals = np.full(len(windows), np.nan)
        vals[good] = windows[good, -1] / np.max(windows[good], axis=1) - 1.0
        out[width - 1:] = vals
    return out


def _ratio_log(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float64)
    aa, bb = np.broadcast_arrays(a, b)
    good = np.isfinite(aa) & np.isfinite(bb) & (aa > 0) & (bb > 0)
    out[good] = np.log(aa[good] / bb[good])
    return out


def _eligible_percentile_rank(values: np.ndarray[Any, Any], eligible: np.ndarray[Any, Any]
                              ) -> np.ndarray[Any, Any]:
    out = np.full(len(values), np.nan)
    valid = eligible.astype(bool) & np.isfinite(values)
    if valid.any():
        out[valid] = rankdata(values[valid], method="average") / int(valid.sum())
    return out


def _daily_market_data(layout: Layout, symbol: str, d0: int, d1: int
                       ) -> tuple[panel.Series | None, np.ndarray[Any, Any], np.ndarray[Any, Any], int]:
    """Load canonical hourly values, then aggregate only fully observed UTC days."""
    holdout_start_ms = HOLDOUT_START * DAY_MS
    series = panel.load_series(layout, symbol, before_open_time_ms=holdout_start_ms)
    n = d1 - d0 + 1
    qv = np.full(n, np.nan)
    trades = np.full(n, np.nan)
    if series is None:
        return None, qv, trades, -1
    # The existing daily reference is the canonical price source shared with labels and B3.
    paths = sorted((layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}").glob(
        "year=*/month=*/part.parquet"))
    hours: list[np.ndarray[Any, Any]] = []
    qvs: list[np.ndarray[Any, Any]] = []
    tcs: list[np.ndarray[Any, Any]] = []
    for path in paths:
        t = pq.read_table(path, columns=["open_time_utc", "quote_volume", "trade_count"],
                          filters=[("open_time_utc", "<", holdout_start_ms)])
        if not t.num_rows:
            continue
        hours.append(t.column("open_time_utc").to_numpy().astype(np.int64) // panel.HOUR_MS)
        qvs.append(t.column("quote_volume").to_numpy().astype(np.float64))
        tcs.append(t.column("trade_count").to_numpy().astype(np.float64))
    if not hours:
        return series, qv, trades, int(series.hours[0]) if len(series.hours) else -1
    all_hours = np.concatenate(hours)
    all_qv = np.concatenate(qvs)
    all_tc = np.concatenate(tcs)
    order = np.argsort(all_hours, kind="stable")
    all_hours, all_qv, all_tc = all_hours[order], all_qv[order], all_tc[order]
    day_ids = all_hours // 24
    unique_days, starts = np.unique(day_ids, return_index=True)
    ends = np.r_[starts[1:], len(day_ids)]
    for day, start, end in zip(unique_days, starts, ends, strict=True):
        if day < d0 or day > d1 or day >= HOLDOUT_START:
            continue
        idx = slice(int(start), int(end))
        # Daily aggregates are unavailable if any hourly bar is missing or the bar values invalid.
        if end - start == 24 and np.array_equal(all_hours[idx] % 24, np.arange(24)) \
                and np.isfinite(all_qv[idx]).all() and np.isfinite(all_tc[idx]).all():
            qv[day - d0] = float(all_qv[idx].sum())
            trades[day - d0] = float(all_tc[idx].sum())
    first_hour = int(series.hours[0]) if len(series.hours) else -1
    return series, qv, trades, first_hour


def build(layout: Layout, labels_path: Path, membership_path: Path, out_path: Path,
          manifest_path: Path) -> dict[str, Any]:
    """Build all development feature rows; never emits a holdout decision date."""
    if tuple(NAMES) != tuple(json.loads(Path("artifacts/p5/track_a_protocol_v1.json").read_text(
            "utf-8"))["features"]["names"]):
        raise RuntimeError("features_v1 names differ from the registered feature list")
    table = pq.read_table(labels_path, columns=["day", "symbol", "horizon"])
    days = np.unique(table.filter(pa.compute.equal(table["horizon"], 14))["day"].to_numpy())
    H.assert_development_only(days)
    d0, d1 = int(days.min()), int(days.max())
    if d1 >= HOLDOUT_START:
        raise RuntimeError("development feature date reaches protected holdout")
    symbols = sorted(set(table.column("symbol").to_pylist()))
    history_start = d0 - 250
    n_days = d1 - history_start + 1
    day_rows: dict[str, dict[int, dict[str, float]]] = {}
    btc_data: dict[str, Any] | None = None
    for symbol in symbols:
        series, qv, trades, first_hour = _daily_market_data(layout, symbol, history_start, d1)
        if series is None:
            continue
        qv_asof = np.r_[np.nan, qv[:-1]]
        trades_asof = np.r_[np.nan, trades[:-1]]
        ref = panel.reference(series, history_start, d1)
        sf = panel.symbol_features(ref)
        price = ref.price
        ret = np.full(n_days, np.nan)
        if n_days > 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                ret[1:] = np.log(price[1:] / price[:-1])
        feat: dict[str, np.ndarray[Any, Any]] = {}
        for width in (7, 14, 28, 56, 90):
            feat[f"ret{width}"] = panel.lagged_log_return(price, width)
        feat["z28"] = sf.z28.copy()
        feat["distance90"] = _distance_from_rolling_high(price)
        # The protocol defines these three as ratios, not log ratios.
        for width in (20, 50, 200):
            ratio = np.full(n_days, np.nan)
            mean = _rolling_mean(price, width)
            ok = np.isfinite(price) & np.isfinite(mean) & (mean > 0)
            ratio[ok] = price[ok] / mean[ok]
            feat[f"sma{width}"] = ratio
        feat["vol14"] = panel.rolling_sigma(price, 14)
        feat["vol60"] = panel.rolling_sigma(price, 60)
        downvol = np.full(n_days, np.nan)
        for end in range(60, n_days):
            window = ret[end - 59:end + 1]
            if np.isfinite(window).all():
                downvol[end] = float(np.sqrt(np.mean(np.minimum(window, 0.0) ** 2)))
        feat["downvol60"] = downvol
        feat["mdd90"] = _rolling_drawdown(price)
        qv7, qv28, qv90 = (_rolling_mean(qv_asof, n) for n in (7, 28, 90))
        feat["qv7"] = _ratio_log(qv7, qv90)
        feat["qv28"] = _ratio_log(qv28, qv90)
        feat["qv30"] = _rolling_mean(qv_asof, 30)
        recent28 = np.full(n_days, np.nan)
        if n_days >= 28:
            for i in range(27, n_days):
                w = trades_asof[i - 27:i + 1]
                if np.isfinite(w).all():
                    recent28[i] = np.sum(w)
        prev_trade28 = np.full(n_days, np.nan)
        for i in range(55, n_days):
            w = trades_asof[i - 55:i - 27]
            if np.isfinite(w).all():
                prev_trade28[i] = np.sum(w)
        feat["trade28"] = _ratio_log(recent28, prev_trade28)
        listing_age = (np.arange(history_start, d1 + 1, dtype=np.int64) - (first_hour // 24))
        feat["listing_age"] = listing_age.astype(np.float64)
        for values in feat.values():
            values[~np.isfinite(values)] = np.nan
        day_rows[symbol] = {int(day): {key: float(value[day - history_start]) for key, value in feat.items()}
                            for day in days}
        if symbol == "BTCUSDT":
            regime = panel.btc_regime(ref)
            btc_data = {"ret7": feat["ret7"], "ret28": sf.r28, "ret90": feat["ret90"],
                        "above200": regime.above_ma200,
                        "available": regime.available,
                        "vol30": regime.vol30, "sma50": feat["sma50"]}
    if btc_data is None:
        raise RuntimeError("BTC feature reference is unavailable")

    # Join to exact development decision-date/symbol population from the label build; labels are
    # used only to enumerate the frozen population, never as feature values or eligibility input.
    base = pq.read_table(labels_path, columns=["day", "symbol", "horizon", "reason"])
    base = base.filter(pa.compute.equal(base["horizon"], 14))
    row_days = base.column("day").to_numpy().astype(np.int64)
    row_symbols = np.asarray(base.column("symbol").to_pylist(), dtype=object)
    row_eligible = base.column("reason").to_numpy().astype(np.int8) == 0
    n = len(row_days)
    data: dict[str, np.ndarray[Any, Any]] = {name: np.full(n, np.nan) for name in NAMES}
    qv30_cross: dict[int, list[float]] = {}
    for i, (day, symbol) in enumerate(zip(row_days, row_symbols, strict=True)):
        fs = day_rows.get(str(symbol), {}).get(int(day))
        if fs is None:
            continue
        for name, key in ((NAMES[0], "ret7"), (NAMES[1], "ret14"), (NAMES[2], "ret28"),
                          (NAMES[3], "ret56"), (NAMES[4], "ret90"), (NAMES[5], "z28"),
                          (NAMES[6], "distance90"), (NAMES[7], "sma20"), (NAMES[8], "sma50"),
                          (NAMES[9], "sma200"), (NAMES[10], "vol14"), (NAMES[11], "vol60"),
                          (NAMES[12], "downvol60"), (NAMES[13], "mdd90"), (NAMES[14], "qv7"),
                          (NAMES[15], "qv28"), (NAMES[17], "ret7"), (NAMES[18], "ret28"),
                          (NAMES[19], "ret90"), (NAMES[29], "trade28"), (NAMES[28], "listing_age")):
            data[name][i] = fs.get(key, np.nan)
        data[NAMES[17]][i] -= float(btc_data["ret7"][int(day) - history_start])
        data[NAMES[18]][i] -= float(btc_data["ret28"][int(day) - history_start])
        data[NAMES[19]][i] -= float(btc_data["ret90"][int(day) - history_start])
        data[NAMES[23]][i] = float(btc_data["ret28"][int(day) - history_start])
        pos = int(day) - history_start
        data[NAMES[24]][i] = (float(bool(btc_data["above200"][pos]))
                              if bool(btc_data["available"][pos]) else np.nan)
        data[NAMES[25]][i] = float(btc_data["vol30"][pos])
        if row_eligible[i]:
            qv30_cross.setdefault(int(day), []).append(float(fs.get("qv30", np.nan)))
    for i, (day, symbol) in enumerate(zip(row_days, row_symbols, strict=True)):
        fs = day_rows.get(str(symbol), {}).get(int(day))
        if fs is None or not row_eligible[i]:
            continue
        eligible_volumes = np.asarray(qv30_cross.get(int(day), []), dtype=np.float64)
        eligible_volumes = eligible_volumes[np.isfinite(eligible_volumes) & (eligible_volumes > 0)]
        median = float(np.median(eligible_volumes)) if len(eligible_volumes) else np.nan
        data[NAMES[16]][i] = _ratio_log(np.asarray([fs.get("qv30", np.nan)]), np.asarray([median]))[0]
    # Cross-sectional features use eligible rows only, with finite average-tie ranks / finite n.
    groups: dict[int, np.ndarray[Any, Any]] = {}
    for day in np.unique(row_days):
        idx = np.flatnonzero(row_days == day)
        groups[int(day)] = idx
        for source_name, dest_name in ((NAMES[2], NAMES[20]), (NAMES[5], NAMES[21]),
                                       (NAMES[16], NAMES[22])):
            vals = data[source_name][idx]
            eligible = row_eligible[idx]
            ranks = _eligible_percentile_rank(vals, eligible)
            data[dest_name][idx] = ranks
        # Breadth denominator includes only eligible rows with a defined SMA50.
        sma = data[NAMES[8]][idx]
        eligible = row_eligible[idx]
        valid_sma = eligible & np.isfinite(sma)
        data[NAMES[26]][idx] = (float(np.mean(sma[valid_sma] > 1.0)) if valid_sma.any() else np.nan)
        r28 = data[NAMES[2]][idx]
        finite = r28[eligible & np.isfinite(r28)]
        data[NAMES[27]][idx] = float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan
    features = pa.table({"day": row_days, "symbol": row_symbols,
                         **{name: data[name] for name in NAMES}})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(features, out_path, compression="zstd", version="2.6")
    content_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {"dataset": "features_v1", "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "feature_names": list(NAMES), "feature_definition_sha256": FEATURE_HASH,
                "parquet_sha256": content_sha, "rows": n,
                "first_day": int(row_days.min()), "last_day": int(row_days.max()),
                "holdout_start_day": HOLDOUT_START, "eligibility_source": "labels_v1 population from asof_eligible universe; no evaluation_quality input",
                "price_source": "panel.Reference from candles_1h_v4, identical to labels/B3",
                "source_sha256": {"labels_v1": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
                                  "universe_membership_v2": hashlib.sha256(
                                      membership_path.read_bytes()).hexdigest(),
                                  "candles_1h_v4_manifest": hashlib.sha256(
                                      (layout.content_manifests / "dataset_candles_1h_v4.json").read_bytes()
                                  ).hexdigest()},
                "availability": "decision_clock_v1 00:15 UTC; last usable hourly bar opens previous day 23:00; source rows are capped before 2026-03-01 UTC",
                "rounding_or_imputation": "NONE; unavailable inputs remain NaN"}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("wb") as handle:
        handle.write(canonical_json(manifest))
    return manifest


def write_summaries(features_path: Path, summary_path: Path, annual_path: Path) -> None:
    """Write train-window distribution and per-year missingness summaries."""
    table = pq.read_table(features_path)
    days = table.column("day").to_numpy().astype(np.int64)
    train_start = int(np.datetime64("2022-05-01", "D").astype(np.int64))
    train_end = int(np.datetime64("2025-05-01", "D").astype(np.int64))
    train = (days >= train_start) & (days < train_end)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="\n") as f:
        fields = ["feature", "rows", "missing_rate", "mean", "std", "p01", "p99"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name in NAMES:
            x = table.column(name).to_numpy().astype(np.float64)[train]
            finite = x[np.isfinite(x)]
            writer.writerow({"feature": name, "rows": len(x),
                             "missing_rate": 1.0 - len(finite) / max(len(x), 1),
                             "mean": float(np.mean(finite)) if len(finite) else "",
                             "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else "",
                             "p01": float(np.quantile(finite, 0.01)) if len(finite) else "",
                             "p99": float(np.quantile(finite, 0.99)) if len(finite) else ""})
    years = np.array([int(str(np.datetime64(int(d), "D"))[:4]) for d in days])
    with annual_path.open("w", encoding="utf-8", newline="\n") as f:
        fields = ["year", "feature", "rows", "missing_rate"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for year in sorted(np.unique(years)):
            for name in NAMES:
                x = table.column(name).to_numpy().astype(np.float64)[years == year]
                writer.writerow({"year": int(year), "feature": name, "rows": len(x),
                                 "missing_rate": float(np.mean(~np.isfinite(x))) if len(x) else 0.0})


if __name__ == "__main__":
    import subprocess

    from ..history.store import Layout
    from ..evaluation.p5a_protocol import (EXPECTED_TRACK_A,
                                           verify_locked_environment, verify_track_a_protocol)

    feature_path = Path("data/research/features/features_v1.parquet")
    manifest_path = Path("data/research/features/features_v1_manifest.json")
    summary_path = Path("artifacts/p5a/features_v1_summary.csv")
    annual_path = Path("artifacts/p5a/features_v1_missing_by_year.csv")
    verify_track_a_protocol()
    versions = verify_locked_environment()
    registry = Path("artifacts/p5/experiment_registry_v1.jsonl")
    run_id = "p5a-features-v1-r2"
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
    started = {"run_id": run_id, "status": "RUN_STARTED", "track": "A",
               "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "git_sha": git_sha, "protocol_sha256": EXPECTED_TRACK_A,
               "config": {"feature_definition_sha256": FEATURE_HASH,
                          "planned_outputs": [str(feature_path), str(manifest_path),
                                              str(summary_path), str(annual_path)]},
               "versions": versions}
    with registry.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(started, sort_keys=True) + "\n")
    try:
        manifest = build(Layout(Path("data/research")), Path("data/research/labels/labels_v1.parquet"),
                         Path("data/research/universe/universe_membership_v2.parquet"),
                         feature_path, manifest_path)
        write_summaries(feature_path, summary_path, annual_path)
        outputs = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (feature_path, manifest_path, summary_path, annual_path)}
        completed = {**started, "status": "RUN_COMPLETED",
                     "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "metrics": {"status": "PASS", "rows": manifest["rows"],
                                 "feature_definition_sha256": FEATURE_HASH},
                     "output_sha256": outputs}
        with registry.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(completed, sort_keys=True) + "\n")
        print(json.dumps(manifest, sort_keys=True))
    except Exception as exc:
        failed = {**started, "status": "RUN_COMPLETED",
                  "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "metrics": {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}}
        with registry.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(failed, sort_keys=True) + "\n")
        raise
