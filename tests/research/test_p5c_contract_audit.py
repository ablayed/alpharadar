"""Pre-commit label-maturity contract audit (fixtures only; no real protected file is opened).

Establishes by executing the real loaders on ARTIFICIAL partitions that (a) the H_B and H_A-feature
loaders never open a month=10 partition and never return a bar opening at or after the cap, and
(b) value_gate's IMMATURE rule is the only maturity condition and what else it treats as fatal."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from src.research.history.store import Layout
from src.research.history.valuation import CENSOR_CODES_V2, endpoint_slots_v2
from src.research.p5c import constants as K
from src.research.p5c import features as FE
from src.research.p5c import ha as HA
from src.research.p5c.access import AccessDenied, DataAccess, Mode, protected_read_trap

HOUR = 3_600_000


def _write(root: Path, symbol: str, year: int, month: int, start_slot: int, n: int) -> Path:
    path = root / "canonical" / "candles_1h_v4" / f"symbol={symbol}" / f"year={year}" / f"month={month:02d}" / "part.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    t = (start_slot + np.arange(n, dtype=np.int64)) * HOUR
    px = 100.0 + np.arange(n) * 0.01
    pq.write_table(pa.table({"open_time_utc": t, "open": px, "high": px, "low": px, "close": px,
                             "quote_volume": np.full(n, 1e6), "trade_count": np.full(n, 10.0)}), path)
    return path


@pytest.fixture
def fixture_layout(tmp_path: Path) -> tuple[Layout, Path, Path]:
    sep1 = K.slot_of(__import__("datetime").date(2026, 9, 1))
    sep = _write(tmp_path, "BTCUSDT", 2026, 9, sep1, 30 * 24)
    octo = _write(tmp_path, "BTCUSDT", 2026, 10, K.slot_of(K.CAP_HB_MARKET), 31 * 24)   # bars from 2026-10-01 00:00
    return Layout(tmp_path), sep, octo


def test_hb_loader_never_opens_october_and_never_returns_a_capped_bar(fixture_layout: tuple[Layout, Path, Path],
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    layout, sep, octo = fixture_layout
    opened: list[str] = []
    real = pq.read_table
    monkeypatch.setattr(pq, "read_table", lambda p, *a, **k: (opened.append(str(p)), real(p, *a, **k))[1])
    access = DataAccess(Mode.HOLDOUT, claim=object(), layout=layout)
    last_slot = (K.day_idx(K.HOLDOUT_END) + 1) * 24 - 1                 # 2026-09-30 23:00 (G2)
    series = access.load_market_series("BTCUSDT", "HB_MARKET", K.slot_of(K.CAP_HB_MARKET) - 40 * 24, last_slot)
    assert series is not None and int(series.hours.max()) == last_slot   # bar 2026-09-30 23:00 is the last
    assert str(sep) in opened and str(octo) not in opened               # the October partition is not opened
    # even if the bar at 2026-10-01 00:00 exists on disk, the frozen default cap would admit it:
    from src.research.economics import market as MK
    frozen_default = MK.load_market_series(layout, "BTCUSDT", (K.day_idx(K.HOLDOUT_END) + 1) * 24,
                                           K.slot_of(K.CAP_HB_MARKET) - 40 * 24)
    assert frozen_default is not None and int(frozen_default.hours.max()) == (K.day_idx(K.HOLDOUT_END) + 1) * 24
    assert str(octo) in opened                                           # ...which is exactly what the explicit cap avoids


def test_ha_feature_builder_lists_no_october_partition(fixture_layout: tuple[Layout, Path, Path]) -> None:
    layout, sep, octo = fixture_layout
    access = DataAccess(Mode.HOLDOUT, claim=object(), layout=layout)
    cap_day = K.day_idx(K.CAP_HA_FEATURES)
    hi = FE._ym(cap_day - 1)
    paths = FE._partition_paths(access, "BTCUSDT", (0, 0), hi)
    assert hi == (2026, 9) and str(sep) in paths and str(octo) not in paths
    with pytest.raises(AccessDenied):
        access.check_path(octo, "HA_FEATURES")                           # direct October access is refused


def test_outcome_tail_is_labels_only_and_never_reaches_features_or_h_b(fixture_layout: tuple[Layout, Path, Path]) -> None:
    layout, _sep, _octo = fixture_layout
    access = DataAccess(Mode.HOLDOUT, claim=object(), layout=layout)
    for role in ("HA_OUTCOME", "HB_MARKET", "HA_FEATURES"):
        with pytest.raises(AccessDenied):
            access.load_market_series("BTCUSDT", role, 0, K.slot_of(K.CAP_HA_OUTCOME) - 1)   # tail bars: no bar role
    from src.research.p5c.access import check_outcome_cap
    check_outcome_cap(np.array([K.slot_of(K.CAP_HA_OUTCOME) - 1]))
    with pytest.raises(AccessDenied):
        check_outcome_cap(np.array([K.slot_of(K.CAP_HA_OUTCOME)]))
    # the trap with a claim does not itself separate October (DataAccess/loader caps do): documented behaviour
    with protected_read_trap(Mode.HOLDOUT, claim=object()) as denied:
        pass
    assert denied == []


def _labels(censor_btc: int = 0, censor_other: int = 0, missing_btc_day: int | None = None,
            reason_other: int = 0) -> dict[str, Any]:
    first, last = K.day_idx(K.HOLDOUT_START), K.day_idx(K.HOLDOUT_END)
    days = list(range(first, last + 1))
    btc_days = [d for d in days if d != missing_btc_day]
    return {"day": np.array(btc_days + days), "symbol": np.array(["BTCUSDT"] * len(btc_days) + ["XUSDT"] * len(days)),
            "reason": np.array([0] * len(btc_days) + [reason_other] * len(days), dtype=np.int8),
            "censor": np.array([censor_btc] * len(btc_days) + [censor_other] * len(days), dtype=np.int8)}


FIRST, LAST = K.day_idx(K.HOLDOUT_START), K.day_idx(K.HOLDOUT_END)


def test_censor_code_inventory_and_gate_scope() -> None:
    assert CENSOR_CODES_V2 == ("", "CENSORED_BY_GAP", "CENSORED_END_OF_SERIES", "IMMATURE", "NO_DATA")
    assert HA.IMMATURE == CENSOR_CODES_V2.index("IMMATURE")


@pytest.mark.parametrize("code", [1, 2, 4])
@pytest.mark.parametrize("who", ["btc", "other"])
def test_censor_codes_1_2_4_are_never_fatal_for_any_symbol(code: int, who: str) -> None:
    labels = _labels(censor_btc=code) if who == "btc" else _labels(censor_other=code)
    gate = HA.value_gate(labels, FIRST, LAST)
    assert gate["ok"] and gate["deficiencies"] == [] and gate["immature_eligible_rows"] == 0
    assert gate["btc_rows_present_but_censored_informational"] == (214 if who == "btc" else 0)
    assert gate["missing_btc_days"] == []                      # present-but-censored is not a missing record


def _label_rows(censor_by_symbol: dict[str, int]) -> dict[str, Any]:
    syms = list(censor_by_symbol)
    n = len(syms) * 3
    out: dict[str, Any] = {"day": np.repeat(np.array([100, 101, 102]), len(syms)), "symbol": np.array(syms * 3),
                           "horizon": np.full(n, 14), "reason": np.zeros(n, dtype=np.int8),
                           "censor": np.array([censor_by_symbol[s] for s in syms] * 3, dtype=np.int8),
                           "r": np.full(n, 0.01), "class_primary": np.ones(n, dtype=np.int8),
                           "quality": np.zeros(n, dtype=np.int8), "in_top_50": np.ones(n, dtype=bool)}
    for k in ("r28", "r90", "z28", "btc_above_ma200", "btc_vol30", "qv30", "sigma_past"):
        out[k] = np.full(n, 0.1)
    return out


def test_censored_rows_of_any_symbol_never_enter_the_scored_population() -> None:
    from src.research.evaluation import run as RUN
    rows = RUN.rows_for(_label_rows({"BTCUSDT": 1, "AUSDT": 0, "BUSDT": 2, "CUSDT": 4}), 14, 100, "class_primary")
    assert sorted(set(rows["symbol"].tolist())) == ["AUSDT"]            # censor!=0 excluded even with a finite r
    assert len(rows["day"]) == 3


def test_ineligible_rows_follow_the_as_of_rule_and_do_not_count_as_immature() -> None:
    labels = _labels(censor_other=HA.IMMATURE, reason_other=1)          # IMMATURE only on non-eligible (reason!=0) rows
    gate = HA.value_gate(labels, FIRST, LAST)
    assert gate["ok"] and gate["immature_eligible_rows"] == 0
    from src.research.evaluation import run as RUN
    d = _label_rows({"AUSDT": 0, "BUSDT": 0})
    d["reason"] = np.array([0, 1] * 3, dtype=np.int8)                   # BUSDT not eligible as-of
    assert set(RUN.rows_for(d, 14, 100, "class_primary")["symbol"].tolist()) == {"AUSDT"}


def test_eligible_immature_and_missing_btc_record_still_fail_closed() -> None:
    immature = HA.value_gate(_labels(censor_other=HA.IMMATURE), FIRST, LAST)
    assert not immature["ok"] and immature["immature_eligible_rows"] == 214
    assert not HA.value_gate(_labels(censor_btc=HA.IMMATURE), FIRST, LAST)["ok"]
    missing = HA.value_gate(_labels(missing_btc_day=LAST), FIRST, LAST)
    assert not missing["ok"] and missing["missing_btc_days"] == [LAST]
    assert not HA.value_gate(_labels(missing_btc_day=FIRST), FIRST, LAST)["ok"]
    both = HA.value_gate(_labels(censor_btc=1, missing_btc_day=FIRST + 5), FIRST, LAST)
    assert not both["ok"] and both["btc_rows_present_but_censored_informational"] == 213    # reported, not the cause
    assert all("censored" not in d for d in both["deficiencies"])


def test_observed_rows_keep_the_quality_rule_and_the_full_scored_date_grid() -> None:
    import pandas as pd  # type: ignore[import-untyped]
    rng = np.random.default_rng(1)
    rows = [(d, f"S{i:02d}USDT", int(rng.integers(0, 3)), 0, round(float(rng.random()), 2), float(rng.random()))
            for d in range(20000, 20030) for i in range(10)]
    frame = pd.DataFrame(rows, columns=["day", "symbol", "y", "quality", "score_x", "score_b3"])
    frame.loc[frame.day == 20014, "quality"] = 2                         # an episode date with only disputed rows
    out = HA.evaluate_cell(frame, 0.5, 0.5, 20000)
    assert out["counts"]["episode_dates"] == 2                            # 20000 and 20028; 20014 is excluded
    assert out["bootstrap"]["grid_length"] == 30                          # the disputed date stays on the grid


def test_exact_october_14_boundary_passes_and_one_hour_short_fails() -> None:
    days = np.arange(FIRST, LAST + 1)
    slots = (days + 14) * 24 - 1
    last_authorised = int(slots[-1])                                       # bar opening 2026-10-13 23:00
    assert last_authorised == K.slot_of(K.CAP_HA_OUTCOME) - 1
    for global_last, expect_ok in ((last_authorised, True), (last_authorised - 1, False), (last_authorised + 500, True)):
        hours = np.arange(0, global_last + 1, dtype=np.int64)
        _eh, _ep, censor = endpoint_slots_v2(hours, np.ones(len(hours)), slots, int(hours[-1]))
        labels = {"day": np.concatenate([days, days]), "symbol": np.array(["BTCUSDT"] * len(days) + ["XUSDT"] * len(days)),
                  "reason": np.zeros(2 * len(days), dtype=np.int8), "censor": np.concatenate([censor, censor])}
        assert HA.value_gate(labels, FIRST, LAST)["ok"] is expect_ok


def test_frozen_sample_episode_and_paired_semantics_are_unchanged() -> None:
    import hashlib
    import inspect

    from src.research.evaluation import run as RUN
    from src.research.p5c import evaluate as EV
    rec = json.loads(K.CORRECTION_PATH.read_text("utf-8"))["unchanged_function_source_sha256"]
    objs = {"p5c.ha.evaluate_cell": HA.evaluate_cell, "p5c.ha.build_frame": HA.build_frame,
            "p5c.ha.tie_diagnostics": HA.tie_diagnostics, "p5c.ha._boundary_ties": HA._boundary_ties,
            "p5c.ha.endpoint_bar_open_slot": HA.endpoint_bar_open_slot, "p5c.ha.FrozenModels": HA.FrozenModels,
            "p5c.evaluate.overall": EV.overall, "evaluation.run.rows_for": RUN.rows_for}
    assert set(objs) == set(rec)
    for name, obj in objs.items():
        assert hashlib.sha256(inspect.getsource(obj).encode()).hexdigest() == rec[name], name


def test_immature_is_global_and_only_a_missing_bar_inside_the_authorised_tail() -> None:
    slot_last = HA.endpoint_bar_open_slot(K.day_idx(K.HOLDOUT_END))              # 2026-10-13 23:00
    hours = np.arange(0, slot_last + 1, dtype=np.int64)
    close = np.ones(len(hours))
    days = np.array([K.day_idx(K.HOLDOUT_END) - 1, K.day_idx(K.HOLDOUT_END)])
    slots = (days + 14) * 24 - 1
    # global data ends exactly at the last authorised outcome bar: mature
    _eh, _ep, c_ok = endpoint_slots_v2(hours, close, slots, int(hours[-1]))
    assert c_ok.tolist() == [0, 0]
    # global data ends one hour earlier: only the last decision day becomes IMMATURE
    _eh, _ep, c_short = endpoint_slots_v2(hours[:-1], close[:-1], slots, int(hours[-2]))
    assert c_short.tolist()[1] == HA.IMMATURE
    # a symbol whose own series ended earlier is END_OF_SERIES while global data is mature
    own = hours[hours < slots[0] - 5]
    _eh, _ep, c_end = endpoint_slots_v2(own, close[:len(own)], slots, int(hours[-1]))
    assert c_end.tolist() == [2, 2] and HA.IMMATURE not in c_end.tolist()
