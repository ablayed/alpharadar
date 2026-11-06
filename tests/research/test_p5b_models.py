"""T133, T134, T136, T137, T142 on synthetic data (plus B6 on the frozen real labels)."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from _p5b_helpers import day_of
from src.research.features.features_v1 import NAMES
from src.research.p5b import data as D
from src.research.p5b import engine as E
from src.research.p5b import final as FN
from src.research.p5b import models as MD
from src.research.p5b import protocol as P
from src.research.p5b import run as RN
from src.research.validation import folds as F
from src.research.validation.holdout import HoldoutLocked

START = day_of(2019, 1, 1)


def synthetic_views(seed: int = 0, n: int = 1400) -> D.Views:
    rng = np.random.default_rng(seed)
    days = np.arange(START, START + n, dtype=np.int64)
    x = rng.normal(size=(n, len(NAMES)))
    x[rng.random(n) < 0.05, 24] = np.nan            # incomplete inputs, as in the real volume features
    btc = pd.DataFrame(x, index=days, columns=list(NAMES))
    for column in ("relative_strength_btc_7d", "relative_strength_btc_28d", "relative_strength_btc_90d"):
        btc[column] = 0.0
    p_down = 1.0 / (1.0 + np.exp(-(1.2 * x[:, 2] - 1.0)))
    down = rng.random(n) < np.nan_to_num(p_down, nan=0.25)
    btc["lab_class"] = np.where(down, 0, rng.choice([1, 2], n)).astype(np.int8)
    btc["lab_reason"] = np.int8(0)
    btc["lab_censor"] = np.int8(0)
    btc["lab_quality"] = np.int8(0)
    btc["lab_r"] = rng.normal(size=n)
    eth = pd.DataFrame(rng.normal(size=(n, len(D.REL_FEATURES))), index=days, columns=list(D.REL_FEATURES))
    eth["rel_target"] = 0.03 * eth.iloc[:, 0] + 0.01 * rng.normal(size=n)
    eth["lab_reason"] = np.int8(0)
    eth["lab_censor"] = np.int8(0)
    eth["lab_quality"] = np.int8(0)
    eth["lab_r"] = rng.normal(size=n)
    return D.Views(days, btc, eth, {})


def fold_at(index: int, start: int) -> F.Fold:
    sizes = (500, 150, 70, 100)
    parts, cursor = [], start
    for name, size in zip(F.PARTITIONS, sizes, strict=True):
        parts.append(F.Partition(name, cursor, cursor + size))
        cursor += size
    return F.Fold(index, tuple(parts))


FOLD = fold_at(0, START)


# ----------------------------------------------------------------------------- tau / T133
def test_tau_uses_higher_quantile_of_scores_only() -> None:
    scores = np.linspace(0.1, 1.0, 10)
    tau = MD.tau_from_scores(scores)
    assert tau == float(np.quantile(scores, 0.70, method="higher")) == pytest.approx(0.8)
    assert tau in scores                                  # an observed score, never interpolated
    with pytest.raises(RuntimeError):
        MD.tau_from_scores(np.array([np.nan]))


def test_t133_tau_does_not_depend_on_selection_outcomes() -> None:
    views = synthetic_views()
    base = MD.fit_fold(views, FOLD)
    altered = synthetic_views()
    sel = F.purge(altered.days, FOLD.part("selection"))
    rng = np.random.default_rng(99)
    altered.btc.loc[sel, "lab_class"] = rng.integers(0, 3, int(sel.sum())).astype(np.int8)
    again = MD.fit_fold(altered, FOLD)
    assert again.tau["TB2"] == base.tau["TB2"]            # selection outcomes never reach TB2's tau
    x = views.btc[list(NAMES)].to_numpy(np.float64)
    eligible = F.purge(views.days, FOLD.part("selection")) & (views.btc["lab_reason"] == 0).to_numpy()
    booster = lgb.Booster(model_str=base.params["tb3"]["model_string"])
    best = base.params["tb3"]["best_iteration"]
    assert base.tau["TB3"] == MD.tau_from_scores(MD.booster_predict(booster, x[eligible], best))


# ----------------------------------------------------------------------------- T134
def test_t134_missing_rel_input_gives_no_signal_and_never_borrows_future_values() -> None:
    views = synthetic_views()
    base = MD.fit_fold(views, FOLD)
    test = FOLD.part("test")
    target_day = test.start + 20
    poisoned = synthetic_views()
    poisoned.eth.loc[target_day, D.REL_FEATURES[3]] = np.nan
    poisoned.eth.loc[target_day + 1 :, list(D.REL_FEATURES)] = 99.0   # a different future
    out = MD.fit_fold(poisoned, FOLD).forecast.set_index("day")["rel_pred"]
    ref = base.forecast.set_index("day")["rel_pred"]
    assert np.isnan(out.loc[target_day])
    assert E.rel_asset(float(out.loc[target_day])) == E.BTC
    earlier = out.index < target_day
    assert np.array_equal(out[earlier].to_numpy(), ref[earlier].to_numpy())   # no look-ahead
    assert base.detail["rel_missing_in_calendar"] == 0


@pytest.mark.skipif(not D.FEATURES_PATH.exists(), reason="frozen research data not available")
def test_b6_stored_relative_outcome_equals_asof_log_ratio_on_real_labels() -> None:
    views = D.build_views()
    assert views.checks["rel_target_vs_asof_log_ratio_max_abs_diff"] <= 1e-12
    assert views.checks["rel_target_rows_compared"] > 2000


# ----------------------------------------------------------------------------- T136
def test_t136_holdout_dates_and_label_maturity_are_refused() -> None:
    with pytest.raises(HoldoutLocked):
        D.H.assert_development_only(np.array([D.HOLDOUT_START]))
    FN.assert_no_holdout_label(np.array([D.HOLDOUT_START - 29]))
    with pytest.raises(RuntimeError):
        FN.assert_no_holdout_label(np.array([D.HOLDOUT_START - 28]))     # label matures on 2026-03-01
    late = synthetic_views()
    late_fold = fold_at(0, D.HOLDOUT_START - 700)
    with pytest.raises(HoldoutLocked):
        MD.fit_fold(D.Views(late.days + (D.HOLDOUT_START - 700 - START), late.btc.set_axis(
            late.days + (D.HOLDOUT_START - 700 - START)), late.eth.set_axis(
            late.days + (D.HOLDOUT_START - 700 - START)), {}), late_fold)


def test_t136_final_windows_and_no_selection_do_not_touch_the_holdout_plan() -> None:
    for name, (_, end) in FN.BOUNDARIES.items():
        assert end - F.EMBARGO_DAYS + D.HORIZON <= D.HOLDOUT_START, name
    manifest = FN.no_selection_manifest({"status": "NO_ELIGIBLE_TRACK_B_CANDIDATE"})
    assert manifest["status"] == "NO_SELECTION" and manifest["deployable_track_b_policy"] is None
    assert manifest["holdout_protocol_modified"] is False
    assert manifest["holdout_protocol_sha256"] == P.EXPECTED_HOLDOUT == P.sha256_file(P.HOLDOUT_PROTOCOL)
    plan = json.loads(P.HOLDOUT_PROTOCOL.read_text("utf-8"))
    assert [h["track"] for h in plan["hypotheses"]] == ["A", "B"]
    assert all(h["alpha"] == 0.025 for h in plan["hypotheses"])


def test_final_fit_writes_hashed_reloadable_models(tmp_path: Path) -> None:
    views = synthetic_views(n=1400)
    shifted = D.Views(views.days + (FN.BOUNDARIES["train"][0] - START),
                      views.btc.set_axis(views.days + (FN.BOUNDARIES["train"][0] - START)),
                      views.eth.set_axis(views.days + (FN.BOUNDARIES["train"][0] - START)), {})
    # keep the synthetic horizon inside the final windows; days beyond 2026-02 do not exist here
    result = FN.fit_final("TB5", shifted, tmp_path, register=False)
    manifest = result["manifest"]
    assert manifest["models_required"] == ["lightgbm", "rel"]
    assert all(P.sha256_file(Path(name)) == item["sha256"] for name, item in manifest["files"].items())
    assert manifest["reload_verification"]["tb3_lightgbm_final"]["reload_predictions_identical"]
    assert manifest["holdout_access"].startswith("NONE")
    assert (tmp_path / "tb2_logistic_final.json").exists() is False     # only the models TB5 needs


# ----------------------------------------------------------------------------- T137
def test_t137_purge_tail_is_forecast_but_never_trained_or_evaluated_on() -> None:
    views = synthetic_views()
    fit = MD.fit_fold(views, FOLD)
    test = FOLD.part("test")
    masks = MD.fold_masks(views.days, FOLD)
    tail = (views.days >= test.kept_end) & (views.days < test.end)
    assert tail.sum() == F.EMBARGO_DAYS
    assert not (masks.train & tail).any() and not (masks.selection & tail).any()
    assert not (masks.test_stat & tail).any() and (masks.test_calendar & tail).sum() == tail.sum()
    f = fit.forecast
    assert len(f) == test.end - test.start and f["purge_tail"].sum() == F.EMBARGO_DAYS
    assert f.loc[f["purge_tail"], "p_down_tb3"].notna().all()           # economic forecasts exist
    assert fit.detail["rows"]["test_statistical_days"] == test.kept_end - test.start
    # corrupting the tail (features and labels) leaves every fitted object and threshold unchanged
    other = synthetic_views()
    other.btc.loc[tail, list(NAMES)] = 50.0
    other.btc.loc[tail, "lab_class"] = 2
    again = MD.fit_fold(other, FOLD)
    assert again.params["tb2"] == fit.params["tb2"] and again.tau == fit.tau
    assert again.params["tb3"]["model_string"] == fit.params["tb3"]["model_string"]


def test_t137_degeneracy_population_excludes_the_tail() -> None:
    views = synthetic_views()
    fit = MD.fit_fold(views, FOLD)
    frame = fit.forecast.copy()
    frame.loc[~frame["purge_tail"], "p_down_tb3"] = 0.3                  # constant outside the tail
    frame.loc[frame["purge_tail"], "p_down_tb3"] = np.linspace(0.1, 0.9, int(frame["purge_tail"].sum()))
    assert RN.degeneracy_status("TB3", frame, [fit])["degenerate"]      # tail variation is ignored
    frame2 = fit.forecast.copy()
    assert not RN.degeneracy_status("TB3", frame2, [fit])["degenerate"]


# ----------------------------------------------------------------------------- T142
def test_t142_fold_models_transforms_tau_and_rel_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    views = synthetic_views(n=1600)
    folds = [FOLD, fold_at(1, START + 100)]
    calls = {"ridge": 0}
    original = Ridge.fit

    def counting_fit(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls["ridge"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", counting_fit)
    fits = MD.fit_all_folds(views, folds)
    assert calls["ridge"] == len(folds)                                  # one REL fit per fold, reused
    forecasts = MD.assemble_forecasts(fits)
    x = views.btc[list(NAMES)].to_numpy(np.float64)
    labelled = D.labelled_mask(views.btc)
    complete = np.isfinite(x).all(axis=1)
    for fold, fit in zip(folds, fits, strict=True):
        masks = MD.fold_masks(views.days, fold)
        train = masks.train & labelled & complete
        params = fit.params["tb2"]
        scaler = StandardScaler().fit(x[train])                          # train-only standardisation
        assert np.allclose(params["scaler_mean"], scaler.mean_, atol=1e-12)
        coef = np.asarray(params["coef"])[0]
        sub = forecasts[forecasts["fold"] == fold.index]
        day = int(sub["day"].iloc[10])
        row = x[views.days == day][0]
        z = ((row - scaler.mean_) / scaler.scale_) @ coef + params["intercept"][0]
        got = float(sub["p_down_tb2"].iloc[10])
        if np.isfinite(row).all():
            assert got == pytest.approx(1.0 / (1.0 + np.exp(-z)), abs=1e-12)   # this fold's own model
        sel = masks.selection & (views.btc["lab_reason"] == 0).to_numpy() & complete
        scores = 1.0 / (1.0 + np.exp(-(((x[sel] - scaler.mean_) / scaler.scale_) @ coef + params["intercept"][0])))
        assert fit.tau["TB2"] == float(np.quantile(scores, 0.7, method="higher"))
    tables = E.SignalTables.from_forecasts(forecasts, np.full(10, 0.02), 0)
    assert tables.rel_pred is not None
    rel_day = int(forecasts["day"].iloc[40])
    tables_values = {c: tables.at("rel_pred", rel_day) for c in ("TB4", "TB5", "TB6")}
    assert len(set(tables_values.values())) == 1                          # TB4-TB6 share the same REL output


# ----------------------------------------------------------------------------- I21 abstention
def test_i21_tb2_abstains_when_a_fold_has_no_complete_case_selection_rows() -> None:
    views = synthetic_views()
    sel = F.purge(views.days, FOLD.part("selection"))
    views.btc.loc[sel, NAMES[24]] = np.nan                 # no complete-case selection row at all
    fit = MD.fit_fold(views, FOLD)
    assert fit.detail["tb2_status"] == "ABSTAIN_NO_COMPLETE_CASE_SELECTION_ROWS"
    assert fit.forecast["p_down_tb2"].isna().all() and fit.forecast["tau_tb2"].isna().all()
    assert fit.detail["tau_tb2"] is None
    assert fit.forecast["p_down_tb3"].notna().all()         # TB3 handles missing values natively
    assert not E.down_rule_allows_risk(float("nan"), float("nan"))
    again = MD.fit_fold(synthetic_views(), FOLD)
    assert again.detail["tb2_status"] == "OK" and again.forecast["p_down_tb2"].notna().any()


def test_i21_tb2_abstains_without_two_classes_in_complete_case_train_rows() -> None:
    views = synthetic_views()
    train = F.purge(views.days, FOLD.part("train"))
    views.btc.loc[train, "lab_class"] = 1                  # no DOWN example anywhere in train
    assert MD.fit_fold(views, FOLD).detail["tb2_status"] == "ABSTAIN_NO_TWO_CLASS_COMPLETE_CASE_TRAIN_ROWS"
