"""T146-T151: shared evaluator, Track A/B inference, boundary semantics, hashes and versioning.

Tests marked ``artifact`` verify files produced by the freeze/rehearsal steps (H3/H4)."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from scipy.stats import norm  # type: ignore[import-untyped]

from src.research.evaluation import p5a_evaluate as PE
from src.research.evaluation import run as RUN
from src.research.evaluation.p5a_protocol import candidate_family
from src.research.p5b import stats as S
from src.research.p5c import constants as K
from src.research.p5c import evaluate as EV
from src.research.p5c import freeze as FZ
from src.research.p5c import ha as HA
from src.research.p5c import hb as HB
from src.research.p5c import rehearse as RH
from src.research.p5c.access import AccessDenied, Mode

ROOT = Path(__file__).resolve().parents[2]


def _load(path: Path) -> Any:
    assert path.exists(), f"{path} is missing; run the freeze/rehearsal steps first"
    return json.loads(path.read_text("utf-8"))


def _synthetic(n_days: int = 45, n_sym: int = 12, seed: int = 3, ties: bool = False,
               nan_share: float = 0.0, start: int = 20000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(start, start + n_days):
        for i in range(n_sym):
            sx = 0.3 if ties else round(float(rng.random()), 2)
            sb = float(rng.random())
            rows.append((d, f"S{i:02d}USDT", int(rng.integers(0, 3)), 0,
                         np.nan if (nan_share and rng.random() < nan_share) else sx, sb))
    return pd.DataFrame(rows, columns=["day", "symbol", "y", "quality", "score_x", "score_b3"])


# ---------------------------------------------------------------------------------------- T148
def test_t148_frozen_models_thresholds_and_order() -> None:
    models = HA.FrozenModels()
    meta = json.loads(K.META_H14.read_text("utf-8"))
    assert models.booster.num_trees() == 3 and models.booster.num_model_per_iteration() == 3
    assert meta["best_iteration"] == 1
    assert models.thr_x == meta["coverage_thresholds"]["0.1"] == pytest.approx(0.22826034624717878, abs=0)
    assert models.thr_b3 == pytest.approx(0.2379032535346, abs=1e-12)
    manifest = json.loads((ROOT / "artifacts/p5a/final/final_models_manifest_v1.json").read_text("utf-8"))
    sha = hashlib.sha256(K.MODEL_H14.read_bytes()).hexdigest()
    assert manifest["files"]["artifacts\\p5a\\final\\selected_lgb_l15_m1000_l20_raw_h14.txt"]["sha256"] == sha
    assert models.temperature == 1.0


def test_t148_shared_calculation_reproduces_frozen_p5a_primary_cell() -> None:
    cid = K.HA["candidate"]
    cfg = next(x["config"] for x in candidate_family() if x["candidate_id"] == cid)
    bl = pq.read_table(PE.RECON, columns=["variant", "horizon", "universe_n", "day", "symbol", "fold", "y",
                                          "quality", "p3cal_down", "p3cal_sideways", "p3cal_up", "forecast_kind"])
    sel = pc.and_(pc.equal(bl["variant"], "primary"), pc.and_(pc.equal(bl["horizon"], 14), pc.and_(
        pc.equal(bl["universe_n"], 100), pc.equal(bl["forecast_kind"], "P4A_PURGED_TEST"))))
    b = bl.filter(sel).to_pandas().rename(columns={"p3cal_up": "score_b3"})
    cand = pq.read_table(PE.PRED / f"{cid}.parquet").to_pandas()
    c = cand[(cand.horizon == 14) & (cand.universe_n == 100) & (cand.forecast_kind == "P4A_PURGED_TEST")
             ].rename(columns={"score_up": "score_x"})
    ref = PE._run_cell(cid, 14, 100, 0.10, cfg, b, c)
    xthr, bthr = PE._threshold_maps(cid, 14, 100)
    starts = {f.index: f.part("test").start for f in RUN.load_folds()}
    m = b.merge(c[["day", "symbol", "fold", "score_x"]], on=["day", "symbol", "fold"], how="left", validate="one_to_one")
    thr_x = np.array([xthr[int(f)]["0.1"] for f in m.fold], dtype=float)
    thr_b = np.array([bthr[int(f)]["0.1"] for f in m.fold], dtype=float)
    anchor = np.array([starts[int(f)] for f in m.fold])
    out = HA.evaluate_cell(m[["day", "symbol", "y", "quality", "score_x", "score_b3"]], thr_x, thr_b, anchor)
    assert out["controlled"]["lift"] == ref["controlled_lift"] and out["controlled"]["bootstrap_se"] == ref["controlled_se"]
    assert out["natural"]["lift"] == ref["natural_lift"] and out["natural"]["bootstrap_se"] == ref["natural_se"]
    assert out["p_joint"] == ref["p_joint"]
    assert out["bootstrap"]["seed"] == 20274201 and out["bootstrap"]["replicates"] == 1000
    assert out["bootstrap"]["block_positions"] == 28


def test_t148_identical_paired_populations_and_natural_abstention() -> None:
    frame = _synthetic(nan_share=0.25)
    out = HA.evaluate_cell(frame, 0.5, 0.5, 20000)
    counts = out["counts"]
    ep = frame[(frame.day - 20000) % 14 == 0]
    assert counts["episode_rows"] == len(ep)
    assert counts["paired_rows"] == int(np.isfinite(ep.score_x).sum()) < counts["episode_rows"]
    assert out["controlled"]["selected_candidate"] == out["controlled"]["selected_b3"]   # identical k per date
    assert counts["candidate_selected_natural"] <= counts["paired_rows"]               # NaN = abstention
    assert counts["scoreable_population_share"] < 1.0


def test_t148_d4_grid_is_full_scored_date_panel_before_the_episode_mask() -> None:
    frame = _synthetic(n_days=45)
    frame.loc[frame.day == 20003, "quality"] = 1            # a scored date with no quality-OK row
    out = HA.evaluate_cell(frame, 0.5, 0.5, 20000)
    assert out["bootstrap"]["grid_length"] == 45            # includes non-episode and disputed-only dates
    assert out["counts"]["episode_dates"] == 4              # days 0, 14, 28, 42
    assert out["bootstrap"]["seed"] == 20260101 + 1000 * 14 + 100
    assert (out["bootstrap"]["block_positions"], out["bootstrap"]["replicates"]) == (28, 1000)


@pytest.mark.parametrize("pc_,pn,reject", [(0.01, 0.20, False), (0.01, 0.02, True), (0.0249, 0.0249, True),
                                           (0.025, 0.01, False), (0.30, 0.01, False)])
def test_t148_joint_p_alpha_and_wording(monkeypatch: pytest.MonkeyPatch, pc_: float, pn: float, reject: bool) -> None:
    base = {"lift": 0.01, "bootstrap_se": 0.01, "diagnostic": None, "calls_per_selector": 1, "dates": 1,
            "selected_candidate": 1, "selected_b3": 1, "coverage_x_full_eligible": 0.1,
            "coverage_b3_full_eligible": 0.1, "calls_x": 1, "calls_b3": 1}
    monkeypatch.setattr(PE, "paired_controlled", lambda *a, **k: {**base, "p": pc_})
    monkeypatch.setattr(PE, "natural_comparison", lambda *a, **k: {**base, "p": pn})
    out = HA.evaluate_cell(_synthetic(), 0.5, 0.5, 20000)
    assert out["p_joint"] == max(pc_, pn)
    assert (out["decision"] == "REJECT_NULL") is reject
    if not reject:
        assert "not evidence of equivalence" in out["wording"]
    assert out["alpha_one_sided"] == 0.025


def test_t148_tie_regression_fixtures() -> None:
    frame = _synthetic(ties=True)                              # every candidate score identical (0.3)
    out = HA.evaluate_cell(frame, 0.3, 0.5, 20000)
    t = out["tie_diagnostics"]
    c = t["controlled_boundary_ties_candidate"]
    assert t["rows_exactly_at_natural_threshold_candidate"] == out["counts"]["episode_rows"]   # equality selects
    assert out["counts"]["candidate_selected_natural"] == out["counts"]["episode_rows"]
    assert c["dates_with_boundary_tie"] == c["dates_with_k_positive"] > 0
    assert c["selected_rows_affected_by_boundary_ties"] == c["selected_rows_total"]
    shuffled = frame.sample(frac=1.0, random_state=11).reset_index(drop=True)
    again = HA.evaluate_cell(shuffled, 0.3, 0.5, 20000)
    assert json.dumps(again, sort_keys=True) == json.dumps(out, sort_keys=True)     # row-order invariant
    assert t["tie_rule"] == K.TIE_RULE and t["realised_natural_coverage_candidate"] == 1.0


def test_t148_identical_scores_everywhere_select_everything_without_a_boundary_straddle() -> None:
    frame = _synthetic()
    frame["score_x"] = 0.3
    frame["score_b3"] = 0.3
    out = HA.evaluate_cell(frame, 0.3, 0.3, 20000)           # equality selects: k = every row
    c = out["tie_diagnostics"]["controlled_boundary_ties_candidate"]
    assert c["dates_with_boundary_tie"] == 0 and out["controlled"]["lift"] == 0.0
    assert out["tie_diagnostics"]["realised_natural_coverage_b3"] == 1.0


def test_t148_ties_resolved_by_symbol_order_not_by_input_order() -> None:
    from src.research.evaluation import compare as C
    day = np.zeros(6, dtype=np.int64)
    score = np.array([0.5, 0.5, 0.5, 0.5, 0.9, 0.1])
    mask = C.topk_mask(day, score, np.array([3]))
    assert mask.tolist() == [True, True, False, False, True, False]   # stable: earliest rows among ties


# ---------------------------------------------------------------------------------------- T149
def test_t149_monday_calendar_conventions() -> None:
    first, last = K.day_idx(K.HOLDOUT_START), K.day_idx(K.HOLDOUT_END)
    ms = HB.mondays(first, last)
    assert S.day_to_date(ms[0]) == K.FIRST_MONDAY and S.day_to_date(ms[-1]) == K.LAST_MONDAY
    assert len(ms) == 31 and K.FIRST_MONDAY.weekday() == 0 and K.LAST_MONDAY.weekday() == 0


@pytest.mark.parametrize("p,dd_t,dd_r,expect", [(0.01, 0.2, 0.2, (True, True, True)),
                                                 (0.01, 0.21, 0.2, (True, False, False)),
                                                 (0.03, 0.1, 0.2, (False, True, False)),
                                                 (0.025, 0.2, 0.2, (False, True, False)),
                                                 (1.0, 0.3, 0.2, (False, False, False))])
def test_t149_conditions_recorded_separately_and_both_required(p: float, dd_t: float, dd_r: float,
                                                              expect: tuple[bool, bool, bool]) -> None:
    assert HB.decide(p, dd_t, dd_r) == expect
    assert "Failing to reject is not evidence of no harm" in HB.WORDING_NON_REJECTION
    assert "does not claim statistically" in HB.WORDING_SUCCESS


def test_t149_paired_b13_bootstrap_and_p_value_recomputed_independently() -> None:
    rng = np.random.default_rng(5)
    n = 120
    days = np.arange(20000, 20000 + n + 1, dtype=np.int64)
    ref = 2000 * np.exp(np.cumsum(np.r_[0, rng.normal(0, 0.01, n)]))
    cand = 2000 * np.exp(np.cumsum(np.r_[0, rng.normal(0.0008, 0.01, n)]))
    stat = S.paired_b13(cand, ref, days)
    d = np.diff(np.log(cand)) - np.diff(np.log(ref))
    w = S.bootstrap_weights(n, 14, 1000, 20260303)
    boot = d @ w.astype(float) / n
    se = float(np.std(boot, ddof=1)) * 365
    assert stat["b13"] == pytest.approx(float(d.mean()) * 365, rel=1e-12)
    assert stat["bootstrap_se_annualised"] == pytest.approx(se, rel=1e-12)
    assert stat["p_one_sided_reference"] == pytest.approx(float(norm.sf(stat["b13"] / se)), rel=1e-12)
    assert (stat["block_days"], stat["replicates"], stat["seed"]) == (14, 1000, 20260303)


def test_t149_real_development_execution_and_accounting() -> None:
    from src.research.p5c.access import DataAccess
    access = DataAccess(Mode.REHEARSAL)
    res, runs, world = HB.run_hb(access, K.day_idx(K.REHEARSAL_START), K.day_idx(K.REHEARSAL_END))
    cal = res["calendar"]
    assert (cal["first_monday"], cal["last_monday"]) == ("2025-06-02", "2025-12-29")
    assert cal["final_mark_asof_utc"] == "2026-01-01T00:15:00Z" and cal["equity_days"] == 214
    for key in ("tb1", "btc_trend"):
        side = res[key]
        assert side["initial_equity"] == 2000.0 and side["ledger_reconciled"]
        assert side["min_cash"] >= -1e-9 and side["max_total_exposure"] <= 1 + 1e-9    # no deficit, no leverage
        assert side["max_relative_equity_error"] < 1e-9
    for name in ("TB1", "BTC-TREND"):
        for f in runs[name].ledger.fills:
            assert f.actual_slot >= f.intended_slot and (f.intended_slot - 1) % 24 == 0   # causal: next bar open
            assert ((f.intended_slot - 1) // 24 + 3) % 7 == 0                                # Monday decision
    assert res["decision"] in ("SUCCESS_BOTH_CONDITIONS", "NON_REJECTION_OR_GATE_FAILED")
    assert res["condition_p_below_alpha"] in (True, False) and "drawdown" in res
    assert res["b13"]["replicates"] == 1000 and res["b13"]["block_days"] == 14


def test_t149_tail_gate_flags_a_stranded_final_mark() -> None:
    class Stub:
        def __init__(self, ok: bool) -> None:
            self.ok = ok

        def asof(self, sym: str, day: int) -> tuple[float, int, bool]:
            return (1.0, 0 if self.ok else 99, not self.ok)

    class W:
        cfg = type("C", (), {"last_day": 20726})()

        def __init__(self, ok: bool) -> None:
            self.market = Stub(ok)

    assert HB.tail_gate(W(True))["ok"] is True       # type: ignore[arg-type]
    assert HB.tail_gate(W(False))["ok"] is False     # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------- T150
def test_t150_windows_episodes_and_boundaries() -> None:
    win = EV.windows(Mode.HOLDOUT)
    assert (win["first_day"], win["last_day"]) == (20513, 20726) and win["last_day"] - win["first_day"] + 1 == 214
    eps = [d for d in range(win["first_day"], win["last_day"] + 1) if (d - 20513) % 14 == 0]
    assert len(eps) == 16 and S.day_to_date(eps[0]).isoformat() == "2026-03-01"
    assert S.day_to_date(eps[-1]).isoformat() == "2026-09-27"
    assert K.day_idx(K.HOLDOUT_START) == 20513 == K.PROTECTED_FIRST_DAY


def test_t150_label_maturity_function_and_tail_cap() -> None:
    last_decision = K.day_idx(K.HOLDOUT_END)
    slot = HA.endpoint_bar_open_slot(last_decision)
    assert slot == K.slot_of(K.CAP_HA_OUTCOME) - 1                       # bar opening 2026-10-13 23:00
    assert HA.endpoint_bar_open_slot(last_decision + 1) >= K.slot_of(K.CAP_HA_OUTCOME)   # 10-01 is not authorised
    from src.research.targets import labels as L
    from src.research.targets import panel
    hours = np.arange(0, 24 * 400, dtype=np.int64)
    px = 100.0 + np.arange(len(hours)) * 0.01
    series = panel.Series("X", hours, px, px, px, px)
    d0, d1 = 100, 300
    ref = panel.reference(series, d0, d1)
    feats = panel.symbol_features(ref)
    lo, hi = panel.path_extremes(series, d0, d1)
    arr = L.endpoint_arrays(series, feats, 14, int(hours[-1]), lo, hi)
    assert np.array_equal(arr.end_hour, (np.arange(d0, d1 + 1) + 14) * 24 - 1)      # formula used by the gate


def _labels(days: range, immature: bool = False, missing: int | None = None) -> dict[str, Any]:
    ds = [d for d in days if d != missing]
    return {"day": np.array(ds * 2), "symbol": np.array(["BTCUSDT"] * len(ds) + ["ETHUSDT"] * len(ds)),
            "reason": np.zeros(2 * len(ds), dtype=np.int8),
            "censor": np.array([0] * len(ds) + [3 if immature else 0] * len(ds), dtype=np.int8)}


def test_t150_value_gate_fails_closed_on_missing_tail_or_dates() -> None:
    first, last = K.day_idx(K.HOLDOUT_START), K.day_idx(K.HOLDOUT_END)
    assert HA.value_gate(_labels(range(first, last + 1)), first, last)["ok"]
    assert not HA.value_gate(_labels(range(first, last + 1), missing=last), first, last)["ok"]      # last day absent
    assert not HA.value_gate(_labels(range(first, last + 1), missing=first), first, last)["ok"]     # first day absent
    assert not HA.value_gate(_labels(range(first, last + 1), immature=True), first, last)["ok"]     # tail missing
    assert not HA.value_gate(_labels(range(first, last)), first, last)["ok"]                        # shortened window


def test_t150_holdout_config_and_final_mark_boundary() -> None:
    first, last = K.day_idx(K.HOLDOUT_START), K.day_idx(K.HOLDOUT_END)
    with pytest.raises(ValueError):
        HB.make_config(Mode.REHEARSAL, first, last)                      # the frozen window guard stays in force
    with pytest.raises(AccessDenied):
        HB.make_config(Mode.HOLDOUT, first, last, claim=None)
    cfg = HB.make_config(Mode.HOLDOUT, first, last, claim=object())
    assert (cfg.first_day, cfg.last_day, cfg.capital) == (first, last, 2000) and cfg.fee == "kraken_entry"
    assert cfg.slippage_bps == 15 and cfg.fee_side == "taker"
    assert np.arange(cfg.first_day, cfg.last_day + 2)[-1] == K.day_idx(K.CAP_HB_MARKET)   # final mark 2026-10-01
    assert K.FINAL_MARK_ASOF == "2026-10-01T00:15:00Z"


# ---------------------------------------------------------------------------------------- T146
def test_t146_one_calculation_path_for_both_modes() -> None:
    for fn in (EV.evaluate_ha, EV.evaluate_hb):
        assert "Mode." not in inspect.getsource(fn)                      # no mode-dependent mathematics
    src = ast.parse(inspect.getsource(EV))
    calls = {n.name: [c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")
                      for c in ast.walk(n) if isinstance(c, ast.Call)]
             for n in src.body if isinstance(n, ast.FunctionDef)}
    assert "run_evaluation" in calls["rehearsal_main"] and "holdout_entrypoint" not in calls
    from src.research.p5c import runner as RN
    rcalls = {c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")
              for c in ast.walk(ast.parse(inspect.getsource(RN.run_and_record))) if isinstance(c, ast.Call)}
    assert {"evaluate_ha", "evaluate_hb", "overall"} <= rcalls          # the same frozen calculation functions
    assert "evaluate_ha" in calls["run_evaluation"] and "evaluate_hb" in calls["run_evaluation"]
    assert list(inspect.signature(EV.rehearsal_main).parameters) == ["out_dir"]      # no holdout option
    assert "Mode.HOLDOUT" not in inspect.getsource(RH)


def test_t146_run_evaluation_refuses_holdout_without_claim() -> None:
    with pytest.raises(PermissionError):
        EV.run_evaluation(Mode.HOLDOUT)


@pytest.mark.artifact
def test_t146_artifact_rehearsal_determinism_and_benchmark_identity() -> None:
    v = _load(K.OUT / f"rehearsal_verification_{K.FREEZE_VERSION}.json")
    assert v["evidence_label"] == "REHEARSAL_NOT_EVIDENCE" and v["pass"] is True
    assert v["deterministic_repeat"]["identical"] is True
    assert v["deterministic_repeat"]["first"] == v["deterministic_repeat"]["second"]
    ref = v["benchmark_reproduction"]
    assert ref["pass"] and ref["atol_usdt"] == 1e-9 and ref["origin"] == "2022-07-01"
    for run in ref["runs"].values():
        assert run["max_abs_equity_diff_overlap"] <= 1e-9 and run["fills_identical_to_saved"]
    assert ref["explicit_bar_cap_vs_frozen_default_loader_identical"] is True
    hb = _load(K.OUT / f"rehearsal_HB_{K.FREEZE_VERSION}.json")
    saved = pd.read_parquet(ROOT / "artifacts/p5b/daily_equity.parquet")
    june = saved[(saved.run == "BTC-TREND") & (saved.date == "2025-06-02")]["equity"].iloc[0]
    assert hb["tb1"]["initial_equity"] == 2000.0 and abs(june - 2000.0) > 1.0   # fresh start is never compared absolutely
    for name in tuple(f"rehearsal_{k}_{K.FREEZE_VERSION}.json" for k in ("HA", "HB", "summary")):
        assert _load(K.OUT / name)["evidence_label"] == "REHEARSAL_NOT_EVIDENCE"
    assert v["access"]["protected_value_reads"] == 0 and v["access"]["classifications_seen"] == ["DEVELOPMENT"]


# ---------------------------------------------------------------------------------------- T147/T151
def test_t147_registered_freeze_is_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = tmp_path / "r.jsonl"
    reg.write_text("", "utf-8")
    monkeypatch.setattr(K, "REGISTRY", reg)
    with pytest.raises(RuntimeError, match="not registered"):
        RH.registered_freeze()


@pytest.mark.artifact
def test_t147_artifact_hashes_registered_before_rehearsal_run_started() -> None:
    rows = [json.loads(x) for x in K.REGISTRY.read_text("utf-8").splitlines() if x.strip()]
    idx = {r.get("status", "") + ":" + r.get("run_id", ""): i for i, r in enumerate(rows)}
    reg_i, start_i = (idx[f"P5C_FREEZE_REGISTRATION:p5c1-freeze-{K.FREEZE_VERSION}"],
                      idx[f"RUN_STARTED:p5c1-rehearsal-{K.FREEZE_VERSION}"])
    assert reg_i < start_i
    assert rows[reg_i]["timestamp_utc"] <= rows[start_i]["timestamp_utc"]
    cfg = rows[reg_i]["config"]
    assert cfg["spec_sha256"] == hashlib.sha256(K.SPEC_PATH.read_bytes()).hexdigest()
    assert cfg["manifest_sha256"] == hashlib.sha256(K.MANIFEST_PATH.read_bytes()).hexdigest()
    assert rows[start_i]["config"]["manifest_sha256"] == cfg["manifest_sha256"]


def _runtime_closure() -> set[str]:
    code = ("import sys; import src.research.p5c.evaluate, src.research.p5c.rehearse, src.research.p5c.guard, "
            "src.research.p5c.freeze, src.research.p5c.readiness, src.research.p5c.open_holdout, "
            "src.research.p5c.runner, src.research.p5c.integrity, src.research.p5c.preclaim, "
            "src.research.p5c.opening, src.research.p5c.amend; "
            "print('\\n'.join(sorted(m.__file__ for m in sys.modules.values() "
            "if getattr(m, '__file__', None) and 'src' in m.__file__.replace('\\\\','/').split('/'))))")
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)}).stdout
    return {str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/") for p in out.split("\n") if p.strip()
            and str(Path(p).resolve()).startswith(str(ROOT))
            and "src/research" in str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")}


def test_t151_static_import_closure_covers_every_runtime_module() -> None:
    static = set(FZ.import_closure(FZ.entry_modules()))
    runtime = _runtime_closure()
    assert runtime and runtime <= static, sorted(runtime - static)
    for must in ("src/research/economics/sim.py", "src/research/economics/config.py",
                 "src/research/targets/labels.py", "src/research/features/features_v1.py",
                 "src/research/evaluation/p5a_evaluate.py", "src/research/p5b/stats.py",
                 "src/research/p5c/guard.py", "src/research/p5c/access.py"):
        assert must in static


def test_t151_new_manifest_versions_supersede_not_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    existing = tmp_path / "holdout_model_manifest_v1.json"
    existing.write_text("{}", "utf-8")
    monkeypatch.setattr(K, "MANIFEST_PATH", existing)
    with pytest.raises(RuntimeError, match="supersede"):
        FZ.write_manifest("0" * 64)
    assert existing.read_text("utf-8") == "{}"


@pytest.mark.artifact
def test_t151_artifact_manifest_hashes_coverage_and_no_cycles() -> None:
    manifest = _load(K.MANIFEST_PATH)
    for rel, entry in manifest["files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == entry["sha256"], rel
    assert _runtime_closure() <= set(manifest["files"])
    self_hash = hashlib.sha256(K.MANIFEST_PATH.read_bytes()).hexdigest()
    assert self_hash not in K.MANIFEST_PATH.read_text("utf-8")
    assert str(K.MANIFEST_PATH).replace("\\", "/") not in manifest["files"]
    assert "artifacts/p5/experiment_registry_v1.jsonl" not in manifest["files"]
    assert manifest["spec_sha256"] == hashlib.sha256(K.SPEC_PATH.read_bytes()).hexdigest()
    assert manifest["supersedes"]["manifest_sha256"] == hashlib.sha256(K.MANIFEST_V2_PATH.read_bytes()).hexdigest()
    assert manifest["supersedes"]["amendment_sha256"] == hashlib.sha256(K.SPEC_AMENDMENT_PATH.read_bytes()).hexdigest()
    assert "src/__init__.py" in manifest["files"] and str(K.SPEC_AMENDMENT_PATH).replace("\\", "/") in manifest["files"]
    assert manifest["frozen_models"]["track_b"]["REL"] == "NOT_USED_BY_SELECTED_CANDIDATE"
    assert manifest["frozen_models"]["track_b"]["tau"] == "NOT_USED_BY_SELECTED_CANDIDATE"
    spec = _load(K.SPEC_PATH)
    assert spec["windows"]["holdout"] == {"start": "2026-03-01", "end": "2026-09-30"}
    assert spec["ha"]["bootstrap"]["seed"] == 20274201 and spec["hb"]["bootstrap"]["seed"] == 20260303


@pytest.mark.artifact
def test_t151_artifact_changing_evaluation_code_invalidates_the_manifest(tmp_path: Path) -> None:
    from src.research.p5c import guard as G
    manifest = _load(K.MANIFEST_PATH)
    rel = "src/research/p5c/ha.py"
    copy_root = tmp_path / "repo"
    for r in manifest["files"]:
        if r.endswith((".parquet", ".txt")) or r == rel:
            continue
        (copy_root / r).parent.mkdir(parents=True, exist_ok=True)
        (copy_root / r).write_bytes((ROOT / r).read_bytes())
    small = {**manifest, "files": {r: e for r, e in manifest["files"].items()
                                   if (copy_root / r).exists() or r == rel}}
    (copy_root / rel).parent.mkdir(parents=True, exist_ok=True)
    (copy_root / rel).write_bytes((ROOT / rel).read_bytes() + b"# tampered\n")
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(small), "utf-8")
    with pytest.raises(G.OpeningRefused, match="hash mismatch"):
        G.verify_manifest(mp, copy_root)


@pytest.mark.artifact
def test_earlier_freezes_are_explicitly_superseded_and_history_retained() -> None:
    rows = [json.loads(x) for x in K.REGISTRY.read_text("utf-8").splitlines() if x.strip()]
    v1 = next(r["config"] for r in rows if r.get("run_id") == "p5c1-freeze-v1")
    v2 = next(r["config"] for r in rows if r.get("run_id") == "p5c1-freeze-v2")
    superseded = {r["config"]["superseded_manifest_sha256"] for r in rows if r.get("status") == "P5C_FREEZE_SUPERSEDED"}
    assert superseded == {v1["manifest_sha256"], v2["manifest_sha256"]}
    assert hashlib.sha256(K.MANIFEST_V1_PATH.read_bytes()).hexdigest() == v1["manifest_sha256"]   # retained unchanged
    assert hashlib.sha256(K.MANIFEST_V2_PATH.read_bytes()).hexdigest() == v2["manifest_sha256"]   # retained unchanged
    assert hashlib.sha256(K.SPEC_PATH.read_bytes()).hexdigest() == v1["spec_sha256"] == v2["spec_sha256"]   # spec preserved
    from src.research.p5c.guard import authoritative_freeze
    live = authoritative_freeze(K.REGISTRY)
    assert live is not None and live["manifest_path"].endswith("holdout_model_manifest_v3.json")
    assert live["manifest_sha256"] == hashlib.sha256(K.MANIFEST_PATH.read_bytes()).hexdigest()


@pytest.mark.artifact
def test_corrected_rehearsal_matches_previous_rehearsal_byte_for_byte() -> None:
    v = _load(K.OUT / f"rehearsal_verification_{K.FREEZE_VERSION}.json")["comparison_with_previous_rehearsal"]
    assert v["all_identical"] is True
    for key in ("HA", "HB", "summary"):
        assert ((K.OUT / f"rehearsal_{key}_{K.PREVIOUS_FREEZE_VERSION}.json").read_bytes()
                == (K.OUT / f"rehearsal_{key}_{K.FREEZE_VERSION}.json").read_bytes())
        assert (K.OUT / f"rehearsal_{key}_v1.json").read_bytes() == (K.OUT / f"rehearsal_{key}_{K.FREEZE_VERSION}.json").read_bytes()
