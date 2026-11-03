"""P4a.1 diagnostics: MDE consistency, absolute numbers, disputed-row sensitivity, the X-vs-B3
harness validation, the protocol amendment record and the pre-registered P5 gate.

Nothing here changes a P4a result: it recomputes diagnostics from the frozen folds and labels with
the same seeds, and reads ``baseline_metrics.json`` / ``power_mde.json`` unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..history.store import canonical_json, write_atomic
from . import baselines as B
from . import compare as C
from . import metrics as M
from . import registry as R
from . import run as RUN

Array = np.ndarray[Any, Any]
SKEW_FLAG = 0.5
MDE_FLAG = 0.15
MDE_Z = 2.8  # (1.96 + 0.84) for 80% power at two-sided 0.05


def skewness(values: Array) -> float:
    v = values[np.isfinite(values)]
    sd = float(np.std(v))
    if len(v) < 3 or sd == 0:
        return 0.0
    return float(np.mean(((v - v.mean()) / sd) ** 3))


def quantile_asymmetry(point: float, boot: Array) -> float:
    """((q97.5 - point) - (point - q2.5)) / (q97.5 - q2.5): 0 when the interval is symmetric."""
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    width = float(hi - lo)
    return 0.0 if width == 0 else float(((hi - point) - (point - lo)) / width)


def consistency_row(
    cell: str, point: float, boot_paired: Array, boot_precision: Array, mde: float | None,
    dates_with_calls: int, selected_rows: int,
) -> dict[str, Any]:
    se = float(np.nanstd(boot_paired, ddof=1))
    se_unpaired = float(np.nanstd(boot_precision, ddof=1))
    approx = MDE_Z * se
    rel = None if mde is None or mde == 0 else (approx - mde) / mde
    skew = skewness(boot_paired)
    asym = quantile_asymmetry(point, boot_paired)
    return {
        "cell": cell, "dates_with_calls": dates_with_calls, "selected_rows": selected_rows,
        "bootstrap_se_paired_lift": se, "z2_8_x_se": approx, "mde_injection": mde,
        "relative_difference": rel,
        "flag_mde_differs_over_15pct": bool(rel is not None and abs(rel) > MDE_FLAG),
        "unpaired_se_precision_vs_fixed_base_rate": se_unpaired,
        "pairing_gain_se_ratio": None if se == 0 else se_unpaired / se,
        "paired_lift_skewness": skew, "quantile_asymmetry": asym,
        "flag_abs_skewness_over_0_5": bool(abs(skew) > SKEW_FLAG),
    }


def _cells() -> list[tuple[int, int]]:
    return [(h, n) for h in RUN.HORIZONS for n in RUN.NS]


def cmd_p4a1(args: argparse.Namespace) -> int:
    art = RUN.ARTIFACTS
    metrics = json.loads((art / "baseline_metrics.json").read_text("utf-8"))
    power = json.loads((art / "power_mde.json").read_text("utf-8"))
    d = RUN.development_labels()
    folds = RUN.load_folds()
    consistency: list[dict[str, Any]] = []
    absolute: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    harness: dict[str, Any] = {}
    for h, n in _cells():
        rows = RUN.rows_for(d, h, n, "class_primary")
        fit = RUN.fit_and_predict(rows, folds)
        cat = fit["pooled"]
        idx = cat["idx"]
        day, y = rows["day"][idx], rows["y"][idx]
        r, ok = rows["r"][idx], rows["quality"][idx] == 0
        is_up = y == B.UP
        grid = np.unique(day)
        T = len(grid)
        date_pos = np.searchsorted(grid, day)
        rng = np.random.default_rng(RUN.SEEDS["bootstrap"] + 1000 * h + n)  # same stream as P4a
        w = M.block_weights(T, M.BLOCK_DAYS, RUN.BOOT_REPS, rng)
        episode = M.episode_mask(day, cat["fold_start"], h)
        masks = RUN.selector_masks(cat, fit)
        fit_all = RUN.fit_and_predict(rows, folds, train_on_all=True)
        assert np.array_equal(fit_all["pooled"]["idx"], idx)  # the scored test rows are unchanged
        masks_all = RUN.selector_masks(fit_all["pooled"], fit_all)
        base = episode & ok
        shares = {name: float(np.mean(y[base] == k)) for name, k in (("DOWN", 0), ("SIDEWAYS", 1), ("UP", 2))}
        for cov in B.COVERAGES:
            sel = masks[("B3", cov)]
            stats = M.date_stats(date_pos, T, sel, base, is_up, r > 0, cat["p2"][:, B.UP])
            point = M.lift_from_sums({k: v.sum() for k, v in stats.items()})
            boot = M.lift_from_sums({k: v.astype(float) @ w.astype(float) for k, v in stats.items()})
            pw = power["cells"][f"primary/h{h}/N{n}"][str(cov)]
            consistency.append(consistency_row(
                f"primary/h{h}/N{n}/cov{cov}", float(point["lift_date"]), boot["lift_date"],
                boot["precision"], pw["mde_paired_lift"], pw["dates_with_calls"], pw["total_calls"]))
            cell = metrics["cells"][f"primary/h{h}/N{n}"]["selective_up"]["B3"][str(cov)]
            ep = cell["episodes_non_overlapping"]
            st_all = M.date_stats(date_pos, T, masks_all[("B3", cov)], base, is_up, r > 0,
                                  fit_all["pooled"]["p2"][:, B.UP])
            alt = M.bootstrap_lift(st_all, w)
            sens_rows.append({
                "cell": f"primary/h{h}/N{n}/cov{cov}", "precision_primary": ep["precision"]["value"],
                "precision_disputed_in_training": alt["precision"]["value"],
                "precision_difference": alt["precision"]["value"] - ep["precision"]["value"],
                "lift_primary": ep["lift_date"]["value"], "lift_disputed_in_training": alt["lift_date"]["value"],
                "lift_difference": alt["lift_date"]["value"] - ep["lift_date"]["value"],
                "classification_primary": ep["classification_vs_date_matched"],
                "classification_disputed_in_training": alt["classification_vs_date_matched"],
                "classification_changed": ep["classification_vs_date_matched"]
                != alt["classification_vs_date_matched"],
                "disputed_rows_in_scored_test_episodes": int(((rows["quality"][idx] != 0) & episode).sum())})
            absolute.append({
                "cell": f"primary/h{h}/N{n}/cov{cov}", "calls": ep["n_calls"],
                "selected_up_precision": ep["precision"]["value"],
                "selected_up_precision_ci95": ep["precision"]["ci95"],
                "date_matched_up_rate": ep["date_matched_up_rate"]["value"],
                "unconditional_up_rate_eligible_rows": float(np.mean(is_up[base])),
                "class_share_up": shares["UP"], "class_share_sideways": shares["SIDEWAYS"],
                "class_share_down": shares["DOWN"], "lift_date": ep["lift_date"]["value"],
                "lift_date_ci95": ep["lift_date"]["ci95"]})
        if h == 14 and n == 100:  # the pre-registered primary comparison cell
            sel10 = masks[("B3", 0.10)] & base
            k_by_date = np.bincount(date_pos, weights=sel10.astype(float), minlength=T)
            keep = base
            dp = date_pos[keep]
            score_b3 = cat["p3cal"][:, B.UP][keep]
            w_val = M.block_weights(T, C.BLOCK, 400, np.random.default_rng(RUN.SEEDS["power"] + 77))
            harness = C.validate_harness(dp, T, is_up[keep], score_b3, k_by_date, w_val,
                                         np.random.default_rng(RUN.SEEDS["power"] + 78))
            harness["cell"] = "primary/h14/N100/cov0.1"
            # a real X-vs-B3 demonstration: B2 as X (it has no within-date information)
            score_b2 = cat["p2"][:, B.UP][keep]
            tie = np.random.default_rng(RUN.SEEDS["power"] + 79).random(int(keep.sum()))
            harness["demonstration_b2_as_x"] = {
                "controlled": C.controlled(dp, T, is_up[keep], score_b2, score_b3, k_by_date, w_val, tie),
                "natural": C.natural(dp, T, is_up[keep], masks[("B2", 0.10)][keep],
                                     masks[("B3", 0.10)][keep], w_val)}
    _write_csv(art / "mde_consistency.csv", consistency)
    _write_csv(art / "absolute_numbers.csv", absolute)
    sens = sens_rows
    _write_csv(art / "disputed_sensitivity.csv", sens)
    write_atomic(art / "xvsb3_validation.json", canonical_json(harness))
    gate = _gate()
    write_atomic(art / "p5_gate_v1.json", canonical_json(gate))
    entry = amendment_entry(art)
    written = R.append(art / "experiment_registry.jsonl", [entry])
    print(json.dumps({"consistency_rows": len(consistency), "flags_mde": sum(
        1 for c in consistency if c["flag_mde_differs_over_15pct"]), "flags_skew": sum(
        1 for c in consistency if c["flag_abs_skewness_over_0_5"]), "classification_changes": sum(
        1 for s in sens if s["classification_changed"]), "amendment_written": written}))
    return 0


def _flat(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[f"{k}_lo"], out[f"{k}_hi"] = v
        else:
            out[k] = v
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    flat = [_flat(r) for r in rows]
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(flat[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flat)
    write_atomic(path, buffer.getvalue().encode("utf-8"))


def _gate() -> dict[str, Any]:
    n_entries = len(R.read(RUN.ARTIFACTS / "experiment_registry.jsonl"))
    return {
        "gate": "p5_gate_v1", "pre_registered_in": "P4a.1, before any P5 model exists",
        "primary_comparison": {"horizon_days": 14, "N": 100, "target_coverage": 0.10,
                               "note": "results from other horizons do not move this choice"},
        "primary_test": "a model X must beat B3 in the controlled comparison (equal k per date), "
                        "after a Bonferroni correction using the registry count at the start of P5 "
                        "plus P5's own configurations",
        "co_primary_evidence": "natural-policy comparison (own frozen thresholds), reported alongside",
        "secondary": ["7-day and 28-day horizons", "N = 50", "coverages 5% and 20%"],
        "b2_role": "market-regime and timing diagnostic only; no within-date information by construction",
        "interval_method": "evaluation_v1.1: point +- 1.96 bootstrap standard errors, moving block "
                           "bootstrap over dates (block 28 days; 14 and 56 as sensitivity)",
        "interval_method_change_rule": "may change only in response to null-calibration evidence, "
                                       "never to real-data results; needs a registry amendment",
        "registry_entries_at_freeze": n_entries,
        "correction_example": C.bonferroni(0.05, max(n_entries, 1)),
    }


def amendment_entry(art: Path) -> dict[str, Any]:
    power = json.loads((art / "power_mde.json").read_text("utf-8"))
    final_rates = {f"{k}/cov{c}": v["fpr_two_sided"] for k, cell in power["cells"].items()
                   for c, v in cell.items()}
    percentile_rates = {  # first complete run (percentile intervals), recorded from its output
        "primary/h7/N100": [0.087, 0.086, 0.084], "primary/h7/N50": [0.082, 0.078, 0.073],
        "primary/h14/N100": [0.089, 0.077, 0.100], "primary/h14/N50": [0.071, 0.069, 0.080],
        "primary/h28/N100": [0.087, 0.081, 0.092], "primary/h28/N50": [0.086, 0.094, 0.086]}
    config = {
        "type": "PROTOCOL_AMENDMENT", "from": "evaluation_v1", "to": "evaluation_v1.1",
        "change": "interval method: percentile bootstrap -> point +- 1.96 bootstrap standard error",
        "trigger": "conditional-null false-positive rate above 9% under percentile intervals "
                   "(bounds 2%-9%); the earlier P4a text said one cell, the record shows three",
        "out_of_bounds_cells_under_percentile": {"primary/h14/N100/cov0.2": 0.100,
                                                 "primary/h28/N50/cov0.1": 0.094,
                                                 "primary/h28/N100/cov0.2": 0.092},
        "percentile_two_sided_rates_by_coverage_005_010_020": percentile_rates,
        "final_rates_under_se_interval_range": [min(final_rates.values()), max(final_rates.values())],
        "real_data_results_before_the_switch": "YES. A first complete evaluation with percentile "
            "intervals, and one earlier single-cell run (h28, N100), had been computed and displayed "
            "before the switch. The method was chosen by re-running only the conditional-null "
            "experiment (random selections, no real-data statistic) for percentile versus "
            "standard-error intervals; no real-data interval was compared to choose it.",
        "rule": "an interval method may change only in response to null-calibration evidence, "
                "never to real-data results",
    }
    return R.entry(config, metrics_sha256="amendment", versions={"evaluation": "evaluation_v1.1"},
                   seeds={}, status="PROTOCOL_AMENDMENT")
