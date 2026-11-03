"""P4a verdict and plain-language power table."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..history.store import canonical_json, write_atomic
from ..history.verify import git_value, parse_test_output
from ..targets import labels as L
from ..validation import holdout as H
from . import registry as R

ARTIFACTS = Path("artifacts/p4a")
KNOWN_FAILURE = ["tests/test_llm.py::test_parse_llm_json_extracts_wrapped_array"]


def _load(path: Path) -> Any:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def baseline_table(cells: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, c in sorted(cells.items()):
        if c.get("status"):
            continue
        variant, hh, nn = key.split("/")
        pq_ = c["probability_quality"]["episodes_non_overlapping"]
        for b in ("B0", "B1", "B2", "B3_raw", "B3_cal"):
            rows.append({"variant": variant, "horizon_days": c["horizon"], "N": c["N"], "baseline": b,
                         "kind": "probability_quality_episodes", "log_loss": pq_[b]["log_loss"],
                         "brier": pq_[b]["brier"], "ece_p_up": pq_[b]["ece_p_up"], "rows": pq_[b]["rows"]})
        for sel, covs in c["selective_up"].items():
            for cov, cell in covs.items():
                ep = cell["episodes_non_overlapping"]
                rows.append({
                    "variant": variant, "horizon_days": c["horizon"], "N": c["N"],
                    "baseline": "B2" if sel == "B2" else "B3_cal", "kind": "selective_up_episodes",
                    "target_coverage": float(cov), "realised_coverage": cell["realised_coverage_episodes"],
                    "calls": ep["n_calls"], "precision": ep["precision"],
                    "date_matched_up_rate": ep["date_matched_up_rate"], "lift_date": ep["lift_date"],
                    "b2_predicted_up": ep["b2_predicted_up"], "lift_b2_pred": ep["lift_b2_pred"],
                    "hit_rate_positive": ep["hit_rate_positive"],
                    "classification": ep["classification_vs_date_matched"]})
    return rows


def quality_comparison(labels_path: Path) -> dict[str, Any]:
    d = L.load_labels(labels_path)
    scored = (d["reason"] == 0) & (d["censor"] == 0) & ~np.isnan(d["r"])
    ok, bad = scored & (d["quality"] == 0), scored & (d["quality"] != 0)

    def stats(m: Any) -> dict[str, Any]:
        if not m.any():
            return {"rows": 0}
        r, s = d["r"][m], d["sigma_past"][m]
        return {"rows": int(m.sum()), "sigma_past_mean": float(np.mean(s)),
                "sigma_past_median": float(np.median(s)), "abs_r_mean": float(np.mean(np.abs(r))),
                "abs_r_median": float(np.median(np.abs(r))), "r_mean": float(np.mean(r)),
                "r_std": float(np.std(r)), "r_quantiles_05_50_95": [float(x) for x in
                                                                    np.quantile(r, [0.05, 0.5, 0.95])]}

    return {"excluded_from_primary_scoring": stats(bad), "scored_rows": stats(ok),
            "excluded_by_code": {n: int(np.sum(scored & (d["quality"] == i)))
                                 for i, n in enumerate(L.QUALITY_CODES) if i}}


def plain_language(power: dict[str, Any]) -> str:
    lines = ["# What P5 can and cannot detect (power_v1)", "",
             "Paired lift = precision of the selected UP calls minus the date-matched realised UP rate, in "
             "percentage points. 'Smallest detectable' is the lift found in at least 80% of replicates at "
             "two-sided alpha 0.05, under the conditional null. Primary label, non-overlapping decisions.",
             "", "| Horizon | N | Coverage | Calls | Smallest detectable lift (pp) | Effective independent obs |",
             "|---|---|---|---|---|---|"]
    for key, cell in sorted(power.items()):
        if not key.startswith("primary"):
            continue
        _, hh, nn = key.split("/")
        for cov, v in sorted(cell.items()):
            mde = v.get("mde_paired_lift")
            neff = v.get("effective_independent_observations")
            lines.append(f"| {hh[1:]} d | {nn[1:]} | {float(cov):.0%} | {v.get('total_calls')} | "
                         f"{'above grid' if mde is None else f'{mde * 100:.1f}'} | "
                         f"{'n/a' if neff is None else f'{neff:.0f}'} |")
    lines += ["", "A lift smaller than the figure for its row is `INSUFFICIENT_EVIDENCE`, not 'the model "
              "failed'. A lift of the stated size or larger would be detected about four times in five."]
    return "\n".join(lines) + "\n"


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def p4a1_section(incomplete: list[str]) -> dict[str, Any]:
    """P4a.1 closure: single endpoint rule, protocol amendment, MDE consistency, absolute numbers,
    disputed-row sensitivity, the X-vs-B3 harness and the pre-registered P5 gate."""
    needed = ("mde_consistency.csv", "absolute_numbers.csv", "disputed_sensitivity.csv",
              "xvsb3_validation.json", "p5_gate_v1.json")
    missing = [n for n in needed if not (ARTIFACTS / n).exists()]
    if missing:
        incomplete.append("P4a.1 artifacts missing: " + ", ".join(missing))
        return {"status": "INCOMPLETE", "missing": missing}
    cons = _csv(ARTIFACTS / "mde_consistency.csv")
    absolute = _csv(ARTIFACTS / "absolute_numbers.csv")
    sens = _csv(ARTIFACTS / "disputed_sensitivity.csv")
    harness = _load(ARTIFACTS / "xvsb3_validation.json")
    gate = _load(ARTIFACTS / "p5_gate_v1.json")
    entries = R.read(ARTIFACTS / "experiment_registry.jsonl")
    amendments = [e for e in entries if e["config"].get("type") == "PROTOCOL_AMENDMENT"]
    if not 0.02 <= harness["equal_skill_null"]["rejection_rate_two_sided"] <= 0.09:
        incomplete.append("equal-skill null rejection rate outside [2%, 9%]")
    if not amendments:
        incomplete.append("the protocol amendment is not in the registry")
    return {
        "single_endpoint_rule": "valuation.label_endpoint_v2 (T78 reproduces every endpoint and code)",
        "protocol_amendment": amendments[-1]["config"] if amendments else None,
        "registry_configuration_entries": len(entries) - len(amendments),
        "mde_consistency": {
            "cells": len(cons),
            "flag_mde_differs_over_15pct": [c["cell"] for c in cons if c["flag_mde_differs_over_15pct"] == "True"],
            "flag_abs_skewness_over_0_5": [c["cell"] for c in cons if c["flag_abs_skewness_over_0_5"] == "True"],
            "pairing_gain_se_ratio_range": [min(float(c["pairing_gain_se_ratio"]) for c in cons),
                                            max(float(c["pairing_gain_se_ratio"]) for c in cons)]},
        "b3_absolute_numbers_cov10": [
            {k: r[k] for k in ("cell", "calls", "selected_up_precision", "date_matched_up_rate",
                               "unconditional_up_rate_eligible_rows", "class_share_up",
                               "class_share_sideways", "class_share_down")}
            for r in absolute if r["cell"].endswith("cov0.1")],
        "disputed_sensitivity": {
            "cells": len(sens),
            "classification_changes": [r["cell"] for r in sens if r["classification_changed"] == "True"],
            "max_abs_precision_difference": max(abs(float(r["precision_difference"])) for r in sens),
            "max_abs_lift_difference": max(abs(float(r["lift_difference"])) for r in sens)},
        "xvsb3_harness": harness, "p5_gate": gate,
    }


def cmd_verify(args: argparse.Namespace) -> int:
    repo = Path.cwd()
    incomplete: list[str] = []
    metrics = _load(ARTIFACTS / "baseline_metrics.json")
    power_file = _load(ARTIFACTS / "power_mde.json")
    spec = _load(ARTIFACTS / "label_spec_v1.json")
    folds = _load(ARTIFACTS / "folds_v1.json")
    summary = _load(ARTIFACTS / "labels_summary.json")
    proto = _load(ARTIFACTS / "holdout_protocol_v1.json")
    for name, value in (("baseline_metrics.json", metrics), ("power_mde.json", power_file),
                        ("label_spec_v1.json", spec), ("folds_v1.json", folds),
                        ("labels_summary.json", summary), ("holdout_protocol_v1.json", proto)):
        if value is None:
            incomplete.append(f"{name} missing")
    if incomplete:
        blocked: dict[str, Any] = {"status": "BLOCKED", "incomplete_steps": incomplete}
        write_atomic(Path(args.out) if args.out else ARTIFACTS / "P4A_VERDICT.json", canonical_json(blocked))
        return 1
    proto_sha = _sha(ARTIFACTS / "holdout_protocol_v1.json")
    if metrics["holdout_protocol_sha256"] != proto_sha:
        incomplete.append("holdout protocol hash changed after the evaluation started")
    access = H.access_count(ARTIFACTS / "holdout_access_log.jsonl")
    if access:
        incomplete.append(f"the holdout was opened {access} time(s)")
    audit_rows = list(csv.DictReader((ARTIFACTS / "label_audit_sample.csv").open(encoding="utf-8")))
    if any(r["recomputed_matches_labels_v1"] == "False" for r in audit_rows):
        incomplete.append("a hand-audit trace disagrees with labels_v1")
    cells = metrics["cells"]
    null_fpr: dict[str, Any] = {}
    null_b2: dict[str, Any] = {}
    mde_table: list[dict[str, Any]] = []
    out_of_bounds: list[str] = []
    for key, cell in sorted(power_file["cells"].items()):
        for cov, v in sorted(cell.items()):
            tag = f"{key}/cov{cov}"
            null_fpr[tag] = {"two_sided": v["fpr_two_sided"], "positive_side": v["fpr_positive_side"],
                             "replicates": v["replicates"]}
            null_b2[tag] = {"two_sided": v["fpr_b2_pred_comparator_two_sided"],
                            "positive_side": v["fpr_b2_pred_comparator_positive"]}
            mde_table.append({"cell": tag, "total_calls": v["total_calls"],
                              "mde_paired_lift": v["mde_paired_lift"],
                              "effective_independent_observations": v["effective_independent_observations"]})
            if not v["fpr_within_bounds"]:
                out_of_bounds.append(tag)
    if out_of_bounds:
        incomplete.append("conditional-null false-positive rate outside [2%, 9%]: " + ", ".join(out_of_bounds))
    rates = [x["two_sided"] for x in null_fpr.values()]
    registry_lines = R.read(ARTIFACTS / "experiment_registry.jsonl")
    p4a1 = Path(".tmp/p4a1_after_tests.txt").exists()
    before, after = (parse_test_output(Path(".tmp/p4a1_baseline_tests.txt" if p4a1 else ".tmp/p4a_baseline_tests.txt")),
                     parse_test_output(Path(".tmp/p4a1_after_tests.txt" if p4a1 else ".tmp/p4a_after_tests.txt")))
    section = p4a1_section(incomplete)
    if after is None:
        incomplete.append("post-change test run not recorded yet")
    known = bool(before and after and before["failed_ids"] == after["failed_ids"] == KNOWN_FAILURE)
    if after is not None and not known:
        incomplete.append("the known-failure set changed")
    write_atomic(ARTIFACTS / "power_plain_language.md", plain_language(power_file["cells"]).encode("utf-8"))
    quality = quality_comparison(Path("data/research/labels/labels_v1.parquet"))
    sensitivity = {}
    for key, c in sorted(cells.items()):
        if c.get("status") or "B3" not in c["selective_up"]:
            continue
        for cov, cell in c["selective_up"]["B3"].items():
            base = cell["episodes_non_overlapping"]
            alt = cell["sensitivity_including_disputed"]
            sensitivity[f"{key}/cov{cov}"] = {
                "primary_precision": base["precision"]["value"], "with_disputed_precision": alt["precision"]["value"],
                "primary_lift_date": base["lift_date"]["value"], "with_disputed_lift_date": alt["lift_date"]["value"]}
    limitations = [
        "Baseline results are a ruler, not a strategy; no economic claim is made.",
        "Development folds are not unseen: earlier projects inspected BTC daily history through 2026-02. "
        "The holdout and prospective logging after the freeze are the only unseen evidence.",
        "Daily and weekly metrics overlap in time; headline figures use non-overlapping episodes.",
        "A decision needs 91 contiguous daily reference prices and 200 days of BTC history; early dates "
        "are INSUFFICIENT_HISTORY and the first development test quarter is 2022-07.",
        "The label endpoint counts staleness in whole hour slots from t+h (decision at 00:15), which "
        "differs slightly from valuation.label_endpoint; the difference is tested and documented.",
        "Intervals are 95% bootstrap-standard-error intervals; a percentile interval was anti-conservative "
        "under the conditional null (up to 10%) and was replaced before the final run.",
        "Only the PRICE_DISPUTED days of P3b-3 and P3b-4 are known; other days may disagree with the "
        "official 1d archive.",
        "Rows are UNSCREENED; no Shariah screening.",
    ]
    verdict: dict[str, Any] = {
        "status": "BLOCKED" if incomplete else "PASSED_WITH_LIMITATIONS",
        "head_sha": git_value(repo, "rev-parse", "HEAD"), "branch": git_value(repo, "branch", "--show-current"),
        "label_spec_v1": {"sha256": spec["label_spec_sha256"], "file_sha256": _sha(ARTIFACTS / "label_spec_v1.json")},
        "split_protocol_v1": {"folds_sha256": folds["folds_sha256"],
                              "file_sha256": _sha(ARTIFACTS / "folds_v1.json")},
        "labels_v1": {"content_sha256": summary["labels_v1_sha256"], "rows": summary["labels_v1_rows"],
                      "censoring_by_code": summary["censoring_by_code"], "symbols": summary["symbols"]},
        "folds": {"development_folds": len(folds["folds"]),
                  "first_test_quarter": folds["folds"][0]["partitions"][3]["start"],
                  "last_test_quarter_end_exclusive": folds["folds"][-1]["partitions"][3]["end_exclusive"]},
        "holdout_locked": True, "holdout_protocol_sha256": proto_sha, "holdout_access_count": access,
        "folds_excluded_for_holdout": [e["fold"] for e in folds["folds_excluded_for_holdout"]],
        "asof_ineligible": summary["asof_ineligible_by_reason"],
        "evaluation_quality": {"exclusions_by_horizon": summary["evaluation_quality_by_code"],
                               "excluded_vs_scored": quality, "sensitivity_b3": sensitivity},
        "null_false_positive_rate": {"range": [min(rates), max(rates)], "by_cell": null_fpr},
        "null_false_positive_rate_b2_comparator": null_b2,
        "baseline_summary": baseline_table(cells), "mde_table": mde_table,
        "registry_entries": len(registry_lines),
        "tests_before": {k: before[k] for k in ("passed", "failed")} if before else None,
        "tests_after": {k: after[k] for k in ("passed", "failed")} if after else None,
        "known_failure_unchanged": known, "label_audit_rows": len(audit_rows),
        "p4a1": section, "limitations": limitations, "incomplete_steps": incomplete,
    }
    write_atomic(Path(args.out) if args.out else ARTIFACTS / "P4A_VERDICT.json", canonical_json(verdict))
    print(json.dumps({"status": verdict["status"], "incomplete": incomplete}))
    return 0 if verdict["status"] != "BLOCKED" else 1


