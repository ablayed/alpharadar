"""Mandatory pre-claim readiness hook (name-only for protected inputs; never reads a protected value).

``run_checks`` is the readiness hook of the production context. It performs:
  * dry-loading of every frozen model/policy file and every frozen JSON input (development artifacts);
  * ``os.path.exists`` on file NAMES of the protected inputs (locked labels; BTCUSDT/ETHUSDT canonical
    partitions month=03..10) - never a size, stat of contents, open or footer read;
  * writability of the output directory, the claim location and the registry, with probes that leave
    nothing behind;
  * the fixed calendar, caps and configuration against the frozen spec and the amendment.
Every check returns a PASS/FAIL record; nothing raises.
"""
from __future__ import annotations

import inspect
import json
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..history.valuation import CENSOR_CODES_V2
from ..p5b import engine as E
from ..p5b import protocol as P
from . import constants as K
from . import ha as HA
from . import hb as HB
from .context import Check, Context
from .integrity import dataset_digest

PROTECTED_MONTHS = tuple(f"{m:02d}" for m in range(3, 11))       # month=03..10
RESULT_NAMES = tuple(f"holdout_{k}_{K.FREEZE_VERSION}.json" for k in ("HA", "HB", "summary", "gates")) + (
    "deficiency_record.json",)


def _check(name: str, ok: bool, detail: str = "") -> Check:
    return {"name": name, "status": "PASS" if ok else "FAIL", "detail": detail}


def _attempt(checks: list[Check], name: str, fn: Callable[[], str]) -> None:
    try:
        checks.append(_check(name, True, fn()))
    except Exception as exc:  # a failed check is a FAIL record, never an exception
        checks.append(_check(name, False, f"{type(exc).__name__}: {str(exc)[:240]}"))


def _probe_dir(directory: Path) -> str:
    """Create-write-fsync-delete a uniquely named file; nothing is left behind."""
    target = directory
    while not target.exists():
        target = target.parent
    probe = target / f".p5c_probe_{secrets.token_hex(8)}"
    fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    try:
        os.write(fd, b"probe\n")
        os.fsync(fd)
    finally:
        os.close(fd)
        probe.unlink()
    if probe.exists():
        raise RuntimeError("probe file was not removed")
    return f"writable ({'exists' if target == directory else 'parent ' + target.name})"


def _frozen_inputs(ctx: Context) -> str:
    models = HA.FrozenModels(ctx.root)                                    # model, metadata, B3
    policy = json.loads((ctx.root / K.TB1_POLICY).read_text("utf-8"))
    HB.verify_tb1_policy(policy)
    for rel in (K.SPEC_PATH, ctx.amendment_path, ctx.identity_record):
        json.loads((ctx.root / rel).read_text("utf-8"))
    hourly = json.loads((ctx.root / ctx.hourly_manifest).read_text("utf-8"))
    for sym in (E.BTC, E.ETH):
        if sym not in hourly["symbol_hashes"]:
            raise RuntimeError(f"no registered symbol hash for {sym}")
    if dataset_digest(hourly["symbol_hashes"]) != hourly["dataset_hash"]:      # else the bar gate would burn the claim
        raise RuntimeError("the registered dataset digest does not match the registered symbol hashes")
    identity = json.loads((ctx.root / ctx.identity_record).read_text("utf-8"))
    if len(str(identity["locked_file_content_sha256"])) != 64:
        raise RuntimeError("locked-file identity record has no table hash")
    return (f"models loaded ({models.booster.num_trees()} trees), TB1 policy verified, "
            f"{len(hourly['symbol_hashes'])} registered symbol hashes")


def _protected_names(ctx: Context) -> str:
    missing: list[str] = []
    if not os.path.exists(ctx.root / ctx.labels_locked):
        missing.append("locked label file")
    for sym in (E.BTC, E.ETH):
        base = ctx.root / ctx.layout.dataset_dir("candles_1h_v4") / f"symbol={sym}" / "year=2026"
        for month in PROTECTED_MONTHS:
            if not os.path.exists(base / f"month={month}" / "part.parquet"):
                missing.append(f"{sym} month={month}")
    if missing:
        raise RuntimeError("missing by name: " + ", ".join(missing))
    return "locked label file and BTCUSDT/ETHUSDT partitions month=03..10 exist (names only)"


def _output_dir(ctx: Context) -> str:
    present = [n for n in RESULT_NAMES if (ctx.root / ctx.out_dir / n).exists()]
    if present:
        raise RuntimeError("output files already exist: " + ", ".join(present))
    return _probe_dir(ctx.root / ctx.out_dir)


def _claim_location(ctx: Context) -> str:
    if (ctx.root / ctx.claim_path).exists():
        raise RuntimeError("a claim file already exists")
    return _probe_dir((ctx.root / ctx.claim_path).parent)


def _registry_appendable(ctx: Context) -> str:
    fd = os.open(ctx.root / ctx.registry, os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0))
    os.close(fd)                                                          # no byte is written
    return "registry opens for append"


def _calendar_caps_config(ctx: Context) -> str:
    spec = json.loads((ctx.root / K.SPEC_PATH).read_text("utf-8"))
    amend = json.loads((ctx.root / ctx.amendment_path).read_text("utf-8"))
    problems: list[str] = []

    def eq(label: str, left: Any, right: Any) -> None:
        if left != right:
            problems.append(f"{label}: {left!r} != {right!r}")

    eq("holdout window", spec["windows"]["holdout"], {"start": K.HOLDOUT_START.isoformat(), "end": K.HOLDOUT_END.isoformat()})
    eq("first Monday", K.FIRST_MONDAY.weekday(), 0)
    eq("last Monday", K.LAST_MONDAY.weekday(), 0)
    eq("episode rule", spec["ha"]["episode"]["rule"], f"(day - {K.day_idx(K.HOLDOUT_START)}) % 14 == 0")
    eq("H_B cap", spec["hb"]["bar_open_cap_exclusive"], f"{K.CAP_HB_MARKET.isoformat()}T00:00:00Z")
    eq("H_A feature cap", spec["ha"]["features"]["cap_bar_open_exclusive"], f"{K.CAP_HA_FEATURES.isoformat()}T00:00:00Z")
    eq("H_A outcome cap", spec["ha"]["label_maturity"]["outcome_tail_exclusive_bar_open"],
       f"{K.CAP_HA_OUTCOME.isoformat()}T00:00:00Z")
    eq("final mark", spec["hb"]["final_mark_asof"], K.FINAL_MARK_ASOF)
    eq("H_A alpha", spec["hypotheses"]["H_A"]["alpha_one_sided"], K.HA["alpha"])
    eq("H_B alpha", spec["hypotheses"]["H_B"]["alpha_one_sided"], K.HB["alpha"])
    eq("H_A bootstrap", (spec["ha"]["bootstrap"]["block_positions"], spec["ha"]["bootstrap"]["replicates"]),
       (K.HA["block_positions"], K.HA["replicates"]))
    eq("H_A seed", spec["ha"]["bootstrap"]["seed"], K.HA["seed_base"] + 1000 * K.HA["horizon"] + K.HA["universe_n"])
    eq("H_B bootstrap", (spec["hb"]["bootstrap"]["block_days"], spec["hb"]["bootstrap"]["replicates"],
                         spec["hb"]["bootstrap"]["seed"]), (K.HB["block_days"], K.HB["replicates"], K.HB["seed"]))
    eq("H_B capital", spec["hb"]["initial_capital_usdt"], K.HB["capital"])
    eq("coverage", spec["ha"]["thresholds"]["coverage"], K.HA["coverage"])
    eq("IMMATURE code", CENSOR_CODES_V2[HA.IMMATURE], "IMMATURE")
    eq("amendment lookbacks", amend["bar_coverage_gate"]["lookback_days"], {E.BTC: 260, E.ETH: 10})
    if "(E.BTC, 260), (E.ETH, 10)" not in inspect.getsource(HB.load_world):
        problems.append("H_B load_world no longer preloads BTC 260 d / ETH 10 d")
    eq("amendment spec hash", amend["spec_sha256_unchanged"], P.sha256_file(ctx.root / K.SPEC_PATH))
    if ctx.enforce_repo_cwd:
        P.verify_protocols()
    if problems:
        raise RuntimeError("; ".join(problems))
    return "window, caps, alphas, seeds, capital, lookbacks and spec/amendment hashes agree"


def run_checks(ctx: Context) -> list[Check]:
    """The mandatory readiness hook (``guard.is_production`` identifies it by this name)."""
    checks: list[Check] = []
    _attempt(checks, "frozen_models_policy_and_inputs_dry_load", lambda: _frozen_inputs(ctx))
    _attempt(checks, "protected_inputs_exist_by_name_only", lambda: _protected_names(ctx))
    _attempt(checks, "output_directory_writable_and_clean", lambda: _output_dir(ctx))
    _attempt(checks, "claim_location_writable", lambda: _claim_location(ctx))
    _attempt(checks, "registry_appendable", lambda: _registry_appendable(ctx))
    _attempt(checks, "calendar_caps_and_configuration", lambda: _calendar_caps_config(ctx))
    return checks
