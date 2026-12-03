"""Synthetic fixtures for the P5C-1c guard/launcher tests.

Every path lives under pytest's temporary directory. A tripwire (``p5c_tripwire``) fails any test that
reads the repository's real ``data/`` tree through pyarrow, creates the real claim, or changes the real
registry. No real holdout value is ever read.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from src.research.history.store import Layout, write_partitions
from src.research.p5c import amend as AM
from src.research.p5c import constants as K
from src.research.p5c import testing_api as TA
from src.research.p5c.context import Context
from src.research.p5c.integrity import dataset_digest
from src.research.targets.labels import table_hash

REPO = Path(__file__).resolve().parents[2]
REAL_DATA = (REPO / "data").resolve()
REAL_REGISTRY = REPO / K.REGISTRY
REAL_CLAIM = REPO / K.CLAIM_PATH
FIRST, LAST = K.day_idx(K.HOLDOUT_START), K.day_idx(K.HOLDOUT_END)
SYMS = ("AAAUSDT", "BTCUSDT", "ETHUSDT")
HOUR_MS = 3_600_000
REQ = {"start": "2026-03-01", "end": "2026-09-30"}
MANIFEST_CREATED = "2026-11-06T10:00:00Z"

LABEL_DTYPES: dict[str, str] = {
    "day": "int64", "symbol": "U", "horizon": "int16", "in_top_50": "bool", "qv30": "float64", "reason": "int8",
    "ref_price": "float64", "ref_hour": "int64", "sigma_past": "float64", "r28": "float64", "r90": "float64",
    "z28": "float64", "btc_available": "bool", "btc_above_ma200": "bool", "btc_vol30": "float64",
    "end_price": "float64", "end_hour": "int64", "censor": "int8", "r": "float64", "theta_primary": "float64",
    "class_primary": "int8", "theta_secondary": "float64", "class_secondary": "int8", "sign_r": "float64",
    "rel_outcome": "float64", "xs_rank": "float64", "mae": "float64", "mfe": "float64", "quality": "int8"}


def bar_rows(symbol: str, first_slot: int, last_slot: int, seed: int = 0,
             skip: Callable[[int], bool] | None = None) -> list[dict[str, Any]]:
    rng = np.random.default_rng(zlib.crc32(symbol.encode()) + seed)
    price = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, last_slot - first_slot + 2)))
    rows = []
    for i, slot in enumerate(range(first_slot, last_slot + 1)):
        if skip is not None and skip(slot):
            continue
        open_ms = slot * HOUR_MS
        rows.append({
            "exchange_symbol": symbol, "base_asset": symbol[:-4], "quote_asset": "USDT", "open_time_utc": open_ms,
            "close_time_utc": open_ms + HOUR_MS - 1, "duration_ms": HOUR_MS, "open": round(float(price[i]), 2),
            "high": round(float(price[i]) * 1.001, 2), "low": round(float(price[i]) * 0.999, 2),
            "close": round(float(price[i + 1]), 2),
            "volume": 10.0, "quote_volume": 5.0e7 + float(i % 7), "trade_count": 100, "taker_buy_base": 5.0,
            "taker_buy_quote": 500.0, "source_file": "synthetic.zip", "source_sha256": "0" * 64,
            "source_ts_unit": "ms", "parser_version": "synthetic", "quality_flags": "", "terminal_event_status": "",
            "reconciled_against": None})
    return rows


def label_columns(rows: list[tuple[int, str, int]], *, censor: Callable[[int, str, int], int] | None = None,
                  ) -> dict[str, np.ndarray[Any, Any]]:
    n = len(rows)
    rng = np.random.default_rng(7)
    cols: dict[str, np.ndarray[Any, Any]] = {}
    day = np.array([r[0] for r in rows], dtype=np.int64)
    horizon = np.array([r[2] for r in rows], dtype=np.int16)
    for name, dt in LABEL_DTYPES.items():
        if dt == "U":
            cols[name] = np.array([r[1] for r in rows])
        elif dt == "bool":
            cols[name] = np.ones(n, dtype=bool)
        elif dt.startswith("int"):
            cols[name] = np.zeros(n, dtype=dt)
        else:
            cols[name] = np.full(n, 0.01, dtype=dt)
    cols["day"], cols["horizon"] = day, horizon
    cols["end_hour"] = (day + horizon.astype(np.int64)) * 24 - 1
    cols["ref_hour"] = day * 24 - 1
    cols["r"] = rng.normal(0, 0.05, n)
    cols["class_primary"] = rng.integers(0, 3, n).astype(np.int8)
    cols["class_secondary"] = cols["class_primary"].copy()
    if censor is not None:
        cols["censor"] = np.array([censor(r[0], r[1], r[2]) for r in rows], dtype=np.int8)
    return cols


def default_label_rows() -> list[tuple[int, str, int]]:
    rows: list[tuple[int, str, int]] = []
    for sym in SYMS:
        for d in range(FIRST, LAST + 1):
            rows += [(d, sym, 14), (d, sym, 7)]
        rows += [(d, sym, 14) for d in range(LAST + 1, LAST + 6)]     # decision days AFTER the window
    return rows


@dataclass
class World:
    root: Path
    symbol_hashes: dict[str, str]

    @property
    def registry(self) -> Path:
        return self.root / "artifacts/p5/experiment_registry_v1.jsonl"

    @property
    def claim(self) -> Path:
        return self.root / K.CLAIM_PATH

    @property
    def out_dir(self) -> Path:
        return self.root / K.HOLDOUT_OUT

    @property
    def locked(self) -> Path:
        return self.root / "data/research/labels/labels_v1_holdout_locked.parquet"

    @property
    def layout(self) -> Layout:
        return Layout(self.root / "data/research")

    @property
    def hourly_manifest(self) -> Path:
        return self.root / "data/research/manifests/content/dataset_candles_1h_v4.json"

    @property
    def identity(self) -> Path:
        return self.root / "artifacts/p4a/holdout_protocol_v1.json"

    @property
    def manifest(self) -> Path:
        return self.root / "artifacts/p5c/holdout_model_manifest_vT.json"

    @property
    def amendment(self) -> Path:
        return self.root / K.SPEC_AMENDMENT_PATH

    def context(self, **over: Any) -> Context:
        args: dict[str, Any] = dict(registry=self.registry, claim_path=self.claim, out_dir=self.out_dir,
                                    layout=self.layout, labels_locked=self.locked,
                                    hourly_manifest=self.hourly_manifest, identity_record=self.identity,
                                    amendment_path=self.amendment)
        args.update(over)
        return TA.make_context(self.root, **args)

    # ---- (re)generation helpers used by the variants ------------------------------------------
    def rewrite_hourly_manifest(self) -> None:
        body = {"dataset": "candles_1h_v4", "dataset_hash": dataset_digest(self.symbol_hashes),
                "symbol_hashes": dict(sorted(self.symbol_hashes.items())), "row_count": 0}
        self.hourly_manifest.parent.mkdir(parents=True, exist_ok=True)
        self.hourly_manifest.write_text(json.dumps(body, sort_keys=True), "utf-8")

    def write_symbol(self, symbol: str, rows: list[dict[str, Any]]) -> None:
        shutil.rmtree(self.layout.dataset_dir("candles_1h_v4") / f"symbol={symbol}", ignore_errors=True)
        summary = write_partitions(self.layout, "candles_1h_v4", rows, prune=False)
        self.symbol_hashes[symbol] = summary["dataset_hash"]
        self.rewrite_hourly_manifest()

    def write_labels(self, cols: dict[str, np.ndarray[Any, Any]]) -> None:
        self.locked.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), self.locked)
        self.identity.parent.mkdir(parents=True, exist_ok=True)
        self.identity.write_text(json.dumps({"locked_file_content_sha256": table_hash(cols)}), "utf-8")

    def write_manifest(self) -> None:
        files = {}
        for rel in (K.SPEC_PATH, K.SPEC_AMENDMENT_PATH, K.MODEL_H14, K.META_H14, K.B3_H14, K.TB1_POLICY,
                    K.IDENTITY_RECORD, K.HOURLY_MANIFEST):
            p = self.root / rel
            files[str(rel).replace("\\", "/")] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        self.manifest.write_text(json.dumps({"created_utc": MANIFEST_CREATED, "environment": {}, "files": files}), "utf-8")
        self.seed_registry()                       # the registered freeze must follow the manifest hash

    def seed_registry(self, extra: list[dict[str, Any]] | None = None) -> None:
        """A fresh registry holding the registered freeze of the current manifest (+ any extra rows)."""
        freeze = {"run_id": "freeze", "status": "P5C_FREEZE_REGISTRATION", "config": {
            "manifest_path": str(self.manifest.relative_to(self.root)).replace("\\", "/"),
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "spec_path": str(K.SPEC_PATH).replace("\\", "/"),
            "spec_sha256": hashlib.sha256((self.root / K.SPEC_PATH).read_bytes()).hexdigest()}}
        rows: list[dict[str, Any]] = [{"run_id": "old", "status": "RUN_COMPLETED"}, freeze] + (extra or [])
        self.registry.parent.mkdir(parents=True, exist_ok=True)
        self.registry.write_bytes("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8"))

    def finalise(self) -> None:
        self.write_manifest()


def build_world(dest: Path) -> World:
    world = World(dest, {})
    for rel in (K.SPEC_PATH, K.MODEL_H14, K.META_H14, K.B3_H14, K.TB1_POLICY):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, target)
    world.amendment.parent.mkdir(parents=True, exist_ok=True)
    world.amendment.write_bytes(AM.amendment_bytes())
    long_first, tail_last = (FIRST - 261) * 24, (LAST + 1) * 24 + 47          # through 2026-10-02 (outcome-tail month)
    for sym in SYMS:
        first = long_first if sym != "AAAUSDT" else (FIRST - 30) * 24
        world.symbol_hashes[sym] = write_partitions(world.layout, "candles_1h_v4", bar_rows(sym, first, tail_last),
                                                    prune=False)["dataset_hash"]
    world.rewrite_hourly_manifest()
    world.write_labels(label_columns(default_label_rows()))
    world.finalise()
    return world


@pytest.fixture(scope="session")
def p5c_template_world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return build_world(tmp_path_factory.mktemp("p5c_template") / "w")


@pytest.fixture
def p5c_world(p5c_template_world: World, tmp_path: Path) -> World:
    dest = tmp_path / "w"
    shutil.copytree(p5c_template_world.root, dest)
    return World(dest, dict(p5c_template_world.symbol_hashes))


@pytest.fixture
def p5c_tripwire(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    reg_before = hashlib.sha256(REAL_REGISTRY.read_bytes()).hexdigest()
    hits: list[str] = []

    def under_real_data(path: Any) -> bool:
        try:
            p = Path(str(path))
            p = (p if p.is_absolute() else Path.cwd() / p).resolve()
        except Exception:
            return False
        return REAL_DATA in p.parents or p == REAL_DATA

    def wrap(name: str) -> Callable[..., Any]:
        real = getattr(pq, name)

        def inner(path: Any, *a: Any, **k: Any) -> Any:
            if under_real_data(path):
                hits.append(f"{name}:{path}")
                raise AssertionError(f"TRIPWIRE: {name} on the real data tree: {path}")
            return real(path, *a, **k)
        return inner

    for n in ("read_table", "ParquetFile", "read_metadata", "read_schema"):
        monkeypatch.setattr(pq, n, wrap(n))
    yield hits
    assert not hits, hits
    assert hashlib.sha256(REAL_REGISTRY.read_bytes()).hexdigest() == reg_before, "the real registry changed"
    assert not REAL_CLAIM.exists(), "the real claim exists"


def tree_state(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*")) if p.is_file()}
