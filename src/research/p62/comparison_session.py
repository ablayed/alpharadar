"""One supervised, bounded capture for the frozen offline comparison."""
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import hashlib
import json
import os
import re
from time import monotonic, sleep as default_sleep

from .comparison import Frame, MAX_MINUTE_VOL, MOMENTUM_CANDLES, ROUND_TRIP_HURDLE, compare
from .market import Book, Candle, MarketError, check_book, check_history
from .paper import CLIP, CONFIG_ID, DEPTH_FRACTION, EXECUTION, SYMBOL
from .trial import TrialStop, _Guard, _normalized

MAX_CYCLES = 12
CADENCE = 65
INNER_SECONDS = 885
MAX_BOOK_READS = 3
READ_BUDGET = 10
MAX_MARK_READS = 3
MARK_DELAY_SECONDS = 1
MARK_WINDOW_SECONDS = 8
COMMON_MARK_UNITS = 2 * CLIP


def _utcnow():
    return datetime.now(UTC)


def _encode(value):
    def encode_one(obj):
        if is_dataclass(obj):
            return asdict(obj)
        if isinstance(obj, Decimal):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        raise TypeError(type(obj).__name__)
    return json.dumps(value, default=encode_one, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_encode(value).encode()).hexdigest()


def _write(path, value):
    # Exclusive + fsync. Any incomplete write remains visible and fails replay rather
    # than silently discarding or restarting part of the only authorized capture.
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(_encode(value) + "\n")
        output.flush()
        os.fsync(output.fileno())


def _read(path):
    if _normalized(path) != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("missing or invalid capture record")
    if path.stat().st_size > 2_000_000:
        raise ValueError("oversized capture record")
    raw = path.read_text(encoding="utf-8")
    value = json.loads(raw)
    if raw != _encode(value) + "\n":
        raise ValueError("noncanonical capture record")
    return value


def _config(commit_sha, cycles):
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise ValueError("exact comparison commit SHA required")
    if type(cycles) is not int or not 1 <= cycles <= MAX_CYCLES:
        raise ValueError("comparison cycle cap exceeded")
    return {
        "schema": "p62-btc-shared-comparison-v2", "commit_sha": commit_sha,
        "cycles": cycles, "symbol": SYMBOL, "venue": "Bitget public spot",
        "cadence_seconds": CADENCE, "inner_deadline_seconds": INNER_SECONDS,
        "maximum_execution_reads": MAX_BOOK_READS, "paper_policy": CONFIG_ID,
        "maximum_mark_reads": MAX_MARK_READS, "mark_retry_seconds": MARK_DELAY_SECONDS,
        "mark_window_seconds": MARK_WINDOW_SECONDS,
        "common_mark_depth_units": str(COMMON_MARK_UNITS),
        "momentum_candles": MOMENTUM_CANDLES, "momentum_hurdle": str(ROUND_TRIP_HURDLE),
        "momentum_volatility_cap": str(MAX_MINUTE_VOL),
        "variant_ids": [
            "cash", "btc-hold-0.001", "btc-hold-0.002", "p62-ewma",
            "cost-aware-momentum", "volatility-filtered-momentum",
            "original-btc-trend", "original-btc-50-200",
        ],
        "shadow_policy": "one-frame-frozen-state-flip-no-compounding",
        "execution_model": "independent-paper-portfolios-shared-top-of-book",
    }


def _observation(payload, cls):
    value = dict(payload)
    for key in ("event_at", "received_at", "available_at"):
        value[key] = datetime.fromisoformat(value[key])
    for key in set(value) - {"symbol", "event_at", "received_at", "available_at"}:
        if value[key] is not None:
            value[key] = Decimal(value[key])
    return cls(**value)


def _decode(value):
    return Frame(
        datetime.fromisoformat(value["at"]),
        tuple(_observation(c, Candle) for c in value["candles"]),
        tuple(_observation(b, Book) for b in value["execution_books"]),
        datetime.fromisoformat(value["mark_at"]),
        _observation(value["mark_book"], Book) if value["mark_book"] is not None else None,
    )


def _try(guard, call):
    try:
        return guard.action(call, SYMBOL, budget=READ_BUDGET), None
    except MarketError as exc:
        if exc.reason in {"market-invalid-clock", "market-schema", "market-conflicting-candle",
                          "market-unsupported-symbol"}:
            raise TrialStop("comparison-" + exc.reason) from exc
        return None, exc.reason


def _wait_until(guard, at):
    seconds = (at - guard.clock()).total_seconds()
    if seconds > 0:
        guard.sleep(seconds)


def _valuation(spot, guard, deadline, attempts):
    # A distinct request after the execution interval; never reuse an execution
    # quote to make a conveniently available mark. The local cap bounds attempt
    # starts and quote admission; the global watchdog bounds blocked I/O.
    _wait_until(guard, deadline + timedelta(milliseconds=10))
    cutoff = deadline + timedelta(seconds=MARK_WINDOW_SECONDS)
    reason = "valuation-window-expired"
    for _ in range(MAX_MARK_READS):
        if guard.clock() >= cutoff:
            break
        try:
            mark, reason = _try(guard, spot.top)
            observed = guard.clock()
        except TrialStop as exc:
            attempts.append(str(exc))
            raise
        if mark is not None:
            if mark.symbol != SYMBOL or mark.available_at > observed:
                attempts.append("invalid-valuation-quote-provenance")
                raise ValueError("invalid valuation quote provenance")
            reason = check_book(mark, observed)
            if reason is None and mark.event_at < deadline:
                reason = "pre-valuation-window-book"
            if reason is None and mark.bid_size * DEPTH_FRACTION < COMMON_MARK_UNITS:
                reason = "insufficient-common-valuation-depth"
        if reason is None and observed > cutoff:
            reason = "valuation-window-expired"
        attempts.append(reason or "accepted")
        if reason is None:
            return mark, observed, None, attempts
        if observed + timedelta(seconds=MARK_DELAY_SECONDS) >= cutoff:
            break
        if len(attempts) < MAX_MARK_READS:
            guard.sleep(MARK_DELAY_SECONDS)
    return None, guard.clock(), reason, attempts


def _frame(spot, guard, mark_attempts):
    candles, feed_reason = _try(guard, spot.candles)
    decision = guard.clock()
    candles = tuple(candles or ())
    if any(c.symbol != SYMBOL or c.available_at > decision for c in candles):
        raise ValueError("invalid candle observation provenance")
    diagnostics = {
        "feed_reason": feed_reason or check_history(candles, decision, required=MOMENTUM_CANDLES),
        "execution_reads": [], "mark_reason": None,
    }
    eligibility = decision + EXECUTION.delay
    deadline = eligibility + EXECUTION.gap_limit
    books = {}
    _wait_until(guard, eligibility)
    for _ in range(MAX_BOOK_READS):
        if guard.clock() > deadline:
            break
        book, reason = _try(guard, spot.top)
        observed = guard.clock()
        if book is not None:
            if book.symbol != SYMBOL or book.available_at > observed:
                raise ValueError("invalid execution quote provenance")
            reason = check_book(book, observed)
            if reason is None and book.event_at < eligibility:
                reason = "pre-eligibility-book"
            if reason is None and (book.available_at > deadline or observed > deadline):
                reason = "execution-window-expired"
            if reason is None and books.setdefault(book.available_at, book) != book:
                raise ValueError("conflicting execution observation")
        diagnostics["execution_reads"].append(reason or "accepted")
        if observed < deadline:
            guard.sleep(min(1, (deadline - observed).total_seconds()))
    mark, mark_at, mark_reason, mark_reads = _valuation(spot, guard, deadline, mark_attempts)
    diagnostics["mark_reason"] = mark_reason
    diagnostics["mark_reads"] = mark_reads
    return Frame(decision, candles, tuple(books[t] for t in sorted(books)), mark_at, mark), diagnostics


def verify_capture(output_dir):
    """Recheck immutable config, capture chain and exact deterministic replay."""
    folder = _normalized(output_dir)
    config = _read(folder / "config.json")
    if config != _config(config["commit_sha"], config["cycles"]):
        raise ValueError("capture config mismatch")
    seed = previous = _digest(config)
    frames, diagnostics = [], []
    names = sorted(folder.glob("frame-*.json"))
    if len(names) > config["cycles"]:
        raise ValueError("capture frame cap exceeded")
    for i, path in enumerate(names, 1):
        record = _read(path)
        if path.name != f"frame-{i:02d}.json" or record["index"] != i or record["previous"] != previous:
            raise ValueError("capture frame continuity failure")
        payload = {name: record[name] for name in ("index", "previous", "frame", "diagnostics")}
        if set(record) != {*payload, "sha256"} or _digest(payload) != record["sha256"]:
            raise ValueError("capture frame integrity failure")
        previous = record["sha256"]
        frames.append(_decode(record["frame"]))
        diagnostics.append(record["diagnostics"])
    report = json.loads(_encode(compare(frames)))
    if _encode(report) != _encode(compare(frames)):
        raise ValueError("comparison replay not reproducible")
    verified = {
        "completed_cycles": len(frames), "config_sha256": seed, "capture_sha256": previous,
        "report_sha256": _digest(report), "report": report, "diagnostics": diagnostics,
        "first_decision": None if not frames else frames[0].at.isoformat(),
        "last_mark_at": None if not frames else frames[-1].mark_at.isoformat(),
    }
    report_file = folder / "report.json"
    if report_file.exists():
        recorded = _read(report_file)
        if any(recorded.get(key) != value for key, value in verified.items()):
            raise ValueError("saved report disagrees with independently replayed capture")
        if recorded.get("stop_reason") == "completed" and len(frames) != config["cycles"]:
            raise ValueError("completed report has wrong captured cycle count")
    return verified


def capture_session(
    output_dir, *, commit_sha, spot, cycles=MAX_CYCLES,
    clock=_utcnow, sleep=default_sleep, steady_clock=monotonic,
):
    """Capture exactly one local supervised session; never resume an existing directory."""
    config = _config(commit_sha, cycles)
    guard = _Guard(clock, steady_clock, sleep, INNER_SECONDS)
    folder = _normalized(output_dir)
    folder.mkdir(exist_ok=False)
    _write(folder / "config.json", config)
    previous = _digest(config)
    reason = "completed"
    mark_attempts = []
    cycle = 0
    try:
        for i in range(1, cycles + 1):
            mark_attempts = []
            cycle = i
            if not guard.fits(35):
                raise TrialStop("comparison-time-limit")
            started = guard.clock()
            frame, diagnostics = _frame(spot, guard, mark_attempts)
            diagnostics["elapsed_ms"] = guard.elapsed_ms
            payload = {"index": i, "previous": previous, "frame": frame, "diagnostics": diagnostics}
            previous = _digest(payload)
            guard.action(_write, folder / f"frame-{i:02d}.json",
                         payload | {"sha256": previous}, budget=2)
            prefix = guard.action(verify_capture, folder, budget=2)
            if prefix["completed_cycles"] != i or prefix["capture_sha256"] != previous:
                raise ValueError("newly persisted frame did not reconcile")
            if i < cycles:
                _wait_until(guard, started + timedelta(seconds=CADENCE))
    except TrialStop as exc:
        reason = str(exc)
    except (OSError, ValueError):
        reason = "comparison-integrity-or-io-failure"
    verified = verify_capture(folder)
    output = {"mode": "supervised-paper-comparison", "stop_reason": reason,
              "elapsed_ms": guard.elapsed_ms, **verified}
    if cycle > verified["completed_cycles"] and mark_attempts:
        output["incomplete_cycle_mark_reads"] = {"cycle": cycle, "reasons": mark_attempts}
    _write(folder / "report.json", output)
    return output
