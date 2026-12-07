"""Explicit local runner; requires the exact approved development gate and SHA."""

from datetime import UTC, datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent.parent
PRIOR = BASE.parent / "AlphaRadar-SyntheticReplay" / ".tmp"
MANIFEST = BASE.parent / "AlphaRadar-Valuation" / ".tmp" / "history-2025-approval-manifest.csv"
GATE_SHA = "9e0e55ebfe8d6d910bdbbbfcb5a490c1de6acaa81d2e00ef39113e7cd8c1f1c0"
EVIDENCE_SHA = "50a62c1685dd45290acc4582e73a85fdf56426e41e14c6794db07f38504f8f91"


def _checked(path, digest):
    if path.absolute() != path.resolve() or not path.is_file():
        raise RuntimeError("prior gate artifact missing or linked")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise RuntimeError("prior gate artifact changed")
    return data


def _encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def main(expected_sha):
    if Path.cwd().resolve() != BASE:
        raise RuntimeError("run in isolated allocation worktree only")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != expected_sha or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("exact clean allocation SHA required")
    target = BASE / ".tmp" / f"screen-allocation-{head[:12]}.json"
    if target.exists() or target.parent.resolve() != target.parent:
        raise RuntimeError("output exists or is linked")
    prior = json.loads(_checked(PRIOR / "AlphaRadar-2025-Quality-Gate.json", EVIDENCE_SHA))
    gate_file = PRIOR / "approved_history_gate.py"
    gate_text = _checked(gate_file, GATE_SHA)
    scope = importlib.util.module_from_spec(importlib.util.spec_from_file_location("approved_gate", gate_file))
    exec(compile(gate_text, str(gate_file), "exec"), scope.__dict__)
    sys.path.insert(0, str(BASE))
    from src.research.p62.allocation_ablation import run_allocation_ablation
    from src.research.p62.strategy_screen import ReplayBar

    summary, scoped = scope.run_gate(MANIFEST, BASE.parent.parent)
    if not summary["coverage_ready"] or summary != prior:
        raise RuntimeError("approved observation identity changed")
    bars = [
        ReplayBar(symbol, datetime.fromtimestamp(t / 1000, tz=UTC), opened, closed, volume)
        for symbol, observations in sorted(scoped.items())
        for t, (opened, closed, volume, available) in sorted(observations.items())
        if available == t + 4_500_000
    ]
    if len(bars) != sum(c["score"] + c["warmup"] for c in summary["by_symbol"].values()):
        raise RuntimeError("approved availability adapter mismatch")
    result = run_allocation_ablation(bars)
    encoded = _encode(result)
    if encoded != _encode(run_allocation_ablation(reversed(bars))):
        raise RuntimeError("allocation replay mismatch")
    evidence = {"exact_strategy_sha": head, "semantic_sha256": sha256(encoded.encode()).hexdigest(),
                "in_scope_bars": len(bars), "gate_artifact_sha256": EVIDENCE_SHA, "result": result}
    target.parent.mkdir(exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as out:
        out.write(_encode(evidence) + "\n")
    print(_encode({k: v for k, v in evidence.items() if k != "result"}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise RuntimeError("exact clean allocation SHA required")
    main(sys.argv[1])
