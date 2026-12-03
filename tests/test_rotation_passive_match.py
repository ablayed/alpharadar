import json
import subprocess
import sys

import pytest

from scripts.research.phase2_backtest import HOUR
from scripts.research.rotation_passive_match import DAY, compare, score, synthetic_market


def test_primary_passive_uses_same_delayed_entry_and_cap():
    prices = {s: {t: 100.0 for t in range(0, DAY + HOUR, HOUR)} for s in ("AAA", "BBB")}
    prices["AAA"][HOUR] = prices["BBB"][HOUR] = 101.0
    prices["AAA"][2 * HOUR] = prices["BBB"][2 * HOUR] = 104.0
    decisions = {HOUR: "AAA"}
    expected = 0.25 * ((100.0 / 104.0) * (1 - 0.0015) / (1 + 0.0015) - 1)
    for name in ("rotation", "cap_passive", "schedule_basket"):
        r = score(prices, decisions, name, 0, DAY, 15, 1)
        assert r.net_return == pytest.approx(expected)
        assert r.completed_positions == (1 if name == "rotation" else 2)
        assert 0 < r.mean_marked_exposure < 0.25


def test_schedule_respects_causal_cash_gate_and_never_uses_winner_name():
    end = 3 * DAY
    prices = {s: {t: 100.0 for t in range(0, end + HOUR, HOUR)} for s in ("AAA", "BBB")}
    prices["AAA"][2 * DAY + 3 * HOUR] = 120.0
    prices["BBB"][2 * DAY + 3 * HOUR] = 95.0
    decision = {HOUR: None, DAY + HOUR: "AAA", 2 * DAY + HOUR: None}
    other = {**decision, DAY + HOUR: "BBB"}
    first = score(prices, decision, "schedule_basket", 0, end, 35, 2)
    second = score(prices, other, "schedule_basket", 0, end, 35, 2)
    assert first == second
    assert first.completed_positions == 2
    assert first.peak_coin_weight < 0.16
    assert (
        score(prices, {k: None for k in decision}, "schedule_basket", 0, end, 35, 2).turnover == 0
    )


def test_rejects_missing_feature_context_and_never_shrinks_universe():
    m, start, end = synthetic_market()
    missing = dict(m)
    del missing[next(iter(m))]
    with pytest.raises(ValueError, match="fixed universe"):
        compare(missing, start, end)
    m = {s: [b for b in bars if b.ts >= start] for s, bars in m.items()}
    with pytest.raises(ValueError, match="incomplete context"):
        compare(m, start, end)


def test_synthetic_cli_is_not_prospective_evidence():
    out = subprocess.run(
        [sys.executable, "-m", "scripts.research.rotation_passive_match", "--synthetic"],
        text=True,
        capture_output=True,
        check=True,
    )
    r = json.loads(out.stdout)
    assert r["status"] == "SYNTHETIC_ONLY_NO_PROMOTION"
    assert r["protocol"]["start"] == "2027-04-01"
    assert r["protocol"]["end"] == "2027-07-01"
    assert len(r["full"]) == 24 and len(r["drop_one"]) == 4
    assert not r["paper_review_checks"]["at_least_20_primary_closed_positions"]
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [sys.executable, "-m", "scripts.research.rotation_passive_match"],
            text=True,
            capture_output=True,
            check=True,
        )
