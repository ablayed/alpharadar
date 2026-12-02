import json

import pytest

from scripts.research.phase2_backtest import HOUR, Context
from scripts.research.shadow_comparison import (
    COSTS,
    DELAYS,
    RULES,
    _run,
    compare,
    main,
    rotation_target,
    synthetic_market,
)


def ctx(symbol, momentum, eligible=True):
    return Context(symbol, eligible, False, momentum, False)


def test_rotation_rank_ties_eligibility_and_cash_fallback():
    assert rotation_target([ctx("Z", 0.2), ctx("A", 0.2), ctx("M", 0.1)]) == "A"
    assert rotation_target([ctx("Z", 3, False), ctx("B", 0.2), ctx("A", 0.3)]) == "A"
    assert rotation_target([ctx("A", -0.01), ctx("B", -0.02)]) is None
    assert rotation_target([ctx("A", 0.2), ctx("B", 0.2)]) is None
    assert rotation_target([ctx("A", 0.2), ctx("B", 0.1, False)]) is None


def test_rebalance_costs_delay_and_cash_fallback():
    start, end = 0, 27 * HOUR
    prices = {s: dict.fromkeys(range(start, end + HOUR, HOUR), 100.0) for s in ("A", "B")}
    prices["A"][2 * HOUR] = 200.0
    panel = {
        "A": {HOUR: ctx("A", 0.2), 25 * HOUR: ctx("A", -0.1)},
        "B": {HOUR: ctx("B", 0.1), 25 * HOUR: ctx("B", -0.2)},
    }
    on_time = _run(prices, panel, "rotation", start, end, 15, 0)
    delayed = _run(prices, panel, "rotation", start, end, 15, 1)
    assert on_time.completed_trades == delayed.completed_trades == 1
    assert on_time.net_return == pytest.approx(0.9985 / 1.0015 - 1)
    assert delayed.net_return == pytest.approx(0.9985 / (2 * 1.0015) - 1)
    assert delayed.max_drawdown > 0.50
    assert delayed.exposure_share_by_coin == {"A": 1.0, "B": 0.0}
    assert delayed.peak_single_coin_equity_weight == pytest.approx(1.0)
    assert delayed.turnover > 0


def test_no_new_position_at_terminal_boundary_or_incomplete_cohort():
    prices = {s: dict.fromkeys(range(0, 4 * HOUR, HOUR), 100.0) for s in ("A", "B")}
    panel = {"A": {HOUR: ctx("A", 0.3)}, "B": {}}
    assert _run(prices, panel, "rotation", 0, 3 * HOUR, 15, 0).completed_trades == 0
    panel["B"][HOUR] = ctx("B", 0.1)
    assert _run(prices, panel, "rotation", 0, 3 * HOUR, 15, 2).completed_trades == 0


def test_comparison_books_and_cli(monkeypatch, capsys):
    data = synthetic_market()
    runs = compare(*data)
    assert len(runs) == len(RULES) * len(COSTS) * len(DELAYS)
    for key, score in runs.items():
        assert 0 <= score.max_drawdown <= 1
        assert 0 <= score.peak_single_coin_equity_weight <= 1
        if key.startswith("cash/"):
            assert score.net_return == score.turnover == score.completed_trades == 0
    assert runs["rotation/15bps/+0h"].completed_trades > 0
    assert runs["rotation/35bps/+0h"].net_return < runs["rotation/15bps/+0h"].net_return
    monkeypatch.setattr("sys.argv", ["shadow_comparison", "--synthetic"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "SYNTHETIC_ONLY_NO_PERFORMANCE_CLAIM"


def test_rejects_missing_valuation_hour():
    market, start, end = synthetic_market()
    market["FIXA"].pop(-2)
    with pytest.raises(ValueError, match="incomplete hourly inputs"):
        compare(market, start, end)


def test_rotation_does_not_churn_same_winner_and_switches_on_rebalance():
    end = 60 * HOUR
    prices = {s: dict.fromkeys(range(0, end + HOUR, HOUR), 100.0) for s in ("A", "B")}
    panel = {
        "A": {HOUR: ctx("A", 0.2), 25 * HOUR: ctx("A", 0.2), 49 * HOUR: ctx("A", 0.1)},
        "B": {HOUR: ctx("B", 0.1), 25 * HOUR: ctx("B", 0.1), 49 * HOUR: ctx("B", 0.3)},
    }
    scored = _run(prices, panel, "rotation", 0, end, 15, 0)
    assert scored.completed_trades == 2
    assert scored.net_return == pytest.approx((0.9985 / 1.0015) ** 2 - 1)
    assert scored.exposure_share_by_coin["A"] > scored.exposure_share_by_coin["B"] > 0


def test_development_cap_matches_passive_and_active_in_three_and_four_coin_books():
    for coins in (("A", "B", "C"), ("A", "B", "C", "D")):
        prices = {s: dict.fromkeys(range(0, 4 * HOUR, HOUR), 100.0) for s in coins}
        panel = {s: {HOUR: Context(s, True, True, 0.2 if s == "A" else 0.1, True)} for s in coins}
        fee = 0.0015
        debits = 0.25 * len(coins)
        passive = _run(prices, panel, "passive", 0, 3 * HOUR, 15, 2, 0.25)
        assert passive.turnover == pytest.approx(2 * debits / (1 + fee))
        assert passive.net_return == pytest.approx(debits * ((1 - fee) / (1 + fee) - 1))
        assert _run(prices, panel, "passive", 0, 3 * HOUR, 15, 0, 0.25) == passive
        breakout = _run(prices, panel, "breakout", 0, 3 * HOUR, 15, 0, 0.25)
        assert breakout.turnover == pytest.approx(passive.turnover)
        rotation = _run(prices, panel, "rotation", 0, 3 * HOUR, 15, 0, 0.25)
        assert rotation.turnover == pytest.approx(0.50 / (1 + fee))
        assert rotation.peak_single_coin_equity_weight < 0.251


def test_development_cap_allows_markup_but_does_not_increase_next_sale_proceeds_reentry():
    end = 27 * HOUR
    prices = {s: dict.fromkeys(range(0, end + HOUR, HOUR), 100.0) for s in ("A", "B")}
    prices["A"][25 * HOUR] = 200.0
    panel = {
        "A": {HOUR: ctx("A", 0.2), 25 * HOUR: ctx("A", 0.1)},
        "B": {HOUR: ctx("B", 0.1), 25 * HOUR: ctx("B", 0.2)},
    }
    prices["A"][24 * HOUR] = 200.0
    scored = _run(prices, panel, "rotation", 0, end, 15, 0, 0.25)
    assert scored.peak_single_coin_equity_weight > 0.39
    assert scored.turnover == pytest.approx((0.25 + 0.50 + 0.25 + 0.25) / 1.0015)
