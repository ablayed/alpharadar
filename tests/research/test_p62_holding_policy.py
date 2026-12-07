import pytest

from src.research.p62 import synthetic_holding_policy as p


def test_one_step_horizon_matches_immediate_including_forced_exit():
    for fee in p.FEES:
        for sign in (-1, 1):
            for old in range(len(p.GRID)):
                for a in p.admissible(p.T - 1, sign, True, old, fee):
                    assert p.holding_score(p.T - 1, sign, 0, True, old, a, fee) == pytest.approx(
                        p.immediate(p.T - 1, sign, True, old, a, fee)
                    )


def test_cash_exit_cost_and_cash_at_no_position():
    assert p.holding_score(0, 1, 4, False, 2, 0, 9.0) == -9.0
    assert p.holding_score(0, 1, 4, False, 0, 0, 9.0) == 0.0


def test_common_information_excludes_realized_returns_and_future_regime():
    from random import Random

    left = next(p.paths(Random(12), 0.9, 0.9, True, 1))
    right = next(p.paths(Random(12), 0.9, 0.1, True, 1))
    cutoff = p.T // 2
    assert left[0][:cutoff] == right[0][:cutoff]

    def actions(states, returns):
        seen = []

        def record(*args):
            action = p.holding(*args)
            seen.append(action)
            return action

        p.replay(record, states, returns, 4.0)
        return seen

    assert actions(*left)[:cutoff] == actions(*right)[:cutoff]
    assert actions(*left) == actions(left[0], [0.0] * p.T)


def test_cost_hurdle_persistence_and_common_admissibility():
    assert p.holding_score(0, 1, 4, True, 0, 2, 4) > p.holding_score(0, 1, 2, True, 0, 2, 4)
    assert p.holding_score(0, 1, 4, True, 0, 2, 9) < p.holding_score(0, 1, 4, True, 0, 2, 4)
    for fee in p.FEES:
        for t in range(p.T):
            for sign in (-1, 1):
                for weak in (False, True):
                    for belief in range(len(p.PROBS)):
                        for old in range(len(p.GRID)):
                            assert p.holding(t, sign, belief, weak, old, fee) in p.admissible(
                                t, sign, weak, old, fee
                            )


def test_belief_is_causal_and_responds_to_observed_persistence():
    prefix = [1, -1, -1, 1]
    assert (
        list(p.build_inputs(prefix, True))
        == list(p.build_inputs(prefix + [1] * 6, True))[: len(prefix)]
    )
    stable = list(p.build_inputs([1] * 9, True))[-1][2]
    flipping = list(p.build_inputs([1, -1] * 5, True))[-1][2]
    assert p.PROBS[stable] > p.PROBS[flipping]


def test_terminal_liquidation_and_cash_accounting():
    assert p.accounting(p.T - 1, 1, 2, 8, 4) == (2.0, 8.0, 1.5)
    assert p.accounting(0, 0, 0, 8, 9) == (0.0, 0.0, 0.0)
    assert p.TRAIN_SEED != p.TEST_SEED
