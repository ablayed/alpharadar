"""Synthetic-only policy comparison; no IO except reporting."""

from functools import lru_cache
from random import Random
import math
import statistics


T = 20
GRID = (0.0, 0.5, 1.0)
FEES = (4.0, 9.0)
DOWNSIDE_WEIGHT = 0.25
MAX_STEP_DOWNSIDE = 14.0
TRAIN_PATHS = 16000
TEST_PATHS = 384
TRAIN_SEED, TEST_SEED = 2189, 7733
# Quantized probability that the currently observable directional signal repeats.
PROBS = (0.20, 0.35, 0.50, 0.65, 0.80)
SCENARIOS = (
    ("persistent weak", 0.91, 0.91, True),
    ("abrupt shift", 0.92, 0.18, False),
    ("noisy", 0.52, 0.52, False),
    ("fast flips", 0.16, 0.16, False),
)
TRAIN = ((0.85, 0.85, True), (0.85, 0.25, False), (0.45, 0.45, False), (0.24, 0.24, True))


def probabilities(sign, weak):
    # Same conditional payoff information for all policies. Actual outcome remains hidden.
    positive, negative = (10.0, 4.0) if weak else (16.0, 6.0)
    return ((positive * sign, 0.65), (-negative * sign, 0.35))


def belief_bits(transitions):
    # Beta(2,2) prior and rolling eight observed transitions; discretize before release.
    p = (2 + sum(transitions)) / (4 + len(transitions))
    return min(range(len(PROBS)), key=lambda i: (abs(PROBS[i] - p), i))


def build_inputs(signs, weak):
    past = ()
    previous = None
    for t, sign in enumerate(signs):
        if previous is not None:
            past = (*past[-7:], int(sign == previous))
        yield t, sign, belief_bits(past), weak
        previous = sign


def paths(rng, before, after, weak, n, *, change_at=T // 2):
    for _ in range(n):
        signal = rng.choice((-1, 1))
        signs, payoff = [], []
        for t in range(T):
            signs.append(signal)
            (first, p), (second, _) = probabilities(signal, weak)
            payoff.append(first if rng.random() < p else second)
            if rng.random() >= (before if t + 1 < change_at else after):
                signal *= -1
        yield tuple(build_inputs(signs, weak)), tuple(payoff)


def accounting(t, old, new, result, fee):
    one_way = abs(GRID[new] - GRID[old])
    forced_exit = GRID[new] if t == T - 1 else 0.0
    gross = GRID[new] * result
    net = gross - fee * (one_way + forced_exit)
    return net, gross, one_way + forced_exit


def utility(t, old, new, result, fee):
    net, gross, _ = accounting(t, old, new, result, fee)
    return net - DOWNSIDE_WEIGHT * max(0.0, -gross)


@lru_cache(None)
def admissible(t, sign, weak, old, fee):
    # Same absolute one-step loss budget, including forced exit; cash exit is always
    # feasible for the frozen fees and budget.
    return tuple(
        a
        for a in range(len(GRID))
        if all(
            accounting(t, old, a, r, fee)[0] >= -MAX_STEP_DOWNSIDE
            for r, _ in probabilities(sign, weak)
        )
    )


@lru_cache(None)
def immediate(t, sign, weak, old, new, fee):
    return sum(p * utility(t, old, new, r, fee) for r, p in probabilities(sign, weak))


def greedy(actions, score):
    return max(actions, key=lambda a: (score(a), -a))


def partial(t, sign, belief, weak, old, fee):
    # At most a half step toward the transparent target: persistence >= .50
    # with positive current signal; otherwise target cash. Same loss budget.
    target = 2 if sign > 0 and PROBS[belief] >= 0.5 else 0
    actions = tuple(a for a in admissible(t, sign, weak, old, fee) if abs(a - old) <= 1)
    # A forced risk-compliant exit may require more than a half step.
    return min(
        actions or admissible(t, sign, weak, old, fee),
        key=lambda a: (abs(a - target), abs(a - old), a),
    )


def myopic(t, sign, belief, weak, old, fee):
    return greedy(
        admissible(t, sign, weak, old, fee), lambda a: immediate(t, sign, weak, old, a, fee)
    )


@lru_cache(None)
def continuation(t, sign, belief, weak, old, fee):
    return (
        0.0
        if t == T
        else max(
            dp_score(t, sign, belief, weak, old, a, fee)
            for a in admissible(t, sign, weak, old, fee)
        )
    )


def dp_score(t, sign, belief, weak, old, action, fee):
    # Locally stationary forecast model (not true kernel): no future regime,
    # shift time or true transition probabilities; replan on each new belief.
    p = PROBS[belief]
    return (
        immediate(t, sign, weak, old, action, fee)
        + p * continuation(t + 1, sign, belief, weak, action, fee)
        + (1 - p) * continuation(t + 1, -sign, belief, weak, action, fee)
    )


def dynamic(t, sign, belief, weak, old, fee):
    return greedy(
        admissible(t, sign, weak, old, fee), lambda a: dp_score(t, sign, belief, weak, old, a, fee)
    )


def cash(t, sign, belief, weak, old, fee):
    return 0


def train(fee):
    nature, explore = Random(TRAIN_SEED), Random(TRAIN_SEED + 1)
    timing = Random(TRAIN_SEED + 2)
    q, visits = {}, {}
    for i in range(TRAIN_PATHS):
        # Stress tests retain their frozen midpoint; training does not share it.
        change_at = timing.randrange(1, T)
        states, returns = next(paths(nature, *TRAIN[i % len(TRAIN)], 1, change_at=change_at))
        old = 0
        epsilon = 0.65 - 0.52 * (i / TRAIN_PATHS)
        for k, (t, sign, belief, weak) in enumerate(states):
            state = (t, sign, belief, weak, old)
            actions = admissible(t, sign, weak, old, fee)
            choice = (
                explore.choice(actions)
                if explore.random() < epsilon
                else greedy(actions, lambda a: q.get((*state, a), 0.0))
            )
            target = utility(t, old, choice, returns[k], fee)
            if k + 1 < T:
                ns = states[k + 1]
                target += max(
                    q.get((*ns, choice, a), 0.0)
                    for a in admissible(ns[0], ns[1], ns[3], choice, fee)
                )
            key = (*state, choice)
            visits[key] = 1 + visits.get(key, 0)
            value = q.get(key, 0.0)
            q[key] = value + (target - value) / math.sqrt(visits[key])
            old = choice
    # Capture immutable action table, not trainable state; unseen cases fall back to cash.
    action_table = {}
    for t, sign, belief, weak, old, action in q:
        state = (t, sign, belief, weak, old)
        action_table[state] = greedy(
            admissible(t, sign, weak, old, fee), lambda a: q.get((*state, a), float("-inf"))
        )
    return lambda t, s, b, w, old, ignored_fee: action_table.get((t, s, b, w, old), 0)


def replay(policy, states, returns, fee):
    total = objective = turnover = exposure = peak = drawdown = 0.0
    old = 0
    for state, realised in zip(states, returns):
        t, signal, _, weak = state
        a = policy(*state, old, fee)
        assert a in admissible(t, signal, weak, old, fee)
        net, _, turns = accounting(t, old, a, realised, fee)
        total += net
        objective += utility(t, old, a, realised, fee)
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
        turnover += turns
        exposure += GRID[a]
        old = a
    return total, objective, turnover, exposure / T, drawdown


# Fixed before evaluation: a four-step aim, with uncertainty shrinking the
# observed repeat probability 25% toward no directional persistence.
HOLDING_STEPS = 4
PERSISTENCE_SHRINK = 0.25


def holding_score(t, sign, belief, weak, old, action, fee):
    """Score a target held for up to H steps, reserved liquidation included."""
    horizon = min(HOLDING_STEPS, T - t)
    if horizon <= 0:
        raise ValueError("decision is outside the episode")
    weight = GRID[action]
    repeat = 0.5 + (1.0 - PERSISTENCE_SHRINK) * (PROBS[belief] - 0.5)
    decay = 2.0 * repeat - 1.0
    fraction = 1.0
    payoff = 0.0
    for _ in range(horizon):
        same = (1.0 + fraction) / 2.0
        for s, likelihood in ((sign, same), (-sign, 1.0 - same)):
            for r, probability in probabilities(s, weak):
                gross = weight * r
                payoff += likelihood * probability * (gross - DOWNSIDE_WEIGHT * max(0.0, -gross))
        fraction *= decay
    # Cash still pays to close any old position. Remaining invested pays once
    # to change exposure now and reserves the full future liquidation cost.
    return payoff - fee * (abs(weight - GRID[old]) + weight)


def holding(t, sign, belief, weak, old, fee):
    """Replan a fixed-horizon aim each step; no commitment or future regime input."""
    return greedy(
        admissible(t, sign, weak, old, fee),
        lambda a: holding_score(t, sign, belief, weak, old, a, fee),
    )


def summary():
    for fee in FEES:
        learned = train(fee)
        for i, (name, *scenario) in enumerate(SCENARIOS):
            sample = tuple(paths(Random(TEST_SEED + i), *scenario, TEST_PATHS))
            print(
                f"fee={fee:.0f} bp {name}: net/objective/turnover/exposure/drawdown -> paired delta vs myopic"
            )
            compare = [replay(myopic, *p, fee)[0] for p in sample]
            for label, f in (
                ("cash", cash),
                ("partial", partial),
                ("myopic", myopic),
                ("holding", holding),
                ("dp", dynamic),
                ("rl", learned),
            ):
                result = [replay(f, *p, fee) for p in sample]
                stats = " ".join(f"{statistics.mean(v):.3f}" for v in zip(*result))
                delta = statistics.mean(r[0] - v for r, v in zip(result, compare))
                print(f"  {label:7} {stats} -> {delta:+.3f}")


if __name__ == "__main__":
    summary()
