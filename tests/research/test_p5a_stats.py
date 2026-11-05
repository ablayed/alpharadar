from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.research.evaluation.p5a_stats import (
    clopper_pearson,
    component_p,
    holm,
    p95_decision_consistent,
)
from src.research.evaluation.p5a_null_validation import _validation_passes


def test_t129_positive_finite_se_matches_two_sided_95_interval() -> None:
    for z in (-3.0, -2.1, -1.0, 0.0, 1.0, 1.8, 2.2, 4.0):
        lift, se = z * 0.17, 0.17
        assert p95_decision_consistent(lift, se)
        p = component_p(lift, np.array([lift - se, lift, lift + se]))["p"]
        assert (p < 0.025) == (lift - 1.959964 * se > 0)


def test_t129_zero_and_invalid_se_are_diagnostic_and_never_significant() -> None:
    zero = component_p(0.5, np.ones(100))
    assert zero["p"] == 1.0
    assert zero["diagnostic"] == "DEGENERATE_SE"
    invalid = component_p(0.5, np.array([np.nan]))
    assert invalid["p"] == 1.0
    assert invalid["diagnostic"] == "INVALID_SE"


def test_p5a_holm_and_exact_binomial_interval() -> None:
    adjusted = holm([0.001, 0.01, 0.2], alpha=0.05)
    assert [x["reject"] for x in adjusted] == [True, True, False]
    lo, hi = clopper_pearson(50, 1000)
    assert lo < 0.05 < hi
    assert norm.sf(0.0) == 0.5


def test_null_validation_gate_aggregator_reads_alpha_records() -> None:
    passing = {"controlled": {"0.025": {"pass": True}, "0.05": {"pass": True}},
               "natural": {"0.025": {"pass": True}, "0.05": {"pass": True}},
               "familywise": {"pass": True}}
    assert _validation_passes(passing)
    passing["natural"]["0.05"]["pass"] = False
    assert not _validation_passes(passing)
