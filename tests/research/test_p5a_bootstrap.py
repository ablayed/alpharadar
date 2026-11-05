"""T130: P5A uses the same full scored-date axis and evaluation_v1.1 block weights."""
from __future__ import annotations

import numpy as np
import pytest

from src.research.evaluation import compare as C
from src.research.evaluation import p5a_bootstrap as PB
from src.research.evaluation import p5a_evaluate as E
from src.research.evaluation import p5a_null_validation as NV


def test_t130_reference_weights_statistics_and_calendar_gap_preservation() -> None:
    # Scored dates are dense except for dates wholly absent from the daily test panel.
    scored_days = np.arange(5000, 5084, dtype=np.int64)
    absent_days = np.array([5010, 5011, 5020, 5021, 5022, 5060], dtype=np.int64)
    scored_days = scored_days[~np.isin(scored_days, absent_days)]
    episode_days = np.array([5001, 5015, 5029, 5057, 5071], dtype=np.int64)
    grid = PB.scored_date_grid(scored_days)
    episode_pos = PB.date_positions(episode_days, grid)
    assert np.array_equal(grid[episode_pos], episode_days)
    assert not np.isin(absent_days, grid).any()  # fully absent dates are not inserted
    assert 5002 in grid and 5002 not in episode_days  # scored, but not an episode observation
    assert np.diff(episode_pos)[2] == 28  # skipped episode date remains a gap in scored-date positions
    assert PB.BLOCK_DAYS == 28

    # Real evaluation and null-validation entry points share the reference metrics weights.
    cell_seed = PB.SEED + 1000 * 14 + 100
    weights_eval = E._weights(len(grid), 14, 100)
    weights_null = NV._weights(len(grid))
    weights_metrics = PB.reference_weights(len(grid), cell_seed)
    assert np.array_equal(weights_eval, weights_null)
    assert np.array_equal(weights_eval, weights_metrics)
    assert np.all(weights_eval.sum(axis=0) == len(grid))

    up = np.array([True, False, True, False, True])
    score_b3 = np.array([.9, .8, .7, .6, .5])
    score_x = np.array([.8, .9, .6, .7, .4])
    k = np.zeros(len(grid), dtype=np.int64)
    k[episode_pos] = 1
    sel_b3 = score_b3 >= .65
    sel_x = score_x >= .65

    controlled_ref = C.controlled(episode_pos, len(grid), up, score_x, score_b3, k,
                                  weights_eval)
    x_pick = C.topk_mask(episode_pos, score_x, k)
    b_pick = C.topk_mask(episode_pos, score_b3, k)
    controlled_p5a, _ = NV._summaries(episode_pos, up, x_pick, b_pick, k, weights_null)
    controlled_se_ref = (controlled_ref["ci95"][1] - controlled_ref["ci95"][0]) / (2 * C.Z95)
    assert controlled_p5a["lift"] == pytest.approx(controlled_ref["difference_x_minus_b3"], abs=1e-15)
    assert controlled_p5a["bootstrap_se"] == pytest.approx(controlled_se_ref, abs=1e-15)

    natural_ref = C.natural(episode_pos, len(grid), up, sel_x, sel_b3, weights_eval)
    natural_p5a = NV._summaries(episode_pos, up, sel_x, sel_b3,
                                np.bincount(episode_pos, weights=sel_b3.astype(float),
                                            minlength=len(grid)), weights_null)[1]
    natural_se_ref = (natural_ref["ci95"][1] - natural_ref["ci95"][0]) / (2 * C.Z95)
    assert natural_p5a["lift"] == pytest.approx(natural_ref["difference_x_minus_b3"], abs=1e-15)
    assert natural_p5a["bootstrap_se"] == pytest.approx(natural_se_ref, abs=1e-15)

    # Mutation: compacting episode dates changes the positions and block axis, so T130 fails.
    compact_grid = PB.scored_date_grid(episode_days)
    compact_pos = PB.date_positions(episode_days, compact_grid)
    with pytest.raises(AssertionError):
        assert len(E._weights(len(compact_grid), 14, 100)) == len(weights_eval)
    assert not np.array_equal(compact_pos, episode_pos)
