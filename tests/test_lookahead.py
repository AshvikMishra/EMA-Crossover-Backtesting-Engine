"""Look-ahead guard: shuffling the future must not change the past.

The rows of the price frame strictly after bar ``t`` are randomly permuted (the
date index stays in place). A rule that only uses data up to its decision bar,
filled by an engine that only trades after the decision, must produce exactly
the same targets, exposures, returns and equity up to ``t``.

``test_harness_catches_a_leaky_strategy`` is the control: a rule that peeks 20
bars ahead *does* fail the same check, so the guard has teeth.

Complements the multiplicative-noise perturbation tests in ``test_engine.py`` and
``test_validation.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_prices

from trendlab.engine import EXECUTIONS, BacktestConfig, CostModel, run_backtest
from trendlab.portfolio import portfolio_backtest
from trendlab.strategies import (
    DonchianBreakout,
    EMACrossover,
    FaberSMA,
    SMACrossover,
    Strategy,
    TimeSeriesMomentum,
    VolTarget,
)
from trendlab.validation import parameter_grid, walk_forward

CUTS = (300, 450, 600)


def shuffle_after(prices: pd.DataFrame, t: int, seed: int = 7) -> pd.DataFrame:
    """Randomly permute the rows after position ``t``; dates and rows <= t unchanged."""
    vals = prices.to_numpy().copy()
    perm = np.random.default_rng(seed).permutation(np.arange(t + 1, len(prices)))
    vals[t + 1 :] = vals[perm]
    return pd.DataFrame(vals, index=prices.index, columns=prices.columns)


def _fill_lag(execution: str) -> int:
    return 2 if execution == "next_close" else 1


STRATEGIES = [
    EMACrossover(10, 40),
    EMACrossover(10, 40, allow_short=True),
    SMACrossover(10, 40),
    FaberSMA(),  # month-end decisions
    TimeSeriesMomentum(),  # 12-month lookback, monthly
    TimeSeriesMomentum(lookback=126, skip=21, monthly=False),  # daily, with a skip
    DonchianBreakout(50, 20),  # channel from High/Low of earlier bars
    VolTarget(EMACrossover(10, 40), window=21),  # fractional exposure from trailing vol
]


@pytest.mark.parametrize("t", CUTS)
@pytest.mark.parametrize("execution", EXECUTIONS)
@pytest.mark.parametrize("strategy", STRATEGIES, ids=lambda s: s.name)
def test_shuffled_future_does_not_change_past(strategy, execution, t):
    prices = make_prices(800, seed=31, drift=0.0, vol=0.3)
    cfg = BacktestConfig(execution=execution, costs=CostModel.flat(5.0))
    base = run_backtest(prices, strategy, cfg, rf_yield=0.03)
    shuf = run_backtest(shuffle_after(prices, t), strategy, cfg, rf_yield=0.03)

    cut = prices.index[t]
    # decisions use data <= t only
    pd.testing.assert_series_equal(
        strategy.target_position(prices).loc[:cut],
        strategy.target_position(shuffle_after(prices, t)).loc[:cut],
    )
    # results up to and including bar t are identical
    pd.testing.assert_series_equal(base.returns.loc[:cut], shuf.returns.loc[:cut])
    pd.testing.assert_series_equal(base.equity.loc[:cut], shuf.equity.loc[:cut])
    # the exposure held over a bar was fixed before that bar started
    held_until = prices.index[t + _fill_lag(execution)]
    pd.testing.assert_series_equal(base.exposure.loc[:held_until], shuf.exposure.loc[:held_until])
    # sanity: the shuffle really did change the future
    assert not np.allclose(base.returns.iloc[-100:], shuf.returns.iloc[-100:])


class _PeekAhead(Strategy):
    """Deliberately leaky: long if the close 20 bars *ahead* is higher. Never use this."""

    name = "peek"
    warmup = 0

    def _raw_target(self, prices: pd.DataFrame) -> pd.Series:
        nxt = prices["Close"].shift(-20)
        return (nxt > prices["Close"]).astype(float)


@pytest.mark.parametrize("execution", EXECUTIONS)
def test_harness_catches_a_leaky_strategy(execution):
    prices = make_prices(800, seed=31, drift=0.0, vol=0.3)
    t = 450
    s = _PeekAhead()
    a = s.target_position(prices).loc[: prices.index[t]]
    b = s.target_position(shuffle_after(prices, t)).loc[: prices.index[t]]
    assert not a.equals(b), "decisions before t should depend on bars after t for the leaky rule"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weighting": "inverse_vol"},
        {"weighting": "inverse_vol", "vol_target": 0.10, "max_leverage": 1.5},
        {"weighting": "equal", "vol_target": 0.10, "vol_estimator": "ex_ante"},
    ],
    ids=["inverse_vol", "inverse_vol+vt", "equal+ex_ante_vt"],
)
def test_portfolio_ignores_shuffled_future(kwargs):
    t = 500
    prices = {
        f"A{i}": make_prices(800, seed=40 + i, drift=0.03, vol=0.2 + 0.05 * i) for i in range(3)
    }
    shuffled = {k: shuffle_after(p, t) for k, p in prices.items()}
    base = portfolio_backtest(prices, EMACrossover(10, 40), rf_yield=0.02, **kwargs)
    shuf = portfolio_backtest(shuffled, EMACrossover(10, 40), rf_yield=0.02, **kwargs)
    cut = prices["A0"].index[t]
    pd.testing.assert_series_equal(base.returns.loc[:cut], shuf.returns.loc[:cut])
    assert not np.allclose(base.returns.iloc[-100:], shuf.returns.iloc[-100:])


def test_walk_forward_choices_ignore_shuffled_future():
    prices = make_prices(8 * 252, seed=32, drift=0.05, vol=0.25)
    grid = parameter_grid([5, 10, 20], [20, 40, 60])
    cfg = BacktestConfig()
    wf = walk_forward(prices, grid, cfg, 0.02, train_years=2, test_years=1)
    cut = wf.folds["test_start"].iloc[2]
    t = prices.index.get_loc(cut) - 1  # shuffle everything from the cut bar onwards
    wf2 = walk_forward(shuffle_after(prices, t), grid, cfg, 0.02, train_years=2, test_years=1)

    cols = ["train_start", "train_end", "test_start", "test_end", "chosen", "is_objective"]
    early = wf.folds["test_start"] <= cut  # includes the fold that starts at the cut
    early2 = wf2.folds["test_start"] <= cut
    pd.testing.assert_frame_equal(wf.folds.loc[early, cols], wf2.folds.loc[early2, cols])
    before = wf.oos_returns.index < cut
    pd.testing.assert_series_equal(
        wf.oos_returns[before], wf2.oos_returns[wf2.oos_returns.index < cut]
    )
