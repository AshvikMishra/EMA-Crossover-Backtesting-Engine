# Design decisions

Each entry records what was chosen, what was rejected and why, where the
evidence lives, and what would change the decision. Numbers are not copied
here. Where a decision rests on a result, the entry names the key in
`reports/results.json` or the table in `reports/tables/`, so this file cannot
drift from the code. The study protocol these decisions feed is in
[METHODOLOGY.md](METHODOLOGY.md), section 6.

---

## D1. Extend the v2 engine rather than rebuild it

- **Chosen:** keep the `trendlab` package (vectorised engine, event-driven
  cross-check, ten experiments, static report) and add what the evaluation was
  missing.
- **Rejected alternatives:**
  - Rewrite from scratch: costs the whole time budget and ends up in roughly
    the same place.
- **Why:** the engine was already tested, with look-ahead, warm-up and
  cost-accounting tests. The gaps were in the *evaluation*: mixed-era windows,
  hindsight-picked assets in pooled numbers, no out-of-sample comparison
  against the in-sample choice, and no untouched data. Those are protocol
  problems, not engine problems.
- **Evidence / where:** `tests/test_engine.py`, `tests/test_lookahead.py`,
  `tests/test_event_engine.py`; gaps listed in METHODOLOGY section 6.1.
- **What would change my mind:** a correctness bug in the engine that the
  tests could not have caught, which would mean the test design itself was
  wrong.

## D2. Fill at the next close by default

- **Chosen:** a signal computed from the close of day *t* is filled at the
  close of day *t + 1* (`execution = "next_close"`). `next_open` is a
  sensitivity check. `same_close` exists only to measure the bias it causes.
- **Rejected alternatives:**
  - `same_close`: uses the same price both to decide and to trade, which is
    look-ahead.
  - `next_open` as default: Yahoo's adjusted opens are lower quality than its
    closes (`data.clean_prices` has to repair bad ones).
  - VWAP: no intraday data.
- **Why:** it needs only daily closes, it is conservative, and market-on-close
  orders are a real, liquid order type for ETFs. For a rule that trades less
  than once a year, the choice barely moves Sharpe, so the decision is about
  honesty, not about the result.
- **Evidence / where:** `engine.run_backtest`;
  `tests/test_engine.py::test_timing_next_close`,
  `::test_exposure_lags_decision`; `results.json` →
  `e10_costs.median_next_open_premium_sharpe`,
  `e10_costs.median_same_close_premium_sharpe`.
- **What would change my mind:** a faster rule. The same-close premium grows
  with turnover (`e10_costs.median_fast_same_close_premium_sharpe`), and an
  intraday rule would need intraday fills.

## D3. Positions are target weights; integer shares only in the cross-check

- **Chosen:** the strategy outputs a weight in [−1, 1]. Per-bar return is
  `w·g + (1 − w)·rf − |Δw|·bps/1e4`. Long/flat by default, with
  `allow_short` as a flag.
- **Rejected alternatives:**
  - Share-based accounting in the main engine: slower, harder to vectorise,
    and adds rounding that does not change the conclusions at this scale.
- **Why:** weights are scale-free and exact for 0/1 exposure. The event-driven
  engine (integer shares, dollar commissions) re-runs the same strategies and
  matches to 1e-10, so the simplification is tested, not assumed. Shorts are
  financed at the T-bill rate with no borrow fee, which is a stated
  limitation.
- **Evidence / where:** `engine.run_backtest`, `event_engine.run_event_backtest`;
  `tests/test_event_engine.py::test_parity_with_costs_and_cash_yield`,
  `::test_every_bar_parity_for_shorts_and_leverage`.
- **What would change my mind:** small accounts, where rounding to whole
  shares is a real cost, or a short-heavy strategy, where borrow fees matter.

## D4. Proportional costs: 5 bp per side for ETFs, 15 bp for Bitcoin

- **Chosen:** cost = |Δw| × bps. ETFs pay 5 bp per side (about 1 commission,
  2 half-spread, 2 slippage); Bitcoin pays 15 bp. A sweep runs from 0 to
  100 bp.
- **Rejected alternatives:**
  - Flat fee per trade (the original notebook): depends on account size.
  - Square-root market impact: matters at institutional size, not here.
- **Why:** it matches what a retail ETF trade costs. It also does not drive
  the result: the break-even cost, where the rule would stop beating cash, is
  far above any realistic spread.
- **Evidence / where:** `engine.CostModel`, `costs.breakeven_from_result`,
  `costs.corwin_schultz_spread` (spread estimated from the data as a check);
  `tests/test_engine.py::test_total_costs_equal_turnover_times_bps`;
  `results.json` → `e10_costs.median_breakeven_vs_cash_bps`,
  `e10_costs.median_cost_drag_bps_per_year`.
- **What would change my mind:** a break-even cost close to real spreads, or
  trading illiquid instruments.

## D5. Universe: ten fixed CORE ETFs, two illustrative assets, nine hold-out sectors

- **Chosen:**
  - CORE = SPY, QQQ, IWM, EFA, EEM, IEF, TLT, GLD, DBC, VNQ, the only pooled
    group.
  - NVDA and BTC-USD are reported apart as "illustrative": they were picked
    with hindsight.
  - The nine original sector SPDRs (XLB … XLY) are a hold-out, untouched
    until the analysis code was committed.
- **Rejected alternatives:**
  - Today's S&P 500 members: survivorship bias, since only the winners that
    survived to today are included (Elton, Gruber & Blake 1996).
  - Point-in-time constituents: the data (CRSP, Norgate) is paid.
  - A random sample of current stocks: still survivorship.
- **Why:** broad index ETFs don't go bankrupt and delist the way single stocks
  do. The ETF list still has mild survivorship (these are the funds that
  became large and liquid), and the README says so. The hold-out is the only
  data nobody looked at, but the sectors are pieces of SPY, so it is a
  consistency check, not independent evidence.
- **Evidence / where:** `universe.py` (`CORE`, `ILLUSTRATIVE`, `HOLDOUT`);
  `experiments/e11_holdout.py`; git history: the hold-out code was committed
  before its first run.
- **What would change my mind:** access to point-in-time constituent data,
  which would allow a large single-stock universe.

## D6. A common window derived from the data, not chosen

- **Chosen:**
  - Cross-sectional comparisons use one window, `2007-12-06` → `2026-10-28`.
  - The split-half test splits at `2016-01-01`.
  - Single-asset studies keep their full history.
- **Rejected alternatives:**
  - A round 2005 start: impossible once warm-up is respected.
  - Each asset on its own window in the headline table (the v2 approach):
    mixes eras, so a "median across assets" averages different decades.
- **Why:** DBC starts on 2006-02-06, and an EMA200 needs 461 bars before its
  seed weight drops below 1%. DBC's first valid decision is therefore
  2007-12-05, and its first fill is the next day. The window still contains
  the 2008 crash, 2020 and 2022.
- **Evidence / where:** `indicators.ema_warmup`, `engine.evaluation_start`;
  `tests/test_config.py::test_common_start_is_the_latest_core_warm_up`
  recomputes the date from the cached data.
- **What would change my mind:** dropping DBC from CORE, which would move the
  start earlier. That change would have to be made before looking at results.

## D7. Walk-forward: rolling 5-year train, 1-year test, chosen by Sharpe

- **Chosen:**
  - rolling 5y/1y folds;
  - the objective is the train-window Sharpe;
  - a one-bar embargo;
  - switching costs charged when the chosen rule changes;
  - an anchored (expanding) train window as a robustness check.
- **Rejected alternatives:**
  - 3y/1y: a train window often contains no bear market.
  - 10y/2y: too few folds.
  - Combinatorial purged cross-validation (López de Prado 2018): more
    statistical power, but much harder to explain and check.
- **Why:** a five-year window usually contains one drawdown cycle, and the
  split gives enough folds to compare in-sample and out-of-sample Sharpe per
  asset. CPCV is the "with more time" answer.
- **Evidence / where:** `validation.walk_forward`;
  `tests/test_validation.py::test_no_leakage_from_future_prices`,
  `::test_no_leakage_from_bar_after_train_end`,
  `::test_switching_cost_replaces_own_turnover`;
  table `e04_walk_forward_is_vs_oos`.
- **What would change my mind:** results that flip between 3-, 5- and
  10-year train windows, which would mean the window length is itself a
  tuned parameter.

## D8. A frozen 62-rule grid

- **Chosen:** fast ∈ 5…150, slow ∈ 50…400, fast < slow, which gives 62
  cells, fixed before the v2.1 analyses.
- **Rejected alternatives:**
  - Extending the grid after seeing results.
- **Why:** every cell added after looking at results is an uncounted trial,
  and the deflated Sharpe ratio is only honest if N is honest.
- **Evidence / where:** `validation.parameter_grid`, `configs/study.toml`
  (`[grid]`); `tests/test_validation.py::test_parameter_grid_only_fast_below_slow`.
- **What would change my mind:** nothing during this study. A different grid
  would need a new, separately committed protocol.

## D9. Deflated Sharpe for "best of the grid", Holm across assets

- **Chosen:**
  - The deflated Sharpe ratio (Bailey & López de Prado 2014) for the best of
    the 62 rules.
  - Holm's family-wise correction across the 10 CORE assets for the
    rule-versus-buy-and-hold Sharpe tests, with Benjamini–Hochberg q-values
    reported alongside.
- **Rejected alternatives:**
  - Bonferroni over the grid: treats 62 highly correlated rules as
    independent tests.
  - White's (2000) Reality Check or Hansen's (2005) SPA: the textbook tests
    for this question (Sullivan, Timmermann & White 1999 applied them to
    moving-average rules), but they need more machinery to defend.
- **Why:** the grid's rules are close to one trade. The first principal
  component explains most of their active-return variance, so Bonferroni
  would be both too strict and the wrong model. DSR uses the spread of the
  trial Sharpes and the return distribution's skew and kurtosis, and its
  output reads as a probability.
- **Evidence / where:** `stats.deflated_sharpe_ratio`,
  `stats.expected_max_sharpe`, `stats.pbo_cscv`;
  `tests/test_stats.py::test_expected_max_sharpe_matches_simulation`,
  `::test_dsr_decreases_with_trials`; Holm in
  `experiments/e04_walk_forward.py` and `e09_significance.py`.
- **What would change my mind:** a borderline DSR result. That is when the
  Reality Check's stronger guarantees would be worth the complexity.

## D10. Stationary block bootstrap with a 20-day mean block

- **Chosen:**
  - the stationary bootstrap (Politis & Romano 1994) with a 20-day mean
    block;
  - the Politis–White data-driven block length reported as a check;
  - a sensitivity run at 20, 60, 125 and 250 days.
- **Rejected alternatives:**
  - IID resampling: destroys autocorrelation and volatility clustering.
  - Moving-block bootstrap (Künsch 1989): its resamples are not stationary,
    and results depend more on the exact block length.
  - Resampling trades: SPY has about a dozen trades in 30 years, too few,
    and a 2008 trade is not exchangeable with a 2017 one.
- **Why:** a trend rule is a bet on serial dependence, so the resampling must
  keep it. Drawdown is a path statistic: IID resamples break up long bear
  markets and make drawdown intervals too narrow. Twenty days is "about a
  month". The Politis–White number and the sensitivity table show which
  conclusions depend on that choice.
- **Evidence / where:** `stats.stationary_bootstrap_indices`,
  `stats.bootstrap_sharpe_difference`, `stats.bootstrap_level_cis`,
  `stats.optimal_mean_block`;
  `tests/test_stats.py::test_bootstrap_difference_null_calibration`,
  `::test_optimal_mean_block_grows_with_persistence`; tables
  `e09_significance_core_level_cis`, `e09_significance_mdd_blocks`;
  `results.json` → `e09_significance.core_median_pw_block`.
- **What would change my mind:** a conclusion that flips between block
  lengths. The drawdown test is the case to watch, which is why it gets its
  own sensitivity table.

## D11. Static HTML report and site, not a dashboard

- **Chosen:** a single-file HTML report plus a GitHub Pages site, both built
  from `reports/results.json`.
- **Rejected alternatives:**
  - Streamlit: needs a server that sleeps and cold-starts, and adds a
    dependency.
- **Why:** a link that loads instantly. The site is a reproducible build
  output that CI can test, and every number on it comes from
  `results.json`.
- **Evidence / where:** `site/build.py`;
  `tests/test_site.py::test_summary_numbers_come_from_results`.
- **What would change my mind:** a real need for user input, such as
  choosing tickers or parameters live.

## D12. TOML configuration via `tomllib`

- **Chosen:** `configs/study.toml` for the study protocol and
  `configs/backtest/*.toml` for single backtests, loaded strictly (unknown
  keys are errors) by `config.py`.
- **Rejected alternatives:**
  - YAML: an extra dependency, plus implicit typing surprises (`NO` becomes
    `False`).
- **Why:** the parser is in the standard library from Python 3.11, it uses
  the same format as `pyproject.toml`, and strict loading catches typos that
  would otherwise silently fall back to defaults.
- **Evidence / where:** `config.load_study`, `config.load_backtest`;
  `tests/test_config.py::test_study_file_equals_builtin_defaults`,
  `::test_bad_study_files_raise`.
- **What would change my mind:** configs that need anchors or references
  between sections, which TOML does not support.

## D13. uv with a committed lockfile

- **Chosen:** version ranges in `pyproject.toml`, exact pins and hashes in
  `uv.lock`. CI runs `uv sync --locked`, which fails if the lock is stale.
- **Rejected alternatives:**
  - pip with `requirements.txt`: no cross-platform resolution.
  - Exact pins in `pyproject.toml`: makes the package hard to install
    alongside anything else.
- **Why:** reproducible environments on Linux and Windows from one file.
  The cached price data is pinned the same way, with sha256 hashes in its
  manifest (`trendlab verify-data`).
- **Evidence / where:** `uv.lock`, `.github/workflows/ci.yml`,
  `data.verify_cache`;
  `tests/test_data.py::test_committed_cache_matches_manifest_hashes`.
- **What would change my mind:** nothing at this scale.

## D14. Keep the CLI name `trendlab`

- **Chosen:** keep the existing name. `trendlab backtest --config …` covers
  single backtests.
- **Rejected alternatives:**
  - A rename such as `ema-bt`: breaks the README, site and CI references.
    The package also covers SMA, time-series momentum and Donchian rules,
    not only EMA.
- **Why:** churn with no benefit.
- **Evidence / where:** `cli.py`; `tests/test_config.py::test_cli_backtest_config_matches_flags`.
- **What would change my mind:** publishing to PyPI, where the name is taken.

## D15. Keep the original notebook under its current name

- **Chosen:** `notebooks/00_original_exploration.ipynb` stays where it is.
- **Rejected alternatives:**
  - Renaming it again: churn.
- **Why:** it was already moved with its history preserved
  (`git log --follow`), and the bias waterfall (section 1 of the report)
  rebuilds its +505% from it step by step.
- **Evidence / where:** `event_engine.legacy_notebook_backtest`;
  `tests/test_event_engine.py::test_legacy_notebook_known_answer`.
- **What would change my mind:** nothing.

## D16. A random-entry baseline matched on trades, holding periods and exposure

- **Chosen:** random paths that keep the rule's number of trades, its
  distribution of holding periods and its average exposure, but place the
  trades at random dates.
- **Rejected alternatives:**
  - Coin-flip daily positions: turnover far higher than the rule's.
  - Matching exposure only: does not control for how long positions are
    held.
- **Why:** it separates *timing* from *being in the market less*, which is
  the central question. A trend rule that only beats buy-and-hold on
  drawdown because it holds cash 30% of the time has no timing skill.
- **Evidence / where:** `stats.random_entry_paths`,
  `stats.random_entry_metrics`, `stats.random_entry_test`;
  `tests/test_stats.py::test_random_entry_paths_keep_trades_and_exposure`,
  `::test_random_entry_baseline_loses_to_perfect_foresight`; table
  `e02_cross_asset_core`.
- **What would change my mind:** a rule whose trades cluster by design (for
  example, calendar effects), where random dates are not the right null.

## D17. T-bill cash and Sharpe on excess returns

- **Chosen:**
  - Idle cash earns the 3-month T-bill rate (FRED DTB3, converted from the
    quoted discount rate to an effective yield).
  - Sharpe is computed on returns in excess of that rate and annualised with
    √252 (√365 for Bitcoin).
  - Lo's (2002) autocorrelation-adjusted Sharpe is reported alongside.
- **Rejected alternatives:**
  - A zero risk-free rate.
  - Sharpe on raw returns.
- **Why:** with a zero rate, a rule that sits in cash is wrongly penalised
  when rates are 5% (2023–24) and flattered when they are near zero
  (2009–15). The quoted T-bill rate is a discount yield, which understates
  what the bill actually earns.
- **Evidence / where:** `data.risk_free_yield`, `data.discount_to_effective`,
  `data.per_bar_rate`, `stats.lo_adjusted_sharpe`;
  `tests/test_engine.py::test_flat_strategy_earns_cash_rate`,
  `tests/test_data.py::test_discount_to_effective_exceeds_discount_yield`.
- **What would change my mind:** nothing for this study. A leveraged
  strategy would need a borrowing rate above the T-bill rate.
