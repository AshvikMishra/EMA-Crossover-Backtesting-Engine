# Methodology

This document specifies exactly what the backtests in this repository do, so
that every number in the README and `reports/report.html` can be reproduced
and challenged.

## 1. Data

| Item | Source | Notes |
|---|---|---|
| Daily OHLCV | Yahoo Finance via `yfinance`, `auto_adjust=True` | Split- and dividend-adjusted, so close-to-close returns are total returns. Cached as parquet in `data/raw/`; `data/raw/manifest.json` records the fetch date. |
| Risk-free rate | FRED `DTB3` (3-month T-bill, secondary market) | Discount-basis yield in percent, converted to an effective annual rate (about +10 bp on average, +25 bp at 5% rates) before it is accrued. |
| Regime labels | Yahoo `^VIX` | Used only as a *lagged* label, never traded. |

Known limitations of free data, and how they are handled:

* **Adjusted prices are not point-in-time.** Yahoo rewrites history after each
  later dividend or split. The committed cache freezes one vintage; the event
  engine's notebook replica matches the original notebook's dollar figures to
  within $1 after rescaling for this.
* **Survivorship / selection.** The universe (`src/trendlab/universe.py`) is one
  liquid ETF per asset class, fixed *before* looking at results. NVDA is kept
  only because the original notebook used it, and is flagged as a
  hindsight-selected asset throughout.
* **ETF inception dates** limit history (QQQ 1999, TLT/IEF 2002, GLD 2004, DBC
  2006). Bitcoin history on Yahoo starts in September 2014.
* **Crypto trades 24/7**: Bitcoin bars are calendar days, annualised with 365;
  ETFs with 252.

## 2. Signals

A strategy maps prices to a **target exposure** `target[t]`, decided after
observing the close of bar `t`, using only data up to and including `t`
(enforced by perturbation tests in `tests/`).

* **EMA crossover**: `EMA_n(t) = a*P(t) + (1-a)*EMA_n(t-1)`, `a = 2/(n+1)`,
  seeded with the first price. Long while `EMA_fast > EMA_slow`, flat otherwise.
  This is the *state* form of the golden/death cross: the position depends on
  the current regime, not only on the crossing day.
* **Warm-up**: the seed keeps weight `(1-a)^t` after `t` bars. Results are
  only counted once that weight is below 1% (`ema_warmup`): about 461 bars for
  EMA200. The original notebook computed EMA200 from the first day of a three-year
  window, so for most of 2022 its "EMA200" was mostly the January 2022 price.
* Other rules: SMA crossover, hysteresis band, Faber (2007) 10-month SMA,
  time-series momentum (Moskowitz, Ooi & Pedersen 2012), Donchian breakout, and
  a volatility-targeting overlay (`w = base * min(L, sigma*/sigma_t)`).

## 3. Execution and accounting

Bar `i` spans close `i-1` to close `i`. With held exposure `w`, asset return
`g`, per-bar T-bill return `rf` and cost `c` (bp per side):

```
r_i = w_i * g_i + (1 - w_i) * rf_i - |w_i - w_{i-1}| * c / 1e4
```

| `execution` | Decision at close `t` is filled at | Use |
|---|---|---|
| `same_close` | close `t` | What the original notebook did. It needs the close both to compute the signal and to trade on it, so it is optimistic. Kept only to measure that bias. |
| `next_open` | open `t+1` (overnight leg at the old weight) | Realistic for a daily process |
| `next_close` | close `t+1` | **Default.** Conservative and needs no intraday data |

* `rf_i` accrues the calendar days since the previous bar at the yield known
  at the previous bar (`(1+y)^(days/365) - 1`), so Friday→Monday earns three days.
* Costs default to 5 bp per side for ETFs/stocks (1 bp commission + 2 bp
  half-spread + 2 bp slippage) and 15 bp for Bitcoin. `e10_costs` sweeps
  0–100 bp and estimates spreads with Corwin & Schultz (2012).
* **Window opening**: the account opens in cash at the first close after
  warm-up and immediately takes the strategy's current position, paying the
  opening cost. A rule that is already in a trend therefore starts invested,
  exactly like buy-and-hold, and both legs of every comparison share the same
  window.
* The vectorised engine (`engine.py`) is cross-checked against a bar-by-bar
  event-driven engine (`event_engine.py`), with agreement to 1e-10 in tests. The
  event engine also supports integer shares and dollar commissions, and
  contains the exact replica of the original notebook.

## 4. Metrics

All metrics are computed on per-bar simple returns, annualised with `P` (252
or 365) bars per year.

* `CAGR = (E_T/E_0)^(P/T) - 1`; `vol = std(r) * sqrt(P)`.
* `Sharpe = mean(r - rf) / std(r - rf) * sqrt(P)`, using excess returns.
* `Sortino = mean(r - rf) / sqrt(mean(min(r - rf, 0)^2)) * sqrt(P)`, where the
  downside deviation is averaged over *all* bars.
* `MaxDD = min_t(E_t / max(E_0, max_{s<=t} E_s) - 1)`; `Calmar = CAGR / |MaxDD|`.
* Alpha and beta come from an OLS of strategy excess returns on benchmark excess
  returns, reported with the alpha t-statistic, tracking error and information
  ratio.
* Trade statistics (hit rate, profit factor, holding period) are computed on
  round trips that include financing and both entry and exit costs. They
  compound exactly to the equity curve.

## 5. Statistical inference

| Question | Tool | Reference |
|---|---|---|
| Is the Sharpe ratio > 0 given skew and fat tails? | Probabilistic Sharpe ratio, `PSR = Phi[(SR-SR*) sqrt(T-1) / sqrt(1 - g3 SR + (g4-1)/4 SR^2)]` | Bailey & López de Prado (2012) |
| How long a track record is needed? | Minimum track record length | Bailey & López de Prado (2012) |
| Is the best of N configurations real? | Deflated Sharpe ratio: PSR against `SR0 = sqrt(V[SR_n]) ((1-γ) Φ⁻¹(1-1/N) + γ Φ⁻¹(1-1/(Ne)))` | Bailey & López de Prado (2014) |
| Does in-sample selection generalise? | Probability of backtest overfitting via CSCV (S = 16 blocks, 12,870 splits) | Bailey, Borwein, López de Prado & Zhu (2017) |
| Is the Sharpe *difference* vs buy-and-hold significant? | Paired stationary bootstrap (mean block 20 days) with Holm and Benjamini–Hochberg corrections across assets | Politis & Romano (1994); Ledoit & Wolf (2008) |
| Is the rule's *timing* better than chance? | Random-entry Monte Carlo that keeps trade count, holding periods and exposure | — |
| Are returns autocorrelated enough to bias √P annualisation? | Lo (2002) adjusted Sharpe | Lo (2002) |

## 6. Out-of-sample protocol

* **A priori choice**: EMA50/200 is the textbook "golden cross" and is fixed in
  advance. Every other configuration is reported as a search and counted in
  the multiple-testing corrections.
* **Walk-forward** (`validation.walk_forward`): rolling 5-year training and
  1-year test windows. Parameters are chosen by in-sample Sharpe and frozen
  for the test year. Indicators are warmed up on the full prior history, and
  switching parameters at a fold boundary pays the turnover cost. A
  perturbation test checks that future data cannot change past choices.

### 6.1 v2.1 protocol (frozen 2026-12-10, before any v2.1 analysis was run)

Every constant below lives in `configs/study.toml` and `src/trendlab/universe.py`
and was committed in one commit *before* the code that produces the v2.1 results.
`git log` shows the order.

**Honest caveat: this is pseudo-out-of-sample.** The full history of every
CORE and illustrative asset was already analysed in v2.0, so "out-of-sample"
below means "not used to choose parameters", not "never seen". The only data
nobody has looked at is the hold-out universe (and the future).

**Universe groups** (`universe.py`): CORE = 10 asset-class ETFs. Every headline
count, median and multiple-testing family uses CORE only. ILLUSTRATIVE = NVDA,
BTC-USD (hindsight-selected, reported separately). HOLDOUT = the nine Select
Sector SPDRs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY), fetched 2026-12-10
and checked only for file integrity and split-sized jumps before the run.

**Windows.**
* Common window for cross-sectional comparisons: `2007-12-06` → `2026-10-28`.
  Derived, not chosen: DBC lists on 2006-02-06, EMA200 needs 461 bars of warm-up
  (seed weight < 1%), so its first decision is 2007-12-05 and its first fill the
  next day. A test recomputes it from the data. The window still covers the
  2008 crash, 2020 and 2022.
* Split-half parameter surface: first half from the first bar at which the
  slowest grid rule (EMA400, 922 warm-up bars) is warm, to 2015-12-31; second
  half 2016-01-01 → 2026-10-28.

**Analyses (unchanged settings: next-close fills, 5 bp/side, 15 bp for BTC, T-bill cash).**

| ID | Analysis | Assets | Output |
|---|---|---|---|
| A1 | EMA50/200, SMA50/200, buy-and-hold and an exposure-matched random-entry baseline on the common window | CORE; ILLUSTRATIVE on their own windows | per-asset metrics; median, Q25, Q75, min, max of each metric and of rule − B&H; "k of 10" counts |
| A2 | Walk-forward, 5y train / 1y test, rolling (primary) and anchored (robustness), 62-rule grid, choose by train Sharpe | CORE + ILLUSTRATIVE | in-sample vs out-of-sample Sharpe per asset; fixed EMA50/200, SMA50/200 and B&H on the same OOS dates; median/IQR over CORE |
| A3 | Split-half surface: Sharpe of all 62 rules in each half | CORE | Spearman ρ between halves; half-2 rank of the half-1 best rule; universe-median heatmaps; DSR of the full-window best rule (N = 62) |
| A4 | Stationary-bootstrap 95% CIs (mean block 20, 5,000 resamples) for CAGR, Sharpe, MaxDD of the rule and of B&H, on the A1 windows; the primary paired Sharpe-gap test with Holm across the group (the decision rule below); Politis–White block length as a check; width of the paired Sharpe-gap CI at each sensitivity block length | CORE + ILLUSTRATIVE | per-asset CI table; Holm/BH-adjusted p; median CI widths; overlap counts |
| A5 | A1 and A4, unchanged code, run once | HOLDOUT | same tables, reported whatever they show |

**Decision rules.** Primary comparison: EMA50/200 Sharpe minus buy-and-hold
Sharpe (paired stationary bootstrap). Secondary: max-drawdown difference.
"Significant" means Holm-adjusted p < 0.05 across the 10 CORE assets (one
family per question); BH q-values are reported alongside. Medians are reported
with Q25–Q75. A null result is written as "no evidence of an edge", not
"evidence of no edge".

*Clarification added 2026-12-11, after the runs (wording only; the test is
unchanged):* the primary test is **one-sided**, H0: rule Sharpe ≤ buy-and-hold
Sharpe, as implemented in `stats.bootstrap_sharpe_difference` since v2. Its
p-value centres the bootstrap distribution on zero and counts how often it
reaches the observed gap. The 95% intervals reported next to it are two-sided
percentile intervals.

## 7. What this study does not do

It does not model taxes, borrow costs for shorts, intraday stops, market
impact beyond a linear bps charge, or point-in-time constituent data. Results
on a handful of ETFs over about 20–30 years remain one draw of history. The
statistical tests exist to show how wide the error bars are.
