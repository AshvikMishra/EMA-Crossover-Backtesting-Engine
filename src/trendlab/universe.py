"""The fixed research universe, chosen *before* looking at results.

Three groups, used for different purposes:

* ``CORE``: one liquid, long-history ETF per major asset class (the set used in
  most trend-following studies, e.g. Faber 2007). Every headline count, median
  and multiple-testing family is computed over CORE only.
* ``ILLUSTRATIVE``: NVDA (the original notebook's stock) and Bitcoin. Both were
  picked with hindsight, so they are reported separately and never pooled
  with CORE.
* ``HOLDOUT``: the nine original Select Sector SPDRs. Added in v2.1 and kept
  out of ``ASSETS`` so that no earlier study can touch them: they are analysed
  once, with code frozen beforehand (see ``docs/METHODOLOGY.md`` section 6). They
  are SPY's own sectors, so they are a consistency check, not independent
  evidence.

Index ETFs avoid most survivorship bias (they do not delist like stocks), but
the list is still "ETFs that became large and liquid", a mild form of it.
"""

from __future__ import annotations

ASSETS: dict[str, dict[str, str]] = {
    "SPY": {"name": "S&P 500", "class": "US equity"},
    "QQQ": {"name": "Nasdaq-100", "class": "US equity"},
    "IWM": {"name": "Russell 2000", "class": "US equity"},
    "EFA": {"name": "Developed ex-US", "class": "Intl equity"},
    "EEM": {"name": "Emerging markets", "class": "Intl equity"},
    "IEF": {"name": "7-10y Treasuries", "class": "Bonds"},
    "TLT": {"name": "20y+ Treasuries", "class": "Bonds"},
    "GLD": {"name": "Gold", "class": "Commodities"},
    "DBC": {"name": "Commodity basket", "class": "Commodities"},
    "VNQ": {"name": "US REITs", "class": "Real estate"},
    "BTC-USD": {"name": "Bitcoin", "class": "Crypto"},
    "NVDA": {"name": "NVIDIA", "class": "Single stock"},
}

# Diversified multi-asset sleeve (excludes the hindsight-picked NVDA and BTC).
CORE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "IEF", "TLT", "GLD", "DBC", "VNQ"]
ILLUSTRATIVE = ["NVDA", "BTC-USD"]

# Hold-out universe (all incepted 1998-12-16). Not part of ASSETS on purpose.
HOLDOUT_ASSETS: dict[str, dict[str, str]] = {
    "XLB": {"name": "Materials", "class": "US sector"},
    "XLE": {"name": "Energy", "class": "US sector"},
    "XLF": {"name": "Financials", "class": "US sector"},
    "XLI": {"name": "Industrials", "class": "US sector"},
    "XLK": {"name": "Technology", "class": "US sector"},
    "XLP": {"name": "Consumer staples", "class": "US sector"},
    "XLU": {"name": "Utilities", "class": "US sector"},
    "XLV": {"name": "Health care", "class": "US sector"},
    "XLY": {"name": "Consumer discretionary", "class": "US sector"},
}
HOLDOUT = list(HOLDOUT_ASSETS)

EXTRA = ["^VIX"]  # regime labels only; not tradable
ALL_TICKERS = list(ASSETS) + HOLDOUT + EXTRA  # everything `trendlab fetch` caches

# Named stress periods (peak-to-trough windows of the S&P 500 / crypto).
CRISES: dict[str, tuple[str, str]] = {
    "Dot-com bust": ("2000-03-24", "2002-10-09"),
    "Global financial crisis": ("2007-10-09", "2009-03-09"),
    "2011 euro / US downgrade": ("2011-04-29", "2011-10-03"),
    "2015-16 China / oil": ("2015-05-21", "2016-02-11"),
    "Q4 2018 selloff": ("2018-09-20", "2018-12-24"),
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 inflation bear": ("2022-01-03", "2022-10-12"),
    "2025 tariff shock": ("2025-02-19", "2025-04-08"),
}
