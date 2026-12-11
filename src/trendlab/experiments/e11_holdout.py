"""Hold-out: the nine sector SPDRs, analysed once with the A1 and A4 code (A5).

The sectors were added in v2.1 and kept out of ``ASSETS`` until the analysis code
for the CORE universe was committed (see docs/METHODOLOGY.md section 6.1). This
module only calls that code on a new list of tickers; it adds no analysis of its
own, so nothing here could have been tuned on the hold-out.

The sectors are SPY's own components, so they are a consistency check on the
CORE result, not independent evidence.
"""

from __future__ import annotations

from ..universe import HOLDOUT, HOLDOUT_ASSETS
from .common import STUDY, Context, Section
from .e02_cross_asset import _core_figure, _summary_display, common_window_block
from .e09_significance import SENS_BLOCKS, level_ci_block

NAME = "e11_holdout"
TITLE = "11. Hold-out: nine sector ETFs, run once"


def run(ctx: Context) -> Section:
    tickers = list(HOLDOUT)
    a1 = common_window_block(ctx, tickers, "holdout", prefix=NAME)
    a4 = level_ci_block(ctx, tickers, "holdout", prefix=NAME)
    results = {**a1["results"], **a4["results"]}
    _core_figure(a1["df"], ctx.fig_path(f"{NAME}_sharpe"), group="9 sector ETFs")

    c, n = results, results["holdout_n"]
    s0, s1 = SENS_BLOCKS[0], SENS_BLOCKS[-1]
    names = ", ".join(f"{t} ({HOLDOUT_ASSETS[t]['name'].lower()})" for t in tickers)
    text = f"""\
The nine original Select Sector SPDRs -- {names} -- were added in v2.1, kept out of
every earlier experiment, and run **once**, after the analysis code for the CORE
universe was committed. The code is the same as sections 2 and 9 (A1 and A4 in
docs/METHODOLOGY.md 6.1); only the ticker list changes. Whatever it shows is
reported. The sectors are pieces of SPY, so this checks consistency; it is not
independent evidence.

On the common window ({STUDY.windows.common_start} to {STUDY.research_end}):

- EMA50/200 beats buy-and-hold on Sharpe in **{c["holdout_n_sharpe_beats_bnh"]} of {n}** (median difference {c["holdout_median_sharpe_diff"]:+.2f}, interquartile range {c["holdout_q25_sharpe_diff"]:+.2f} to {c["holdout_q75_sharpe_diff"]:+.2f}) and on CAGR in {c["holdout_n_cagr_beats_bnh"]} of {n} (median {c["holdout_median_cagr_diff"]:+.1%} a year).
- Its maximum drawdown is shallower in **{c["holdout_n_mdd_shallower"]} of {n}** (median {c["holdout_median_max_drawdown_diff"] * 100:+.0f} pp, range {c["holdout_min_max_drawdown_diff"] * 100:+.0f} to {c["holdout_max_max_drawdown_diff"] * 100:+.0f} pp).
- Against random timing with the same trades and exposure, its Sharpe beats the median random path in {c["holdout_n_beats_random_median_sharpe"]} of {n} and the 95th percentile in {c["holdout_n_beats_random_95_sharpe"]}.
- The pre-registered test (paired Sharpe gap, one-sided, Holm across the {n} sectors): median gap {c["holdout_median_gap"]:+.2f}, significant on **{c["holdout_n_gap_holm_significant"]} of {n}** after Holm (smallest adjusted p {c["holdout_min_gap_p_holm"]:.2f}), {c["holdout_n_gap_bh_significant"]} after Benjamini-Hochberg, {c["holdout_n_gap_raw_significant"]} uncorrected.
- The rule's and buy-and-hold's 95% Sharpe intervals overlap on {c["holdout_n_sharpe_cis_overlap"]} of {n}; the paired Sharpe-gap interval excludes zero on {c[f"holdout_n_gap_ci_excludes_zero_block{s0:.0f}"]} of {n} at {s0:.0f}-day blocks and {c[f"holdout_n_gap_ci_excludes_zero_block{s1:.0f}"]} at {s1:.0f}-day blocks. Politis-White block length: median {c["holdout_median_pw_block"]:.0f} days.
"""
    return Section(
        name=NAME,
        title=TITLE,
        text=text,
        figures=[
            (
                "Hold-out sectors on the common window: EMA, SMA, random entry and buy & hold.",
                ctx.fig_path(f"{NAME}_sharpe"),
            )
        ],
        tables=[
            (f"Hold-out sectors, common window from {STUDY.windows.common_start}.", a1["display"]),
            ("Spread across the nine sectors.", _summary_display(a1["summary"])),
            ("95% stationary-bootstrap CIs, same window.", a4["display"]),
        ],
        results=results,
    )
