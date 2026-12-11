"""Headline numbers in the README must match reports/results.json.

Each check formats a value from results.json and looks for the resulting text in
the README, so re-running the study and forgetting to update the README fails CI.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results.json"


def _signed(v: float, d: int = 2) -> str:
    return f"{v:+.{d}f}".replace("-", "−")


# (README text with one {} slot, experiment, results key, formatter)
CHECKS = [
    ("NVDA 2022–24 into **{} vs", "e01_bias_waterfall", "corrected_algo_return",
     lambda v: f"+{v * 100:.0f}%"),
    ("Sharpe is higher on **{} of 10**", "e02_cross_asset", "core_n_sharpe_beats_bnh", str),
    ("and CAGR on {} of 10, with a median Sharpe gap", "e02_cross_asset", "core_n_cagr_beats_bnh", str),
    ("median Sharpe gap of {}.", "e02_cross_asset", "core_median_sharpe_diff", _signed),
    ("is significant on **{} of 10**", "e09_significance", "core_n_gap_holm_significant", str),
    ("Max drawdown is shallower on **{} of 10**", "e02_cross_asset", "core_n_mdd_shallower", str),
    ("by a median of {} percentage points", "e02_cross_asset", "core_median_max_drawdown_diff",
     lambda v: f"{v * 100:.0f}"),
    ("about {}% of that comes simply from holding less", "e02_cross_asset",
     "median_maxdd_gap_share_from_exposure", lambda v: f"{v * 100:.0f}"),
    ("| Sharpe: EMA50/200 − buy & hold | **{}** |", "e02_cross_asset", "core_median_sharpe_diff", _signed),
    ("The smallest uncorrected p-value is {}.", "e09_significance", "core_min_gap_p", lambda v: f"{v:.2f}"),
    ("is a median **{}** wide", "e09_significance", "core_median_ema_sharpe_ci_width", lambda v: f"{v:.2f}"),
    ("Politis–White block length is a median of {} days", "e09_significance", "core_median_pw_block",
     lambda v: f"{v:.0f}"),
    ("median Spearman correlation between the two rankings is **{}**", "e03_parameter_robustness",
     "core_median_split_rho", _signed),
    ("the chosen rule is **{}**", "e04_walk_forward", "core_median_mean_is_sharpe", lambda v: f"{v:.2f}"),
    ("earn **{}** out of sample", "e04_walk_forward", "core_median_wf_sharpe", lambda v: f"{v:.2f}"),
    ("at {} of 155 fold boundaries", "e04_walk_forward", "total_switches", str),
    ("It beat a fixed, a-priori 50/200 on {} of 10", "e04_walk_forward", "core_n_wf_beats_static", str),
    ("Sharpe higher on {} of 9 (median gap", "e11_holdout", "holdout_n_sharpe_beats_bnh", str),
    ("(median gap {})", "e11_holdout", "holdout_median_sharpe_diff", _signed),
    ("significant on {} of 9", "e11_holdout", "holdout_n_gap_holm_significant", str),
    ("drawdown shallower on **{} of 9**", "e11_holdout", "holdout_n_mdd_shallower", str),
    ("by a median {} pp", "e11_holdout", "holdout_median_max_drawdown_diff", lambda v: f"{v * 100:.0f}"),
]  # fmt: skip


@pytest.mark.skipif(not RESULTS.exists(), reason="reports/ not generated")
@pytest.mark.parametrize(("template", "section", "key", "fmt"), CHECKS, ids=[c[2] for c in CHECKS])
def test_readme_number_matches_results(template, section, key, fmt):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    value = json.loads(RESULTS.read_text(encoding="utf-8"))[section][key]
    expected = template.format(fmt(value))
    assert expected in readme, f"README should contain {expected!r} (from {section}.{key})"
