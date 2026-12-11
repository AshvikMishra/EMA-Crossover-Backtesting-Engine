"""Config files: strict loading, validation, CLI precedence, one source of truth."""

from __future__ import annotations

import dataclasses

import pytest

from trendlab import cli
from trendlab.config import (
    DEFAULT_STUDY_PATH,
    REPO_ROOT,
    BacktestSpec,
    StudyConfig,
    load_backtest,
    load_study,
    study,
)

SPY_CFG = REPO_ROOT / "configs" / "backtest" / "spy_ema_50_200.toml"


def _write(tmp_path, text: str):
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_study_file_equals_builtin_defaults():
    """configs/study.toml and StudyConfig() must not drift apart."""
    assert load_study(DEFAULT_STUDY_PATH) == StudyConfig()


def test_experiments_use_the_study_protocol():
    from trendlab.experiments import common, e03_parameter_robustness, e04_walk_forward
    from trendlab.experiments import e09_significance as e09

    cfg = study()
    assert common.STUDY == cfg
    assert common.Context().end == cfg.research_end
    assert common.ETF_COSTS.bps == pytest.approx(5.0)
    assert e03_parameter_robustness.FAST == list(cfg.grid.fast)
    assert e04_walk_forward.ASSETS == cfg.walk_forward.assets
    assert e04_walk_forward.TRAIN_YEARS == 5 and isinstance(e04_walk_forward.TRAIN_YEARS, int)
    assert e09.MEAN_BLOCK == cfg.bootstrap.mean_block and e09.ALPHA == cfg.bootstrap.alpha


def test_partial_study_file_keeps_other_defaults(tmp_path):
    cfg = load_study(_write(tmp_path, "[bootstrap]\nmean_block = 60\nsensitivity_blocks = [60]\n"))
    assert cfg.bootstrap.mean_block == 60.0 and isinstance(cfg.bootstrap.mean_block, float)
    assert cfg.grid == StudyConfig().grid


@pytest.mark.parametrize(
    "text, msg",
    [
        ('reserch_end = "2020-01-01"\n', "unknown key"),  # typo must not be ignored
        ("[grid]\nfastt = [5]\n", "unknown key"),
        ('execution = "same_bar"\n', "execution"),
        ("[grid]\nfast = [20, 10]\n", "ascending"),
        ("[bootstrap]\nalpha = 1.5\n", "alpha"),
        ("[bootstrap]\nmean_block = 30\n", "start with mean_block"),
        ("[costs.etf]\ncommission_bps = -1\nhalf_spread_bps = 0\nslippage_bps = 0\n", ">= 0"),
        ("[costs.etf]\ncommission_bps = 1\n", "missing"),
    ],
)
def test_bad_study_files_raise(tmp_path, text, msg):
    with pytest.raises(ValueError, match=msg):
        load_study(_write(tmp_path, text))


def test_backtest_spec_loads_and_validates(tmp_path):
    spec = load_backtest(SPY_CFG)
    assert spec == BacktestSpec(ticker="SPY")
    assert not spec.allow_short
    for text, msg in [
        ("fast = 50\n", "ticker"),
        ('ticker = "SPY"\nfast = 200\nslow = 50\n', "fast < slow"),
        ('ticker = "SPY"\nposition = "short_only"\n', "position"),
        ('ticker = "SPY"\nbps = -2\n', "bps"),
        ('ticker = "SPY"\nlevrage = 2\n', "unknown key"),
    ]:
        with pytest.raises(ValueError, match=msg):
            load_backtest(_write(tmp_path, text))


def _args(argv):
    """Parse ``trendlab backtest ...`` without running it."""
    captured = {}

    def fake(args):
        captured["args"] = args
        return 0

    orig = cli._cmd_backtest
    cli._cmd_backtest = fake
    try:
        assert cli.main(["backtest", *argv]) == 0
    finally:
        cli._cmd_backtest = orig
    return cli.backtest_spec(captured["args"])


def test_cli_flags_override_config_file():
    assert _args(["--config", str(SPY_CFG)]) == BacktestSpec(ticker="SPY")
    spec = _args(["--config", str(SPY_CFG), "--fast", "20", "--allow-short", "--bps", "10"])
    assert spec == dataclasses.replace(
        BacktestSpec(ticker="SPY"), fast=20, position="long_short", bps=10.0
    )
    assert _args(["QQQ", "--config", str(SPY_CFG)]).ticker == "QQQ"
    assert _args(["IWM"]) == BacktestSpec(ticker="IWM")


def test_cli_backtest_errors_exit_2(capsys):
    assert cli.main(["backtest"]) == 2  # neither ticker nor --config
    assert cli.main(["backtest", "SPY", "--fast", "200", "--slow", "50"]) == 2
    assert "fast < slow" in capsys.readouterr().err


def test_cli_backtest_refuses_non_tradable_index(capsys):
    assert cli.main(["backtest", "^VIX"]) == 2
    assert "not a tradable asset" in capsys.readouterr().err


def test_cli_run_unknown_experiment_exits_2(capsys):
    assert cli.main(["run", "e99", "--quick", "--out", "unused"]) == 2
    assert "unknown or ambiguous experiment" in capsys.readouterr().err


def test_results_json_is_strict_json(tmp_path):
    import json

    import numpy as np

    from trendlab.experiments.common import Section, write_results

    path = tmp_path / "results.json"
    sec = Section(
        name="x", title="x", results={"a": float("nan"), "b": np.float64(np.inf), "c": 1.5}
    )
    write_results([sec], path)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"x": {"a": None, "b": None, "c": 1.5}}


def test_cli_backtest_config_matches_flags(capsys):
    assert cli.main(["backtest", "--config", str(SPY_CFG)]) == 0
    from_file = capsys.readouterr().out
    assert cli.main(["backtest", "SPY"]) == 0
    assert capsys.readouterr().out == from_file
    assert "EMA50/200" in from_file


def test_run_config_refuses_a_different_protocol_in_a_warm_process(tmp_path):
    import trendlab.experiments.common  # noqa: F401  (protocol already loaded)

    other = _write(tmp_path, "[bootstrap]\nmean_block = 60\nsensitivity_blocks = [60]\n")
    with pytest.raises(SystemExit, match="fresh process"):
        cli.main(["run", "e01", "--config", str(other)])


def test_common_start_is_the_latest_core_warm_up():
    """windows.common_start is derived from the data, not chosen."""
    from trendlab.data import load_prices
    from trendlab.engine import evaluation_start
    from trendlab.strategies import EMACrossover
    from trendlab.universe import CORE

    starts = [evaluation_start(load_prices(t), [EMACrossover(50, 200)]) for t in CORE]
    assert str(max(starts).date()) == study().windows.common_start
