"""Configuration files (TOML, read with the standard-library ``tomllib``).

Two kinds of file live in ``configs/``:

* ``configs/study.toml`` -> :class:`StudyConfig`: the research *protocol* (data end
  date, execution, costs, parameter grid, walk-forward and bootstrap settings).
  It is the single source of truth for those constants; the experiments read
  them through :func:`study`. Changing the protocol means editing this file in
  its own commit, *before* re-running anything.
* ``configs/backtest/*.toml`` -> :class:`BacktestSpec`: one strategy on one
  ticker, for ``trendlab backtest --config``.

Loading is strict: an unknown key is an error (a typo must not silently fall
back to a default), and values are validated.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import tomllib
import typing
from dataclasses import dataclass, field
from pathlib import Path

from .engine import EXECUTIONS, CostModel

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STUDY_PATH = REPO_ROOT / "configs" / "study.toml"
STUDY_ENV = "TRENDLAB_STUDY_CONFIG"  # path override, set by ``trendlab run --config``

POSITIONS = ("long_flat", "long_short")
KINDS = ("ema", "sma")


# --------------------------------------------------------------------------- study


@dataclass(frozen=True)
class CostSpec:
    """Per-side costs in basis points of traded notional."""

    commission_bps: float
    half_spread_bps: float
    slippage_bps: float

    def __post_init__(self):
        if min(self.commission_bps, self.half_spread_bps, self.slippage_bps) < 0:
            raise ValueError("costs must be >= 0 bp")

    def model(self) -> CostModel:
        return CostModel(self.commission_bps, self.half_spread_bps, self.slippage_bps)


@dataclass(frozen=True)
class Costs:
    etf: CostSpec = CostSpec(1.0, 2.0, 2.0)  # liquid US ETFs / large caps, retail broker
    crypto: CostSpec = CostSpec(10.0, 2.5, 2.5)  # retail crypto exchange


@dataclass(frozen=True)
class Grid:
    """The fast x slow EMA grid (only fast < slow pairs are used)."""

    fast: tuple[int, ...] = (5, 10, 20, 30, 40, 50, 75, 100, 150)
    slow: tuple[int, ...] = (50, 75, 100, 150, 200, 250, 300, 400)
    fast_quick: tuple[int, ...] = (10, 20, 50, 100)  # --quick smoke runs only
    slow_quick: tuple[int, ...] = (100, 200, 300)
    assets: tuple[str, ...] = ("SPY", "QQQ", "BTC-USD")  # e03 surface study

    def __post_init__(self):
        for a in (self.fast, self.slow, self.fast_quick, self.slow_quick):
            if not a or list(a) != sorted(set(a)) or a[0] < 1:
                raise ValueError("grid windows must be positive, unique and ascending")


@dataclass(frozen=True)
class WalkForward:
    train_years: float = 5.0
    test_years: float = 1.0
    # all CORE assets (pooled, Holm-corrected) + the two illustrative ones (reported apart)
    assets: tuple[str, ...] = (
        "SPY", "QQQ", "IWM", "EFA", "EEM", "IEF", "TLT", "GLD", "DBC", "VNQ", "NVDA", "BTC-USD",
    )  # fmt: skip

    def __post_init__(self):
        if self.train_years <= 0 or self.test_years <= 0:
            raise ValueError("walk-forward window lengths must be positive")


@dataclass(frozen=True)
class Bootstrap:
    mean_block: float = 20.0  # stationary bootstrap mean block, bars (~1 trading month)
    sensitivity_blocks: tuple[float, ...] = (20.0, 60.0, 125.0, 250.0)
    alpha: float = 0.05

    def __post_init__(self):
        if self.mean_block < 1 or not 0 < self.alpha < 1:
            raise ValueError("mean_block must be >= 1 and alpha in (0, 1)")
        if not self.sensitivity_blocks or self.sensitivity_blocks[0] != self.mean_block:
            raise ValueError("sensitivity_blocks must start with mean_block")


@dataclass(frozen=True)
class Windows:
    """Evaluation windows fixed by the v2.1 protocol (derivations in METHODOLOGY.md 6)."""

    # first fill after EMA200 is warm on every CORE asset (DBC: listed 2006-02-06,
    # + 461 warm-up bars -> first decision 2007-12-05, first fill 2007-12-06)
    common_start: str = "2007-12-06"
    split_date: str = "2016-01-01"  # split-half parameter surface: [.., split) vs [split, ..]


@dataclass(frozen=True)
class StudyConfig:
    research_end: str = "2026-10-28"  # last complete session in the data snapshot
    execution: str = "next_close"
    earn_cash_rate: bool = True
    costs: Costs = field(default_factory=Costs)
    grid: Grid = field(default_factory=Grid)
    walk_forward: WalkForward = field(default_factory=WalkForward)
    bootstrap: Bootstrap = field(default_factory=Bootstrap)
    windows: Windows = field(default_factory=Windows)

    def __post_init__(self):
        if self.execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {EXECUTIONS}")


# ------------------------------------------------------------------------ backtest


@dataclass(frozen=True)
class BacktestSpec:
    """One moving-average crossover on one ticker (``trendlab backtest --config``)."""

    ticker: str
    kind: str = "ema"
    fast: int = 50
    slow: int = 200
    band: float = 0.0
    position: str = "long_flat"
    execution: str = "next_close"
    bps: float | None = None  # per side; None = the study default for the asset class
    start: str | None = None
    end: str | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not 1 <= self.fast < self.slow:
            raise ValueError("need 1 <= fast < slow")
        if self.position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}")
        if self.execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {EXECUTIONS}")
        if self.bps is not None and self.bps < 0:
            raise ValueError("bps must be >= 0")
        if self.band < 0:
            raise ValueError("band must be >= 0")

    @property
    def allow_short(self) -> bool:
        return self.position == "long_short"


# ------------------------------------------------------------------------- loading


def _build(cls, data: dict, where: str):
    """Instantiate dataclass ``cls`` from a TOML table, recursively and strictly."""
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a table")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(names)}")
    kwargs = {}
    for key, value in data.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            value = _build(hint, value, f"{where}.{key}")
        elif isinstance(value, list):
            value = tuple(value)
        elif hint is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        kwargs[key] = value
    try:
        return cls(**kwargs)
    except TypeError as err:  # missing required key
        raise ValueError(f"{where}: {err}") from None


def _read(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_study(path: str | Path) -> StudyConfig:
    return _build(StudyConfig, _read(path), str(path))


def load_backtest(path: str | Path) -> BacktestSpec:
    return _build(BacktestSpec, _read(path), str(path))


@functools.cache
def study() -> StudyConfig:
    """The active study protocol, loaded once per process.

    ``$TRENDLAB_STUDY_CONFIG`` if set, else ``configs/study.toml`` if it exists
    (a source checkout), else the built-in defaults (which mirror that file).
    """
    env = os.environ.get(STUDY_ENV)
    if env:
        return load_study(env)
    if DEFAULT_STUDY_PATH.exists():
        return load_study(DEFAULT_STUDY_PATH)
    return StudyConfig()
