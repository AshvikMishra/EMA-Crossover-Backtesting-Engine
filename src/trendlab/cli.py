"""Command-line interface: ``trendlab {run,backtest,fetch,list,site,verify-data}``."""

from __future__ import annotations

import argparse
import sys


def _cmd_run(args) -> int:
    from .experiments import run_experiments

    run_experiments(args.experiments or None, quick=args.quick, out_dir=args.out)
    return 0


def _cmd_site(args) -> int:
    from pathlib import Path

    from .experiments.common import REPO_ROOT, REPORTS_DIR
    from .site import build_site

    reports = Path(args.reports) if args.reports else REPORTS_DIR
    out = Path(args.out) if args.out else REPO_ROOT / "site"
    index = build_site(reports, out, repo_root=REPO_ROOT)
    print(f"[trendlab] site -> {index}")
    return 0


def _cmd_list(_args) -> int:
    import importlib

    from .experiments import EXPERIMENTS

    for name in EXPERIMENTS:
        mod = importlib.import_module(f"trendlab.experiments.{name}")
        print(f"{name:28s} {mod.TITLE}")
    return 0


def _cmd_fetch(args) -> int:
    from .data import load_fred, load_prices
    from .universe import ALL_TICKERS

    tickers = args.tickers or ALL_TICKERS
    for t in tickers:
        df = load_prices(t, refresh=args.refresh, offline=False)
        print(f"{t:8s} {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} bars)")
    load_fred("DTB3", refresh=args.refresh, offline=False)
    print("FRED DTB3 ok")
    return 0


def _cmd_verify_data(_args) -> int:
    from .data import DATA_DIR, read_manifest, verify_cache

    problems = verify_cache()
    if problems:
        for msg in problems:
            print(f"trendlab: data: {msg}", file=sys.stderr)
        return 1
    print(f"[trendlab] {len(read_manifest())} cached files match manifest hashes ({DATA_DIR})")
    return 0


BACKTEST_FLAGS = ("ticker", "kind", "fast", "slow", "band", "execution", "bps", "start", "end")


def backtest_spec(args):
    """Merge ``--config`` (if any) with command-line flags; flags win."""
    import dataclasses

    from .config import BacktestSpec, load_backtest

    spec = load_backtest(args.config) if args.config else None
    given = {k: getattr(args, k) for k in BACKTEST_FLAGS if getattr(args, k) is not None}
    if args.allow_short:
        given["position"] = "long_short"
    if spec is None:
        if "ticker" not in given:
            raise ValueError("give a ticker or --config")
        return BacktestSpec(**given)
    return dataclasses.replace(spec, **given)


def _cmd_backtest(args) -> int:
    from .engine import CostModel
    from .experiments.common import Context
    from .metrics import format_table
    from .strategies import MACrossover
    from .universe import EXTRA

    spec = backtest_spec(args)
    if spec.ticker in EXTRA:
        raise ValueError(f"{spec.ticker} is an index used for regime labels, not a tradable asset")
    ctx = Context()
    strat = MACrossover(
        fast=spec.fast,
        slow=spec.slow,
        kind=spec.kind,
        band=spec.band,
        allow_short=spec.allow_short,
    )
    overrides = {"execution": spec.execution}
    if spec.start:
        overrides["start"] = spec.start
    if spec.end:
        overrides["end"] = spec.end
        ctx.end = spec.end
    if spec.bps is not None:
        overrides["costs"] = CostModel.flat(spec.bps)
    res, bnh = ctx.pair(spec.ticker, strat, **overrides)
    keys = [
        "start",
        "end",
        "total_return",
        "cagr",
        "vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "exposure",
        "n_trades",
        "hit_rate",
    ]
    table = format_table({res.name: res.summary(bnh), "Buy & Hold": bnh.summary()}, keys)
    print(f"{spec.ticker}  execution={spec.execution}  costs={res.config.costs.bps:g}bp/side")
    print(table.T.to_string())
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trendlab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run research experiments and build reports/report.html")
    r.add_argument("experiments", nargs="*", help="e.g. e01 e03 (default: all)")
    r.add_argument("--quick", action="store_true", help="small grids / few simulations")
    r.add_argument("--out", default=None, help="output directory (default: reports/)")
    r.add_argument(
        "--config", default=None, help="study protocol TOML (default: configs/study.toml)"
    )
    r.set_defaults(func=_cmd_run)

    sub.add_parser("list", help="list experiments").set_defaults(func=_cmd_list)

    w = sub.add_parser("site", help="build the static report website from reports/")
    w.add_argument("--reports", default=None, help="reports directory (default: reports/)")
    w.add_argument("--out", default=None, help="output directory (default: site/)")
    w.set_defaults(func=_cmd_site)

    f = sub.add_parser("fetch", help="download / refresh cached market data")
    f.add_argument("tickers", nargs="*")
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(func=_cmd_fetch)

    sub.add_parser(
        "verify-data", help="check cached data files against manifest sha256 hashes"
    ).set_defaults(func=_cmd_verify_data)

    b = sub.add_parser("backtest", help="backtest one MA crossover against buy-and-hold")
    # defaults live in config.BacktestSpec; None here means "not given on the command line"
    b.add_argument("ticker", nargs="?", default=None)
    b.add_argument("--config", default=None, help="backtest TOML, e.g. configs/backtest/*.toml")
    b.add_argument("--fast", type=int, default=None, help="default 50")
    b.add_argument("--slow", type=int, default=None, help="default 200")
    b.add_argument("--kind", choices=["ema", "sma"], default=None, help="default ema")
    b.add_argument("--band", type=float, default=None, help="hysteresis band, e.g. 0.02")
    b.add_argument("--allow-short", action="store_true", help="long/short instead of long/flat")
    b.add_argument("--execution", choices=["next_close", "next_open", "same_close"], default=None)
    b.add_argument("--bps", type=float, default=None, help="cost per side in bp")
    b.add_argument("--start")
    b.add_argument("--end")
    b.set_defaults(func=_cmd_backtest)

    args = p.parse_args(argv)
    if args.cmd == "run" and args.config:
        # must happen before trendlab.experiments is imported: the protocol is read once
        import os

        from .config import STUDY_ENV, load_study, study

        wanted = load_study(args.config)  # fail fast on a bad file
        loaded = sys.modules.get("trendlab.experiments.common")
        if loaded is not None and loaded.STUDY != wanted:
            raise SystemExit("trendlab: --config must be applied in a fresh process")
        os.environ[STUDY_ENV] = args.config
        study.cache_clear()
    if getattr(args, "out", None) is None and args.cmd == "run":
        from .experiments.common import REPORTS_DIR

        args.out = REPORTS_DIR
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as err:
        print(f"trendlab: error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
