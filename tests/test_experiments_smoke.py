"""The experiments themselves run, and produce what the published reports contain.

These tests check the output of a quick run, ``trendlab run --quick --out DIR``:
fewer bootstrap draws and smaller grids, the same code paths. Point
``TRENDLAB_QUICK_DIR`` at that directory (CI does). Without it they are skipped,
because a quick run takes a minute or two.

What they guard: a change to an experiment that crashes it, drops a result the
README, site or report reads, or writes a non-finite number where a finite one is
published.
"""

import json
import math
import os
from pathlib import Path

import pytest

from trendlab.experiments import EXPERIMENTS

ROOT = Path(__file__).resolve().parents[1]
QUICK = os.environ.get("TRENDLAB_QUICK_DIR")
pytestmark = pytest.mark.skipif(not QUICK, reason="set TRENDLAB_QUICK_DIR to a quick-run output")


def _load(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text, f"{path} is not strict JSON"
    return json.loads(text)


def _quick_only_skips(section: str, key: str) -> bool:
    """Results a quick run legitimately leaves out: e04 skips the anchored walk-forward."""
    return section == "e04_walk_forward" and "anchored" in key


def test_every_experiment_ran_and_the_report_was_built():
    out = Path(QUICK)
    results = _load(out / "results.json")
    assert sorted(results) == sorted(EXPERIMENTS)
    for name in EXPERIMENTS:
        assert (out / "sections" / f"{name}.json").exists(), name
    assert (out / "report.html").stat().st_size > 10_000


def test_quick_run_produces_every_published_result_key():
    quick = _load(Path(QUICK) / "results.json")
    full = _load(ROOT / "reports" / "results.json")
    missing = {
        f"{s}.{k}"
        for s, d in full.items()
        for k in d
        if k not in quick.get(s, {}) and not _quick_only_skips(s, k)
    }
    assert not missing, (
        f"keys the published reports have but the code no longer writes: {sorted(missing)[:20]}"
    )
    extra = {f"{s}.{k}" for s, d in quick.items() for k in d if k not in full.get(s, {})}
    assert not extra, (
        f"new keys not in the committed reports (re-run `trendlab run`): {sorted(extra)[:20]}"
    )


def test_published_finite_numbers_are_finite_in_the_quick_run():
    quick = _load(Path(QUICK) / "results.json")
    full = _load(ROOT / "reports" / "results.json")
    became_null = [
        f"{s}.{k}"
        for s, d in full.items()
        for k, v in d.items()
        if isinstance(v, (int, float)) and math.isfinite(v) and quick.get(s, {}).get(k, 0) is None
    ]
    assert not became_null, (
        f"finite in the published run, null in the quick run: {became_null[:20]}"
    )


def test_site_builds_from_fresh_outputs(tmp_path):
    from trendlab.site import build_site

    index = build_site(Path(QUICK), tmp_path / "site")
    assert len(list((index.parent / "studies").glob("*.html"))) == len(EXPERIMENTS)
