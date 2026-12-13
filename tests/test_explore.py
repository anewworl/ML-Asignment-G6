"""Smoke test of scripts/explore_data.py on the synthetic panel (figures go to a temporary folder)."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from t6 import data  # noqa: E402

from conftest import synthetic_panel, write_cache  # noqa: E402


@pytest.fixture
def explore(monkeypatch, cache_dir, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import explore_data
    monkeypatch.setattr(explore_data, "FIG", tmp_path / "figures")
    monkeypatch.setattr(explore_data, "TABLES", tmp_path / "tables")
    for name, seed in (("electricity", 0), ("traffic", 1)):
        write_cache(cache_dir, name, *synthetic_panel(seed=seed))
    return explore_data


def test_acf_of_a_daily_cycle(explore, toy):
    acf = explore.mean_acf(toy)
    assert acf[0] == pytest.approx(1)
    assert acf[24] > 0.8, "the synthetic series repeat every 24 hours"
    assert acf[12] < 0, "half a day apart the daily sine is in opposite phase"


def test_main_writes_every_figure_and_the_table(explore, tmp_path):
    explore.main(["electricity", "traffic"])
    figs = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert figs == {"eda_splits.png", "eda_series_electricity.png", "eda_series_traffic.png",
                    "eda_scales.png", "eda_acf.png", "eda_observed.png"}
    table = (tmp_path / "tables" / "eda.md").read_text(encoding="utf-8")
    assert "| electricity |" in table and "| traffic |" in table


def test_stats_on_known_panel(explore, toy):
    r = explore.stats(toy)
    assert r["series"] == toy.N and r["hours"] == toy.T
    assert r["near_zero_scale"] == 0
    assert 0 < r["missing"] < 0.05
    s = toy.scale
    assert r["scale_ratio_q90_q10"] == pytest.approx(np.quantile(s, 0.9) / np.quantile(s, 0.1))
    assert r["scale_med"] == pytest.approx(np.median(s))
