"""Shared fixtures: a small synthetic hourly panel that goes through the real ``t6.data.load``.

``load`` reads ``data/processed/<name>.npz`` when it exists, so the tests write a synthetic cache
file into a temporary folder and point ``t6.data.PROCESSED`` at it. Nothing is downloaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from t6 import data

DAYS = 60          # 32 train + 7 tune + 14 calib + 7 test days
N_SERIES = 3
LATE_START = 100   # series 2 is only observed from this hour on (NaN before), as in the real data


def synthetic_panel(days=DAYS, n=N_SERIES, seed=0):
    """Positive series with a daily and a weekly cycle, different scales and a late start."""
    rng = np.random.default_rng(seed)
    T = days * 24
    t = np.arange(T)[:, None]
    scales = np.array([1.0, 50.0, 1000.0][:n])[None, :]
    daily = 1 + 0.5 * np.sin(2 * np.pi * t / 24)
    weekly = 1 + 0.2 * np.sin(2 * np.pi * t / 168)
    noise = 1 + 0.05 * rng.standard_normal((T, n))
    values = (scales * daily * weekly * noise).astype(np.float32)
    if n > 2:
        values[:LATE_START, 2] = np.nan
    index = pd.date_range("2014-01-01", periods=T, freq="h")
    return values, index


def write_cache(folder, name, values, index):
    np.savez_compressed(folder / f"{name}.npz", values=values,
                        index=index.values.astype("datetime64[ns]"))


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """Temporary data/processed folder used by ``data.load``."""
    monkeypatch.setattr(data, "PROCESSED", tmp_path)
    return tmp_path


@pytest.fixture
def toy(cache_dir):
    """A loaded synthetic dataset with the project's chronological splits."""
    values, index = synthetic_panel()
    write_cache(cache_dir, "electricity", values, index)
    return data.load("electricity")
