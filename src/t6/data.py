"""Data loading and chronological splits.

Datasets (hourly, as used in the DeepAR paper, Salinas et al. 2020, https://arxiv.org/abs/1704.04110):
  * electricity: UCI ElectricityLoadDiagrams20112014, 370 customers
    https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
  * traffic: UCI PEMS-SF, 963 freeway sensors (occupancy in [0, 1])
    https://archive.ics.uci.edu/dataset/204/pems+sf

We use the pre-processed hourly versions released with GluonTS (Alexandrov et al., 2020,
https://github.com/awslabs/gluonts) under the names ``electricity_nips`` / ``traffic_nips``.
They are the exact versions used by DeepAR and by Salinas et al. (2019, GP-copula,
https://arxiv.org/abs/1910.03002): same number of series and same 7-day rolling test period.
Download URL: https://github.com/mbohlkeschneider/gluon-ts/tree/mv_release/datasets
"""
from __future__ import annotations

import json
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
URL = "https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/mv_release/datasets/{name}.tar.gz"
NAMES = {"electricity": "electricity_nips", "traffic": "traffic_nips"}

DAY = 24
TEST_DAYS = 7     # 7 rolling 24-h windows, the DeepAR test protocol
CALIB_DAYS = 14   # conformal calibration (largest window used in the ablation)
TUNE_DAYS = 7     # hyperparameter tuning / early stopping


@dataclass
class Dataset:
    name: str
    values: np.ndarray          # (T, N) float32, NaN where a series is not observed yet
    index: pd.DatetimeIndex     # length T, hourly
    splits: dict = field(default_factory=dict)  # name -> (start, end) time indices, end exclusive
    scale: np.ndarray | None = None  # (N,) mean |z| on the training split, used to normalise

    @property
    def T(self):
        return self.values.shape[0]

    @property
    def N(self):
        return self.values.shape[1]

    def origins(self, split: str, step: int = DAY) -> np.ndarray:
        """Forecast origins (index of the first forecast hour) for rolling 24-h-ahead forecasts."""
        s, e = self.splits[split]
        return np.arange(s, e - DAY + 1, step)

    def time_features(self) -> np.ndarray:
        """(T, 2) hour-of-day and day-of-week scaled to [-0.5, 0.5] (GluonTS convention)."""
        hod = self.index.hour.values / 23.0 - 0.5
        dow = self.index.day_of_week.values / 6.0 - 0.5
        return np.stack([hod, dow], axis=1).astype(np.float32)


def download(name: str) -> Path:
    gname = NAMES[name]
    RAW.mkdir(parents=True, exist_ok=True)
    tgz = RAW / f"{gname}.tar.gz"
    if not tgz.exists():
        print(f"downloading {URL.format(name=gname)}")
        urllib.request.urlretrieve(URL.format(name=gname), tgz)
    if not (RAW / gname / "train" / "data.json").exists():
        with tarfile.open(tgz) as tf:
            tf.extractall(RAW, filter="data")
    return RAW / gname


def _read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def build(name: str) -> Dataset:
    """Rebuild the full (train + 7 test days) series as a dense (T, N) matrix."""
    d = download(name)
    train = _read_jsonl(d / "train" / "data.json")
    test = _read_jsonl(d / "test" / "data.json")
    n = len(train)
    starts = [pd.Timestamp(r["start"]) for r in train]
    train_end = max(s + pd.Timedelta(hours=len(r["target"])) for s, r in zip(starts, train))
    # the last test entry of each series is the longest window (train end + 7 days)
    last = {}
    for r in test:
        sid = int(r["feat_static_cat"][0])
        end = pd.Timestamp(r["start"]) + pd.Timedelta(hours=len(r["target"]))
        if sid not in last or end > last[sid][0]:
            last[sid] = (end, r)
    full_end = max(v[0] for v in last.values())
    global_start = min(starts)
    index = pd.date_range(global_start, full_end - pd.Timedelta(hours=1), freq="h")
    T = len(index)
    values = np.full((T, n), np.nan, dtype=np.float32)
    for r, s in zip(train, starts):
        sid = int(r["feat_static_cat"][0])
        end, tr = last[sid]
        ts = pd.Timestamp(tr["start"])
        a = int((ts - global_start) / pd.Timedelta(hours=1))
        values[a:a + len(tr["target"]), sid] = np.asarray(tr["target"], dtype=np.float32)
        a = int((s - global_start) / pd.Timedelta(hours=1))
        values[a:a + len(r["target"]), sid] = np.asarray(r["target"], dtype=np.float32)
    test_start = int((train_end - global_start) / pd.Timedelta(hours=1))
    assert T - test_start == TEST_DAYS * DAY, (T, test_start)
    return Dataset(name=name, values=values, index=index)


def load(name: str) -> Dataset:
    """``name`` is "electricity" / "traffic", or "<name>_w<k>" for the rolling-origin fold whose test
    week ends k weeks before the paper's test week (the last k weeks are dropped, all splits move back)."""
    base, _, w = name.partition("_w")
    k = int(w) if w else 0
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED / f"{base}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        ds = Dataset(base, z["values"], pd.DatetimeIndex(pd.to_datetime(z["index"])))
    else:
        ds = build(base)
        np.savez_compressed(cache, values=ds.values, index=ds.index.values.astype("datetime64[ns]"))
    if k:
        cut = ds.T - k * TEST_DAYS * DAY
        ds = Dataset(name, ds.values[:cut], ds.index[:cut])
    T = ds.T
    te = T - TEST_DAYS * DAY
    ca = te - CALIB_DAYS * DAY
    tu = ca - TUNE_DAYS * DAY
    ds.splits = {"train": (0, tu), "tune": (tu, ca), "calib": (ca, te), "test": (te, T)}
    tr = ds.values[:tu]
    ds.scale = np.nanmean(np.abs(tr), axis=0).astype(np.float32) + 1e-8
    return ds


def describe(ds: Dataset) -> dict:
    out = {"name": ds.name, "series": ds.N, "hours": ds.T,
           "start": str(ds.index[0]), "end": str(ds.index[-1]),
           "missing_frac": float(np.isnan(ds.values).mean())}
    for k, (s, e) in ds.splits.items():
        out[k] = f"{ds.index[s]} -> {ds.index[e - 1]} ({e - s} h)"
    return out


if __name__ == "__main__":
    for nm in NAMES:
        print(json.dumps(describe(load(nm)), indent=1))
