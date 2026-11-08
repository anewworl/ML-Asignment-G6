"""Shared helpers for the experiment scripts: config loading, truth tensors, saving, hardware info."""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import yaml

from . import HORIZON
from .data import ROOT, Dataset

RESULTS = ROOT / "results"
FORECASTS = RESULTS / "forecasts"   # large .npz files, git-ignored
METRICS = RESULTS / "metrics"       # small .json files, committed
SPLITS = ("tune", "calib", "test")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def truth(ds: Dataset, origins: np.ndarray) -> np.ndarray:
    t = origins[:, None] + np.arange(HORIZON)[None, :]
    return ds.values[t].transpose(0, 2, 1)  # (n_o, N, H)


def save_forecasts(dataset: str, tag: str, forecasts: dict):
    d = FORECASTS / dataset
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{tag}.npz", **{k: v.astype(np.float32) for k, v in forecasts.items()})


def load_forecasts(dataset: str, tag: str) -> dict:
    z = np.load(FORECASTS / dataset / f"{tag}.npz")
    return {k: z[k] for k in z.files}


def save_metrics(dataset: str, tag: str, record: dict):
    d = METRICS / dataset
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{tag}.json", "w") as f:
        json.dump(record, f, indent=1)


def hardware() -> dict:
    info = {"cpu": platform.processor(), "python": platform.python_version()}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info
