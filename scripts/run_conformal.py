"""Step 5 (conformal part): split conformal and CQR on top of every base model, plus the
calibration-window ablation.

Calibration uses the 14-day calib split (forecasts produced with the model trained on the train
split only, so calibration data were never used for fitting); evaluation on the 7-day test split.

Usage: python scripts/run_conformal.py [--datasets electricity traffic]
Writes results/metrics/<dataset>/conformal.csv and conformal_calib_size.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t6 import conformal as cp  # noqa: E402
from t6 import data  # noqa: E402
from t6.experiment import FORECASTS, METRICS, load_forecasts, truth  # noqa: E402
from t6.metrics import interval_metrics  # noqa: E402

BASES = ["seasonal_naive", "linear_qr", "lightgbm_qr", "deepar_main"]
ALPHAS = [0.2, 0.1]
CALIB_DAYS = [1, 3, 7, 14]


def tags_for(name, base):
    return sorted(p.stem for p in (FORECASTS / name).glob(f"{base}_s*.npz"))


def run(name):
    ds = data.load(name)
    Yc = truth(ds, ds.origins("calib"))
    Yt = truth(ds, ds.origins("test"))
    rows, rows_k = [], []
    for base in BASES:
        for tag in tags_for(name, base):
            seed = int(tag.split("_s")[-1])
            F = load_forecasts(name, tag)
            Fc, Ft = F["F_calib"], F["F_test"]
            for alpha in ALPHAS:
                lo, hi = cp.base_interval(Ft, alpha)
                rows.append({"base": base, "seed": seed, "alpha": alpha, "method": "none",
                             **interval_metrics(Yt, lo, hi)})
                for method in ("split", "cqr"):
                    q = cp.calibrate(Fc, Yc, ds.scale, alpha, method)
                    lo, hi = cp.apply(Ft, ds.scale, q, alpha, method)
                    rows.append({"base": base, "seed": seed, "alpha": alpha, "method": method,
                                 **interval_metrics(Yt, lo, hi)})
            # calibration-window ablation (alpha = 0.1): use the last k days of the calib split
            for k in CALIB_DAYS:
                for method in ("split", "cqr"):
                    q = cp.calibrate(Fc[-k:], Yc[-k:], ds.scale, 0.1, method)
                    lo, hi = cp.apply(Ft, ds.scale, q, 0.1, method)
                    rows_k.append({"base": base, "seed": seed, "calib_days": k, "method": method,
                                   **interval_metrics(Yt, lo, hi)})
    df = pd.DataFrame(rows).rename(columns=lambda c: c.replace("picp", "coverage"))
    dk = pd.DataFrame(rows_k).rename(columns=lambda c: c.replace("picp", "coverage"))
    out = METRICS / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "conformal.csv", index=False)
    dk.to_csv(out / "conformal_calib_size.csv", index=False)
    summ = df.groupby(["base", "alpha", "method"])[["coverage", "width"]].agg(["mean", "std"])
    print(f"=== {name} ===\n{summ.round(4)}")
    print(dk.groupby(["base", "method", "calib_days"])[["coverage", "width"]].mean().round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["electricity", "traffic"])
    for nm in ap.parse_args().datasets:
        run(nm)
