"""Group-conditional (Mondrian) conformal calibration, to target per-series coverage.

Plain split conformal / CQR guarantee only *marginal* coverage, averaged over all series; Section 4
of the report shows 6-13% of series below 80% coverage at a nominal 90%. Exact conditional coverage
is impossible without assumptions (Foygel Barber et al., 2021, https://doi.org/10.1093/imaiai/iaaa017),
but Mondrian conformal (Vovk, Gammerman & Shafer, 2005, ch. 4, https://doi.org/10.1007/b106715)
guarantees coverage within each group of a fixed partition. We compare, for CQR at 90%:
  * global  : one qhat per horizon pooled over all series (the method of the main study)
  * group5  : 5 groups of series formed on the *tune* split by the base model's own per-series
              90% coverage (so the partition does not reuse the calibration data)
  * scale5  : 5 groups by the quintile of the series scale s_i
  * series  : one qhat per series (336 calibration scores each: 14 days x 24 h)
Calibration on the 14-day calib split, evaluation on the test week, saved forecasts only.

Usage: python scripts/run_mondrian.py [--datasets electricity traffic]
Writes results/metrics/<ds>/mondrian.csv and results/tables/mondrian.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t6 import conformal as cp, data  # noqa: E402
from t6.experiment import FORECASTS, METRICS, RESULTS, load_forecasts, truth  # noqa: E402

ALPHA = 0.1
BASES = {"lightgbm_qr": "LightGBM QR", "deepar_main_desk": "DeepAR Gaussian",
         "deepar_student_t_desk": "DeepAR Student-t", "patchtst": "PatchTST", "chronos2": "Chronos-2"}


def per_series_cov(Y, lo, hi):
    inside = np.where(np.isnan(Y), np.nan, (Y >= lo) & (Y <= hi))
    return np.nanmean(inside, axis=(0, 2))


def quintiles(x):
    r = pd.Series(x).rank(method="first")
    return pd.qcut(r, 5, labels=False).to_numpy()


def summary(Y, lo, hi, scale):
    m = ~np.isnan(Y)
    ps = per_series_cov(Y, lo, hi)
    ps = ps[~np.isnan(ps)]
    return {"coverage": float(((Y >= lo) & (Y <= hi))[m].mean()),
            "width": float(np.nansum(np.where(m, hi - lo, 0)) / np.nansum(np.abs(Y))),
            "p10_series": float(np.percentile(ps, 10)), "below80": float((ps < 0.8).mean()),
            "worst": float(ps.min())}


def run(name):
    ds = data.load(name)
    Yu, Yc, Yt = (truth(ds, ds.origins(s)) for s in ("tune", "calib", "test"))
    rows = []
    for base in BASES:
        for f in sorted((FORECASTS / name).glob(f"{base}_s*.npz")):
            F = load_forecasts(name, f.stem)
            Fc, Ft = F["F_calib"], F["F_test"]
            lo, hi = cp.base_interval(Ft, ALPHA)
            rows.append({"base": base, "seed": f.stem, "method": "raw", **summary(Yt, lo, hi, ds.scale)})
            q = cp.calibrate(Fc, Yc, ds.scale, ALPHA, "cqr")
            lo, hi = cp.apply(Ft, ds.scale, q, ALPHA, "cqr")
            rows.append({"base": base, "seed": f.stem, "method": "global", **summary(Yt, lo, hi, ds.scale)})
            parts = [("scale5", quintiles(ds.scale)), ("series", np.arange(ds.N))]
            if "F_tune" in F:  # Chronos-2 has no tune-split forecasts, so no group5 for it
                ul, uh = cp.base_interval(F["F_tune"], ALPHA)
                parts.insert(0, ("group5", quintiles(np.nan_to_num(per_series_cov(Yu, ul, uh), nan=1 - ALPHA))))
            for method, groups in parts:
                q = cp.calibrate_groups(Fc, Yc, ds.scale, ALPHA, groups)
                lo, hi = cp.apply_groups(Ft, ds.scale, q, ALPHA)
                rows.append({"base": base, "seed": f.stem, "method": method, **summary(Yt, lo, hi, ds.scale)})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / name / "mondrian.csv", index=False)
    return df.groupby(["base", "method"], sort=False).mean(numeric_only=True).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["electricity", "traffic"])
    a = ap.parse_args()
    out = ["# Group-conditional (Mondrian) CQR, nominal 90%\n",
           "coverage / width = marginal; p10 = 10th percentile of per-series coverage; <80% = share of "
           "series below 0.80; worst = lowest per-series coverage. Mean over seeds.\n"]
    for nm in a.datasets:
        d = run(nm)
        out += [f"\n### {nm.capitalize()}\n", "| Base | method | coverage | width | p10 series | <80% | worst |",
                "|---|---|---|---|---|---|---|"]
        out += [f"| {BASES[r.base]} | {r.method} | {r.coverage:.3f} | {r.width:.3f} | {r.p10_series:.3f} | "
                f"{r.below80:.3f} | {r.worst:.3f} |" for r in d.itertuples()]
        print(d.round(3).to_string())
    (RESULTS / "tables" / "mondrian.md").write_text("\n".join(out) + "\n", encoding="utf-8")
