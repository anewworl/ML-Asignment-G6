"""Extension on *real* distribution shift: public holidays and six weeks of drift with frozen models.

The main shift study (run_shift.py) uses a synthetic level shift. Here nothing is simulated:
  * models are trained on the earliest rolling fold ("<ds>_w3", training ends 2014-07-21 for
    Electricity and 2008-05-04 for Traffic) and then kept frozen;
  * static CQR is calibrated once on that fold's tune week;
  * all methods then run online over the following 6 weeks (the fold's calib + test weeks and the
    3 later weeks up to the end of the data), which contain a public holiday:
      - Traffic: Memorial Day, Monday 2008-05-26 (US federal holiday, https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/ )
      - Electricity: Assumption Day, Friday 2014-08-15 (national holiday in Portugal, where the
        customers are located, Trindade 2015, https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 )
Methods are those of run_shift.py: the model's own 90% interval, static CQR (Romano et al., 2019),
ACI (Gibbs & Candes, 2021), the EnbPI-style 7-day residual window (Xu & Xie, 2021) and window + ACI.
We report coverage over the whole stream, on the holiday hours, on the other weekday hours, and
coverage per week of the stream (does static calibration decay as the frozen model ages?).

Usage: python scripts/run_shift_real.py   (needs the _w3 DeepAR checkpoints of scripts/run_rolling.sh)
Writes results/metrics/<ds>/shift_real.csv, shift_real_weekly.csv, figures/shift_real.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_shift import ALPHA, CKPT, linear_model, forecasts  # noqa: E402
from summarize import FIG, MUTED, PAL, plt  # noqa: E402
from t6 import conformal as cp, data  # noqa: E402
from t6.deepar import DeepAR  # noqa: E402
from t6.experiment import METRICS, load_config, truth  # noqa: E402

HOLIDAY = {"electricity": "2014-08-15", "traffic": "2008-05-26"}
SEED = 0
METHODS = {"none": None, "cqr": (0.0, None), "aci_g0.05": (0.05, None), "enbpi_w7": (0.0, 7),
           "enbpi_w7+aci_g0.1": (0.1, 7)}
LABELS = {"none": "model's own", "cqr": "static CQR", "aci_g0.05": "ACI γ=0.05",
          "enbpi_w7": "7-day window", "enbpi_w7+aci_g0.1": "window + ACI γ=0.1"}


def frozen_dataset(name):
    """Full data, but splits and scales of the earliest fold, so the models only saw data up to it."""
    fold = data.load(f"{name}_w3")
    ds = data.load(name)
    ds.splits = dict(fold.splits)
    ds.splits["stream"] = (fold.splits["calib"][0], ds.T)
    ds.scale = fold.scale
    return ds, fold


def deepar(ds, fold, exp, likelihood):
    cfg = load_config(ROOT / "configs" / "rolling_deepar.yaml")
    m = DeepAR(ds.N, seed=SEED, **{**cfg["defaults"], "likelihood": likelihood})
    m.net.load_state_dict(torch.load(CKPT / f"{fold.name}_deepar_{exp}_s{SEED}.pt", map_location=m.device))
    return m


def run(name):
    ds, fold = frozen_dataset(name)
    cal_o, stream_o = ds.origins("tune"), ds.origins("stream")
    Yc, Ys = truth(ds, cal_o), truth(ds, stream_o)
    hours = stream_o[:, None] + np.arange(Ys.shape[-1])[None, :]           # (n_o, H) time index
    stamp = ds.index[hours.ravel()].to_numpy().reshape(hours.shape)
    date = pd.DatetimeIndex(stamp.ravel()).normalize().to_numpy().reshape(hours.shape)
    holiday = date == np.datetime64(HOLIDAY[name])
    weekday = (pd.DatetimeIndex(stamp.ravel()).dayofweek.to_numpy().reshape(hours.shape) < 5) & ~holiday
    week = (hours - hours[0, 0]) // (7 * 24)
    models = {"deepar_main": ("deepar", deepar(ds, fold, "main", "gaussian")),
              "deepar_student_t": ("deepar", deepar(ds, fold, "student_t", "student_t")),
              "linear_qr": ("linear", linear_model(ds, SEED))}
    rows, weekly, daily = [], [], []
    for base, (kind, model) in models.items():
        Fc = forecasts(model, kind, ds, ds.values, cal_o)
        Fs = forecasts(model, kind, ds, ds.values, stream_o)
        cal_scores = cp.scores_cqr(Fc, Yc, ds.scale, ALPHA)
        for mname, spec in METHODS.items():
            if spec is None:
                lo, hi = cp.base_interval(Fs, ALPHA)
            elif mname == "cqr":
                lo, hi = cp.apply(Fs, ds.scale, cp.calibrate(Fc, Yc, ds.scale, ALPHA, "cqr"), ALPHA, "cqr")
            else:
                lo, hi, _ = cp.aci(Fs, Ys, ds.scale, cal_scores, ALPHA, gamma=spec[0], method="cqr", window=spec[1])
            valid = ~np.isnan(Ys)
            cover = (Ys >= lo) & (Ys <= hi)
            width = np.where(valid & np.isfinite(hi - lo), hi - lo, 0.0)

            def cov(mask):  # mask over (n_o, H), applied to every series
                m = valid & mask[:, None, :]
                return float(cover[m].mean())

            rows.append({"base": base, "method": mname, "coverage": cov(np.ones_like(holiday)),
                         "coverage_holiday": cov(holiday), "coverage_weekday": cov(weekday),
                         "width": float(width.sum() / np.nansum(np.abs(Ys)))})
            for w in np.unique(week):
                weekly.append({"base": base, "method": mname, "week": int(w) + 1, "coverage": cov(week == w)})
            for d in np.unique(date):
                daily.append({"base": base, "method": mname, "date": pd.Timestamp(d), "coverage": cov(date == d)})
        print(f"[{name}] {base} done", flush=True)
    out = METRICS / name
    df, dw, dd = pd.DataFrame(rows), pd.DataFrame(weekly), pd.DataFrame(daily)
    df.to_csv(out / "shift_real.csv", index=False)
    dw.to_csv(out / "shift_real_weekly.csv", index=False)
    dd.to_csv(out / "shift_real_daily.csv", index=False)
    print(df.round(3).to_string())
    print(dw.pivot_table(index=["base", "method"], columns="week", values="coverage").round(3).to_string())
    return dd


if __name__ == "__main__":
    daily = {nm: run(nm) for nm in ("electricity", "traffic")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (nm, dd) in zip(axes, daily.items()):
        d = dd[dd.base == "deepar_student_t"]
        for c, m in enumerate(METHODS):
            s = d[d.method == m].sort_values("date")
            ax.plot(s.date, s.coverage, color=PAL[c], lw=1.4, marker="o", ms=2.5, label=LABELS[m])
        ax.axhline(0.9, color=MUTED, lw=1, ls="--")
        ax.axvline(pd.Timestamp(HOLIDAY[nm]) + pd.Timedelta(hours=12), color="#b03030", lw=1, ls=":")
        ax.set_title(f"{nm.capitalize()}: daily 90% coverage, frozen DeepAR-t", loc="left")
        ax.tick_params(axis="x", labelsize=7.5, rotation=30)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "shift_real.png", dpi=160)
