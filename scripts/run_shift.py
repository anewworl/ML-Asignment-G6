"""Step 6 (extension): conformal prediction under distribution shift.

Standard split conformal / CQR assume exchangeable data (Vovk et al., 2005), which time series
violate. We compare, on a 21-day online stream (calib + test splits, one forecast origin per day):
  * none     : the base model's own 90% interval
  * cqr      : static CQR calibrated once on the tune split (Romano et al., 2019, https://arxiv.org/abs/1905.03222)
  * aci      : Adaptive Conformal Inference on top of CQR, one alpha_t per series, updated daily
               (Gibbs & Candes, 2021, https://arxiv.org/abs/2106.00170)
  * enbpi    : EnbPI-style sliding window of the last 7 days of residuals per series
               (Xu & Xie, 2021, https://arxiv.org/abs/2010.09107; see note below)
  * enbpi+aci: both.
Scenarios:
  * natural  : the real data.
  * shift    : synthetic regime change starting on day 8 of the stream. A random 30% of the series
               get a 30% level increase plus extra noise with std 0.15 * s_i (e.g. new equipment on
               a customer's site). The forecasting models are NOT retrained, they only see the
               shifted values as new context, as would happen in production.
Base models: DeepAR (main config, retrained here with the same seeds and saved as checkpoints)
and linear QR. Note on EnbPI: the original method also uses a bootstrap ensemble of point models
with leave-one-out residuals; we keep the base model fixed and only reproduce its key ingredient,
the sliding window of recent residuals, so the comparison isolates the calibration strategy.

Usage: python scripts/run_shift.py [--datasets electricity traffic] [--seeds 0 1 2]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t6 import conformal as cp  # noqa: E402
from t6 import data  # noqa: E402
from t6.baselines import LinearQR, flatten, make_features, predict_grid, train_origins  # noqa: E402
from t6.deepar import DeepAR  # noqa: E402
from t6.experiment import METRICS, RESULTS, load_config, truth  # noqa: E402

ALPHA = 0.1
GAMMAS = [0.01, 0.05, 0.1]
WINDOW = 7
SHIFT_DAY = 7
FRAC, LEVEL, NOISE = 0.3, 0.3, 0.15
CKPT = RESULTS / "checkpoints"


def shifted_copy(ds, seed=123):
    rng = np.random.default_rng(seed)
    affected = rng.random(ds.N) < FRAC
    t0 = ds.splits["calib"][0] + SHIFT_DAY * 24
    v = ds.values.copy()
    noise = rng.normal(0, NOISE, size=v[t0:].shape) * ds.scale[None, :]
    v[t0:, affected] = np.clip(v[t0:, affected] * (1 + LEVEL) + noise[:, affected], 0, None)
    return v, affected


def deepar_model(ds, seed):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "deepar_main.yaml")
    m = DeepAR(ds.N, seed=seed, **cfg["defaults"])
    CKPT.mkdir(parents=True, exist_ok=True)
    f = CKPT / f"{ds.name}_deepar_main_s{seed}.pt"
    if f.exists():
        m.net.load_state_dict(torch.load(f, map_location=m.device))
    else:
        m.fit(ds.values, ds.time_features(), ds.splits["train"][1], ds.origins("tune"), log=lambda s: None)
        torch.save(m.net.state_dict(), f)
    return m


def linear_model(ds, seed):
    tr = train_origins(ds, int(ds.origins("test")[0]))
    X, Y, _ = make_features(ds, tr)
    X, y = flatten(X, Y, np.random.default_rng(seed), 1_000_000)
    return LinearQR(seed=seed).fit(X, y)


def forecasts(model, kind, ds, values, origins):
    if kind == "deepar":
        return model.predict_quantiles(values, ds.time_features(), origins)
    orig_vals = ds.values
    ds.values = values
    X = make_features(ds, origins)[0]
    ds.values = orig_vals
    return predict_grid(model, np.nan_to_num(X), ds.scale)


def run(name, seeds):
    ds = data.load(name)
    cal_o = ds.origins("tune")
    stream_o = np.concatenate([ds.origins("calib"), ds.origins("test")])
    rows, daily = [], []
    for seed in seeds:
        models = {"deepar": deepar_model(ds, seed), "linear_qr": linear_model(ds, seed)}
        for scen in ("natural", "shift"):
            if scen == "natural":
                vals, affected = ds.values, np.zeros(ds.N, bool)
            else:
                vals, affected = shifted_copy(ds)
            Yc = truth(ds, cal_o)
            ds_vals = ds.values
            ds.values = vals
            Ys = truth(ds, stream_o)
            ds.values = ds_vals
            for kind, model in models.items():
                Fc = forecasts(model, kind, ds, vals, cal_o)
                Fs = forecasts(model, kind, ds, vals, stream_o)
                cal_scores = cp.scores_cqr(Fc, Yc, ds.scale, ALPHA)
                methods = {"none": None, "cqr": (0.0, None)}
                methods.update({f"aci_g{g}": (g, None) for g in GAMMAS})
                methods["enbpi_w7"] = (0.0, WINDOW)
                methods.update({f"enbpi_w7+aci_g{g}": (g, WINDOW) for g in GAMMAS})
                for mname, spec in methods.items():
                    degenerate = 0.0
                    if spec is None:
                        lo, hi = cp.base_interval(Fs, ALPHA)
                    elif mname == "cqr":
                        q = cp.calibrate(Fc, Yc, ds.scale, ALPHA, "cqr")
                        lo, hi = cp.apply(Fs, ds.scale, q, ALPHA, "cqr")
                    else:
                        lo, hi, traj = cp.aci(Fs, Ys, ds.scale, cal_scores, ALPHA, gamma=spec[0],
                                              method="cqr", window=spec[1])
                        # alpha_t <= 0 means ACI asks for an infinite interval; we use the largest score
                        degenerate = float((traj <= 0).mean())
                    cover = (Ys >= lo) & (Ys <= hi)
                    valid = ~np.isnan(Ys)
                    wd = np.where(valid, hi - lo, 0.0)
                    ay = np.where(valid, np.abs(Ys), 0.0)

                    def nwidth(days=slice(None), series=slice(None)):
                        # normalised width: sum of widths / sum |y| (same definition as metrics.py)
                        return float(wd[days][:, series].sum() / max(ay[days][:, series].sum(), 1e-12))
                    post = np.arange(len(stream_o)) >= SHIFT_DAY

                    def cov(mask_series, mask_days=slice(None)):
                        c, v = cover[mask_days][:, mask_series], valid[mask_days][:, mask_series]
                        return float(c[v].mean()) if v.any() else np.nan

                    rows.append({"scenario": scen, "base": kind, "seed": seed, "method": mname,
                                 "coverage": cov(slice(None)),
                                 "coverage_post": cov(slice(None), post),
                                 "coverage_affected_post": cov(affected, post) if affected.any() else np.nan,
                                 "coverage_unaffected_post": cov(~affected, post),
                                 "width": nwidth(),
                                 "degenerate_frac": degenerate,
                                 "width_affected_post": nwidth(post, affected)
                                 if affected.any() else np.nan})
                    for d in range(len(stream_o)):
                        for grp, msk in (("affected", affected), ("unaffected", ~affected)):
                            if msk.any():
                                daily.append({"scenario": scen, "base": kind, "seed": seed, "method": mname,
                                              "day": d, "group": grp, "coverage": cov(msk, slice(d, d + 1)),
                                              "width": nwidth(slice(d, d + 1), msk)})
                print(f"[{name}] seed={seed} {scen} {kind} done", flush=True)
    out = METRICS / name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "shift.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "shift_daily.csv", index=False)
    cols = ["coverage", "coverage_post", "coverage_affected_post", "coverage_unaffected_post", "width", "degenerate_frac"]
    print(df.groupby(["scenario", "base", "method"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["electricity", "traffic"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    for nm in a.datasets:
        run(nm, a.seeds)
