"""Extra analysis on saved forecasts: extended model table, ensembles, calibration diagnostics,
conditional (per-series) coverage, coverage by horizon, interval score and conformal for the new models.

Usage: python scripts/run_extra_analysis.py
Needs the forecast files of: run_baselines.py, run_deepar.py --config configs/deepar_extra.yaml,
run_extra_models.py. Writes results/tables/extra.md, results/metrics/<ds>/extra_*.csv and
figures/extra_*.png.

* Quantile averaging ("Vincentization") of forecasts: Lichtendahl, Grushka-Cockayne & Winkler (2013),
  https://doi.org/10.1287/mnsc.1120.1667 .
* Interval (Winkler) score: Gneiting & Raftery (2007), https://doi.org/10.1198/016214506000001437 ,
  IS = (u - l) + 2/alpha (l - y)_+ + 2/alpha (y - u)_+, normalised by sum |y|.
* PIT / probabilistic calibration: Gneiting, Balabdaoui & Raftery (2007),
  https://doi.org/10.1111/j.1467-9868.2007.00587.x .
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from summarize import FIG, MUTED, PAL, PAPER, TABLES, plt  # noqa: E402
from t6 import LEVELS, conformal as cp, data  # noqa: E402
from t6.experiment import FORECASTS, METRICS, load_forecasts, truth  # noqa: E402
from t6.metrics import evaluate, interval_metrics  # noqa: E402

DATASETS = ["electricity", "traffic"]
LV = np.asarray(LEVELS)
MODELS = {  # tag prefix -> label
    "seasonal_naive": "Seasonal naive", "ets": "AutoETS (local, m=24)", "linear_qr": "Linear QR",
    "lightgbm_qr": "LightGBM QR", "patchtst": "PatchTST (quantile head)", "chronos2": "Chronos-2 (pretrained)",
    "deepar_main_desk": "DeepAR Gaussian", "deepar_student_t_desk": "DeepAR Student-t",
    "deepar_student_t_long": "DeepAR Student-t, 600-epoch cap", "deepar_student_t_h80": "DeepAR Student-t, 80 cells",
    "deepar_full_gaussian": "DeepAR Gaussian, trained on all pre-test data",
    "deepar_full_student_t": "DeepAR Student-t, trained on all pre-test data",
}
ENSEMBLES = {
    "ens_deepar_t_seeds": ("DeepAR Student-t, 3-seed quantile average", ["deepar_student_t_desk"]),
    "ens_patchtst_seeds": ("PatchTST, 3-seed quantile average", ["patchtst"]),
    "ens_deepar_t_lgbm": ("DeepAR-t + LightGBM QR", ["deepar_student_t_desk", "lightgbm_qr"]),
    "ens_all_global": ("DeepAR-t + LightGBM + PatchTST + Chronos-2", ["deepar_student_t_desk", "lightgbm_qr", "patchtst", "chronos2"]),
}
SHOW = ["seasonal_naive", "ets", "lightgbm_qr", "patchtst", "chronos2", "deepar_main_desk", "deepar_student_t_desk"]


def forecasts(name, prefix, split="test"):
    out = []
    for f in sorted((FORECASTS / name).glob(f"{prefix}_s*.npz")):
        z = load_forecasts(name, f.stem)
        if f"F_{split}" in z:
            out.append(z[f"F_{split}"])
    return out


def interval_score(Y, F, alpha):
    lo, hi = cp.base_interval(F, alpha)
    m = ~np.isnan(Y)
    y, l, u = Y[m], lo[m], hi[m]
    s = (u - l) + 2 / alpha * np.maximum(l - y, 0) + 2 / alpha * np.maximum(y - u, 0)
    return float(s.sum() / np.abs(y).sum())


def diagnostics(Y, F):
    m = ~np.isnan(Y)
    obs = np.array([(Y[m] <= F[..., k][m]).mean() for k in range(len(LV))])
    lo, hi = cp.base_interval(F, 0.1)
    inside = np.where(m, (Y >= lo) & (Y <= hi), np.nan)
    per_series = np.nanmean(inside, axis=(0, 2))                 # (N,)
    by_h = np.nanmean(inside, axis=(0, 1))                       # (H,)
    w_h = np.nansum(hi - lo, axis=(0, 1)) / np.nansum(np.abs(Y), axis=(0, 1))
    return {"qce": float(np.abs(obs - LV).mean()), "is80": interval_score(Y, F, 0.2), "is90": interval_score(Y, F, 0.1),
            "series_cov_p10": float(np.nanpercentile(per_series, 10)),
            "share_series_below_80": float(np.nanmean(per_series < 0.8))}, obs, per_series, by_h, w_h


def run(name):
    ds = data.load(name)
    Y = truth(ds, ds.origins("test"))
    Yc = truth(ds, ds.origins("calib"))
    rows, curves = [], {}
    pools = {p: forecasts(name, p) for p in MODELS}
    for key, (label, members) in ENSEMBLES.items():
        if all(pools.get(p) for p in members):
            # average seeds within a model first, then average the models (equal weights)
            per_model = [np.mean(pools[p], 0) for p in members]
            pools[key] = [np.sort(np.mean(per_model, 0), -1)]
    labels = {**MODELS, **{k: v[0] for k, v in ENSEMBLES.items()}}
    for key, Fs in pools.items():
        if not Fs:
            continue
        recs = []
        for F in Fs:
            d, obs, per_series, by_h, w_h = diagnostics(Y, F)
            recs.append({**evaluate(F, Y), **d})
        r = pd.DataFrame(recs)
        rows.append({"key": key, "model": labels[key], "seeds": len(Fs),
                     **{f"{c}_mean": r[c].mean() for c in r}, **{f"{c}_std": r[c].std() for c in r}})
        curves[key] = (obs, per_series, by_h, w_h)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / name / "extra_models.csv", index=False)

    # conformal (CQR and split) for the new base models, same protocol as run_conformal.py
    crow = []
    for key in ["ets", "patchtst", "chronos2", "deepar_student_t_desk", "lightgbm_qr", "deepar_main_desk"]:
        for Fc, Ft in zip(forecasts(name, key, "calib"), forecasts(name, key, "test")):
            for method in ("none", "split", "cqr"):
                if method == "none":
                    lo, hi = cp.base_interval(Ft, 0.1)
                else:
                    q = cp.calibrate(Fc, Yc, ds.scale, 0.1, method)
                    lo, hi = cp.apply(Ft, ds.scale, q, 0.1, method)
                crow.append({"base": key, "method": method, **interval_metrics(Y, lo, hi)})
    dc = pd.DataFrame(crow).groupby(["base", "method"])[["picp", "width"]].mean().unstack("method")
    dc.to_csv(METRICS / name / "extra_conformal.csv")
    return df, dc, curves


def pm(r, c, nd=3):
    s = r[f"{c}_std"]
    return f"{r[f'{c}_mean']:.{nd}f}" + (f" ± {s:.{nd}f}" if r["seeds"] > 1 and not np.isnan(s) else "")


def figures(all_curves):
    # 1) reliability (quantile calibration) for the main models
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, name in zip(axes, DATASETS):
        for c, key in enumerate(SHOW):
            if key in all_curves[name]:
                ax.plot(LV, all_curves[name][key][0] - LV, marker="o", ms=3, color=PAL[c], label=MODELS[key])
        ax.axhline(0, color=MUTED, lw=1, ls="--")
        ax.set_title(f"{name.capitalize()}: quantile calibration", loc="left")
        ax.set_xlabel("nominal level τ")
        ax.set_ylabel("observed P(y ≤ q_τ) − τ")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "extra_calibration.png", dpi=160)
    plt.close(fig)
    # 2) coverage and width of the 90% interval by horizon
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for j, name in enumerate(DATASETS):
        for c, key in enumerate(SHOW):
            if key in all_curves[name]:
                _, _, by_h, w_h = all_curves[name][key]
                axes[0, j].plot(range(1, 25), by_h, color=PAL[c], marker="o", ms=2.5, label=MODELS[key])
                axes[1, j].plot(range(1, 25), w_h, color=PAL[c], marker="o", ms=2.5)
        axes[0, j].axhline(0.9, color=MUTED, lw=1, ls="--")
        axes[0, j].set_title(f"{name.capitalize()}: 90% coverage by horizon", loc="left")
        axes[1, j].set_title("normalised width by horizon", loc="left")
        axes[1, j].set_xlabel("hours ahead (= hour of day, origin at 01:00 / 17:00)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "extra_horizon_coverage.png", dpi=160)
    plt.close(fig)
    # 3) per-series coverage distribution (conditional coverage)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, name in zip(axes, DATASETS):
        keys = [k for k in SHOW if k in all_curves[name]]
        ax.boxplot([all_curves[name][k][1][~np.isnan(all_curves[name][k][1])] for k in keys],
                   showfliers=False, widths=0.6)
        ax.set_xticks(range(1, len(keys) + 1), [MODELS[k].split(" (")[0] for k in keys], rotation=35, fontsize=7.5, ha="right")
        ax.axhline(0.9, color=MUTED, lw=1, ls="--")
        ax.set_title(f"{name.capitalize()}: per-series 90% coverage", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "extra_series_coverage.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    out = ["# Extra experiments (desktop run)\n",
           "Test split, mean ± std over seeds. IS = interval (Winkler) score / sum|y| (lower is better); "
           "QCE = mean |observed − nominal| over the 19 quantile levels; p10 series cov. = 10th percentile of "
           "per-series 90% coverage; <80% = share of series whose 90% interval covers less than 80%.\n"]
    curves = {}
    for name in DATASETS:
        df, dc, curves[name] = run(name)
        out.append(f"\n### {name.capitalize()}\n")
        out.append("| Model | seeds | ρ0.5 | ρ0.9 | CRPS | PICP90 | width90 | IS90 | QCE | p10 series cov. | <80% |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in df.iterrows():
            out.append(f"| {r['model']} | {r['seeds']} | {pm(r, 'rho50')} | {pm(r, 'rho90')} | {pm(r, 'crps')} | "
                       f"{pm(r, 'picp90')} | {pm(r, 'width90')} | {pm(r, 'is90')} | {pm(r, 'qce')} | "
                       f"{pm(r, 'series_cov_p10')} | {pm(r, 'share_series_below_80')} |")
        out.append(f"| *DeepAR, paper Table 2* | – | {PAPER[name]['rho50']} | {PAPER[name]['rho90']} | – | – | – | – | – | – | – |")
        out.append(f"\n**Conformal (nominal 90%, calib 14 d), coverage / width**\n")
        out.append("| Base | raw | split | CQR |\n|---|---|---|---|")
        for base, r in dc.iterrows():
            out.append(f"| {MODELS.get(base, base)} | " + " | ".join(
                f"{r[('picp', m)]:.3f} / {r[('width', m)]:.3f}" for m in ("none", "split", "cqr")) + " |")
    figures(curves)
    (TABLES / "extra.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written", TABLES / "extra.md")
