"""Aggregate metrics into Markdown tables (results/tables/) and draw the report figures (figures/).

Usage: python scripts/summarize.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t6 import LEVELS, data  # noqa: E402
from t6.experiment import FORECASTS, METRICS, load_forecasts, truth  # noqa: E402

TABLES = ROOT / "results" / "tables"
FIG = ROOT / "figures"
DATASETS = ["electricity", "traffic"]
# Validated categorical palette (fixed order), light surface
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
plt.rcParams.update({"axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "figure.facecolor": "white", "axes.facecolor": "#fcfcfb", "lines.linewidth": 2})

# rho-risk reported in Table 2 of Salinas et al. (2020), https://doi.org/10.1016/j.ijforecast.2019.07.001
PAPER = {"electricity": {"rho50": 0.07, "rho90": 0.03}, "traffic": {"rho50": 0.17, "rho90": 0.07}}
MODEL_ORDER = ["seasonal_naive", "linear_qr", "lightgbm_qr", "deepar_main", "deepar_student_t",
               "deepar_negbin", "deepar_ctx24", "deepar_uniform_sampling"]
LABEL = {"seasonal_naive": "Seasonal naive", "linear_qr": "Linear QR", "lightgbm_qr": "LightGBM QR",
         "deepar_main": "DeepAR (Gaussian, C=168)", "deepar_student_t": "DeepAR Student-t",
         "deepar_negbin": "DeepAR neg. binomial", "deepar_ctx24": "DeepAR context 24 h",
         "deepar_uniform_sampling": "DeepAR uniform sampling"}
COLS = ["rho50", "rho90", "crps", "nd", "nrmse", "picp80", "width80", "picp90", "width90"]


def load_records(name):
    recs = []
    for f in sorted((METRICS / name).glob("*_s*.json")):
        r = json.load(open(f))
        row = {"model": r["model"], "seed": r["seed"], "n_params": r["n_params"],
               "train_seconds": r["train_seconds"], **r["test"]}
        recs.append(row)
    return pd.DataFrame(recs)


def pm(mean, std, nd=3):
    return f"{mean:.{nd}f} ± {std:.{nd}f}" if not np.isnan(std) else f"{mean:.{nd}f}"


def main_tables():
    lines = []
    for name in DATASETS:
        df = load_records(name)
        if df.empty:
            continue
        g = df.groupby("model")
        lines.append(f"\n### {name.capitalize()} (test split, mean ± std over seeds)\n")
        lines.append("| Model | seeds | ρ0.5 | ρ0.9 | CRPS | ND | NRMSE | PICP80 | width80 | PICP90 | width90 | #params | train s |")
        lines.append("|---" * 13 + "|")
        for m in [x for x in MODEL_ORDER if x in g.groups]:
            d = g.get_group(m)
            cells = [pm(d[c].mean(), d[c].std()) for c in COLS]
            lines.append(f"| {LABEL[m]} | {len(d)} | " + " | ".join(cells) +
                         f" | {int(d.n_params.mean()):,} | {d.train_seconds.mean():.0f} |")
        p = PAPER[name]
        lines.append(f"| *DeepAR, paper Table 2* | – | {p['rho50']:.2f} | {p['rho90']:.2f} |" + " – |" * 9)
        if "crps_sample" in df:
            d = df[df.model == "deepar_main"]
            if len(d):
                lines.append(f"\nDeepAR main, exact sample CRPS (200 paths): {pm(d.crps_sample.mean(), d.crps_sample.std(), 4)}")
    return "\n".join(lines)


def conformal_tables():
    lines = []
    for name in DATASETS:
        f = METRICS / name / "conformal.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        lines.append(f"\n### {name.capitalize()}: conformal calibration (test split, calib = 14 days)\n")
        lines.append("| Base model | nominal | raw coverage | raw width | split coverage | split width | CQR coverage | CQR width |")
        lines.append("|---" * 8 + "|")
        for base in [b for b in MODEL_ORDER if b in df.base.unique()]:
            for alpha in (0.2, 0.1):
                cells = []
                for meth in ("none", "split", "cqr"):
                    d = df[(df.base == base) & (df.alpha == alpha) & (df.method == meth)]
                    cells += [pm(d.coverage.mean(), d.coverage.std()), pm(d.width.mean(), d.width.std())]
                lines.append(f"| {LABEL[base]} | {int(round((1 - alpha) * 100))}% | " + " | ".join(cells) + " |")
        fk = METRICS / name / "conformal_calib_size.csv"
        if fk.exists():
            dk = pd.read_csv(fk)
            lines.append(f"\n**Calibration-window ablation ({name}, CQR, nominal 90%)**: coverage / width\n")
            ks = sorted(dk.calib_days.unique())
            lines.append("| Base model | " + " | ".join(f"{k} d" for k in ks) + " |")
            lines.append("|---" * (len(ks) + 1) + "|")
            for base in [b for b in MODEL_ORDER if b in dk.base.unique()]:
                cells = []
                for k in ks:
                    d = dk[(dk.base == base) & (dk.method == "cqr") & (dk.calib_days == k)]
                    cells.append(f"{d.coverage.mean():.3f} / {d.width.mean():.3f}")
                lines.append(f"| {LABEL[base]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def shift_tables():
    lines = []
    for name in DATASETS:
        f = METRICS / name / "shift.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        cols = ["coverage", "coverage_post", "coverage_affected_post", "coverage_unaffected_post", "width",
                "degenerate_frac"]
        lines.append(f"\n### {name.capitalize()}: online stream of 21 days, nominal 90% (mean over seeds)\n")
        lines.append("| Scenario | Base | Method | coverage | cov. after day 7 | affected | unaffected | width (sum width / sum abs y) | share alpha_t <= 0 |")
        lines.append("|---" * 9 + "|")
        g = df.groupby(["scenario", "base", "method"], sort=False)[cols].mean()
        for (sc, b, m), r in g.iterrows():
            vals = " | ".join("–" if np.isnan(r[c]) else f"{r[c]:.3f}" for c in cols)
            lines.append(f"| {sc} | {b} | {m} | {vals} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- figures
def fig_fan(name, series_ids=None):
    ds = data.load(name)
    o = ds.origins("test")
    Y = truth(ds, o)
    models = [m for m in ("lightgbm_qr", "deepar_main") if (FORECASTS / name / f"{m}_s0.npz").exists()]
    if not models:
        return
    if series_ids is None:
        series_ids = [int(np.argsort(ds.scale)[len(ds.scale) // 2]), int(np.argmax(ds.scale))]
    fig, axes = plt.subplots(len(series_ids), len(models), figsize=(5.2 * len(models), 2.6 * len(series_ids)),
                             squeeze=False, sharex=True)
    lv = [round(x, 2) for x in LEVELS]
    hist = 72
    t_hist = np.arange(-hist, 0)
    t_fut = np.arange(len(o) * 24)
    for j, m in enumerate(models):
        F = load_forecasts(name, f"{m}_s0")["F_test"]
        for i, sid in enumerate(series_ids):
            ax = axes[i, j]
            past = ds.values[o[0] - hist:o[0], sid]
            q = lambda tau: F[:, sid, :, lv.index(tau)].ravel()  # noqa: E731
            ax.fill_between(t_fut, q(0.05), q(0.95), color=PAL[0], alpha=0.18, lw=0, label="90% interval")
            ax.fill_between(t_fut, q(0.1), q(0.9), color=PAL[0], alpha=0.30, lw=0, label="80% interval")
            ax.plot(t_fut, q(0.5), color=PAL[0], lw=1.5, label="median")
            ax.plot(np.r_[t_hist, t_fut], np.r_[past, Y[:, sid].ravel()], color=INK, lw=1, label="observed")
            ax.axvline(0, color=MUTED, lw=0.8, ls="--")
            ax.set_title(f"{LABEL[m]} · series {sid}", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("hours from start of test period (7 rolling 24-h forecasts)")
    fig.tight_layout()
    fig.savefig(FIG / f"fan_{name}.png", dpi=160)
    plt.close(fig)


def fig_reliability():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, DATASETS):
        ds = data.load(name)
        Y = truth(ds, ds.origins("test"))
        m = ~np.isnan(Y)
        for c, base in enumerate(["seasonal_naive", "linear_qr", "lightgbm_qr", "deepar_main"]):
            f = FORECASTS / name / f"{base}_s0.npz"
            if not f.exists():
                continue
            F = load_forecasts(name, f"{base}_s0")["F_test"]
            obs = [(Y[m] <= F[..., k][m]).mean() for k in range(len(LEVELS))]
            ax.plot(LEVELS, obs, marker="o", ms=4, color=PAL[c], label=LABEL[base])
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        ax.set_title(name.capitalize(), loc="left")
        ax.set_xlabel("nominal quantile level τ")
        ax.set_ylabel("observed P(y ≤ q_τ)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "reliability.png", dpi=160)
    plt.close(fig)


def fig_conformal():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, DATASETS):
        f = METRICS / name / "conformal.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df = df[df.alpha == 0.1]
        bases = [b for b in MODEL_ORDER if b in df.base.unique()]
        for c, meth in enumerate(["none", "split", "cqr"]):
            for b in bases:
                d = df[(df.base == b) & (df.method == meth)]
                ax.scatter(d.width.mean(), d.coverage.mean(), s=60, color=PAL[c],
                           marker="osD^"[bases.index(b)], edgecolor="white", linewidth=1.5, zorder=3,
                           label=f"{meth}" if b == bases[0] else None)
                if meth == "none":
                    ax.annotate(LABEL[b], (d.width.mean(), d.coverage.mean()), fontsize=7, color=INK,
                                xytext=(4, -10), textcoords="offset points")
        ax.axhline(0.9, color=MUTED, ls="--", lw=1)
        ax.set_title(f"{name.capitalize()}: 90% intervals", loc="left")
        ax.set_xlabel("normalised width (Σ width / Σ|y|)")
        ax.set_ylabel("empirical coverage")
    axes[0].legend(title="calibration", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "conformal_coverage_width.png", dpi=160)
    plt.close(fig)


def fig_calib_size():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, name in zip(axes, DATASETS):
        f = METRICS / name / "conformal_calib_size.csv"
        if not f.exists():
            continue
        dk = pd.read_csv(f)
        dk = dk[dk.method == "cqr"]
        for c, b in enumerate([b for b in MODEL_ORDER if b in dk.base.unique()]):
            d = dk[dk.base == b].groupby("calib_days").coverage.agg(["mean", "std"])
            ax.errorbar(d.index, d["mean"], yerr=d["std"].fillna(0), marker="o", ms=5, capsize=3,
                        color=PAL[c], label=LABEL[b])
        ax.axhline(0.9, color=MUTED, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 7, 14], ["1", "3", "7", "14"])
        ax.set_title(f"{name.capitalize()}: CQR, nominal 90%", loc="left")
        ax.set_xlabel("calibration window (days)")
        ax.set_ylabel("test coverage")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "conformal_calib_size.png", dpi=160)
    plt.close(fig)


def fig_shift():
    for name in DATASETS:
        f = METRICS / name / "shift_daily.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df = df[(df.scenario == "shift") & (df.group == "affected")]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, base in zip(axes, ["deepar", "linear_qr"]):
            for c, meth in enumerate(["none", "cqr", "aci_g0.05", "enbpi_w7", "enbpi_w7+aci_g0.05"]):
                d = df[(df.base == base) & (df.method == meth)].groupby("day").coverage.mean()
                ax.plot(d.index + 1, d.values, marker="o", ms=3, color=PAL[c], label=meth)
            ax.axvline(7.5, color=MUTED, ls=":", lw=1)
            ax.axhline(0.9, color=MUTED, ls="--", lw=1)
            ax.set_title(f"{name.capitalize()} · {base}: series hit by the shift", loc="left", fontsize=9)
            ax.set_xlabel("day of the online stream (shift starts on day 8)")
        axes[0].set_ylabel("daily coverage, nominal 90%")
        axes[1].legend(fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG / f"shift_{name}.png", dpi=160)
        plt.close(fig)


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, name in zip(axes, DATASETS):
        for c, s in enumerate([0, 1, 2]):
            f = METRICS / name / f"deepar_main_s{s}.json"
            if not f.exists():
                continue
            h = pd.DataFrame(json.load(open(f))["history"])
            ax.plot(h.epoch, h.val_nll, color=PAL[c], label=f"seed {s}")
        ax.set_title(f"{name.capitalize()}: DeepAR tune-split NLL", loc="left")
        ax.set_xlabel("epoch (100 batches)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "deepar_training.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    (TABLES / "main_results.md").write_text("# Main results\n" + main_tables(), encoding="utf-8")
    (TABLES / "conformal.md").write_text("# Conformal prediction\n" + conformal_tables(), encoding="utf-8")
    (TABLES / "shift.md").write_text("# Distribution shift (extension)\n" + shift_tables(), encoding="utf-8")
    for nm in DATASETS:
        fig_fan(nm)
    fig_reliability()
    fig_conformal()
    fig_calib_size()
    fig_shift()
    fig_training()
    print("tables written to", TABLES, "and figures to", FIG)


def fig_horizon():
    """Normalised CRPS (quantile approximation) as a function of the forecast horizon h."""
    from t6.metrics import pinball
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, name in zip(axes, DATASETS):
        ds = data.load(name)
        Y = truth(ds, ds.origins("test"))
        for c, base in enumerate(["seasonal_naive", "linear_qr", "lightgbm_qr", "deepar_main", "deepar_student_t"]):
            tags = sorted((FORECASTS / name).glob(f"{base}_s*.npz"))
            if not tags:
                continue
            curves = []
            for t in tags:
                F = load_forecasts(name, t.stem)["F_test"]
                crps = []
                for h in range(Y.shape[-1]):
                    y, q = Y[..., h], F[..., h, :]
                    m = ~np.isnan(y)
                    pl = np.mean([pinball(y[m], q[m][:, k], tau).sum() for k, tau in enumerate(LEVELS)])
                    crps.append(2 * pl / np.abs(y[m]).sum())
                curves.append(crps)
            ax.plot(np.arange(1, 25), np.mean(curves, 0), marker="o", ms=3, color=PAL[c], label=LABEL[base])
        ax.set_title(f"{name.capitalize()}: CRPS by horizon", loc="left")
        ax.set_xlabel("forecast horizon h (hours ahead)")
        ax.set_ylabel("normalised CRPS")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "crps_by_horizon.png", dpi=160)
    plt.close(fig)


def dataset_stats():
    rows = []
    for name in DATASETS:
        ds = data.load(name)
        rows.append(f"{name}: N={ds.N}, T={ds.T}, scale min={ds.scale.min():.4g} median={np.median(ds.scale):.4g} "
                    f"max={ds.scale.max():.4g}, missing={np.isnan(ds.values).mean():.4f}, "
                    + ", ".join(f"{k}={e - s}h" for k, (s, e) in ds.splits.items()))
    (TABLES / "datasets.txt").write_text("\n".join(rows), encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    fig_horizon()
    dataset_stats()
