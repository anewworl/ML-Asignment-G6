"""Exploratory data analysis of the two benchmarks: figures for the data section of the report/video.

Usage:  python scripts/explore_data.py [--datasets electricity traffic]

Writes to figures/:
  eda_splits.png        chronological split timeline (train | tune | calib | test) of both datasets
  eda_series_<ds>.png   two weeks of three series (small / median / large scale): daily + weekly cycle
  eda_scales.png        distribution of the series scales s_i (mean |z| on train), log axis
  eda_acf.png           mean autocorrelation over series, lags up to 2 weeks (why lags 24 and 168)
  eda_observed.png      share of series observed over time (late starts in Electricity)
and the summary table results/tables/eda.md.
"""
import argparse

import numpy as np

from summarize import FIG, MUTED, PAL, TABLES, plt  # same style as the other report figures
from t6 import data

SPLIT_COLOR = {"train": PAL[0], "tune": PAL[3], "calib": PAL[2], "test": PAL[1]}
MAX_LAG = 336
NEAR_ZERO = 1e-6   # series whose training mean |z| is below this are (almost) all zero


def train_block(ds):
    """Training values divided by the series scale, (T_train, N)."""
    s, e = ds.splits["train"]
    return ds.values[s:e] / ds.scale[None, :]


def mean_acf(ds, max_lag=MAX_LAG):
    """Autocorrelation at lags 0..max_lag, averaged over series (observed part of the training split)."""
    z = train_block(ds)
    acfs = []
    for i in range(ds.N):
        x = z[:, i]
        x = x[np.argmax(~np.isnan(x)):]          # drop the NaN before a late start
        x = np.nan_to_num(x - np.nanmean(x))
        if len(x) <= 2 * max_lag or not x.any():
            continue
        n = 1 << int(np.ceil(np.log2(2 * len(x))))
        f = np.fft.rfft(x, n)
        r = np.fft.irfft(f * np.conj(f), n)[:max_lag + 1]
        acfs.append(r / r[0])
    return np.mean(acfs, axis=0)


def stats(ds):
    s = ds.scale
    ok = s > NEAR_ZERO
    acf = mean_acf(ds)
    tr = ds.values[slice(*ds.splits["train"])]
    return {"series": ds.N, "hours": ds.T, "start": ds.index[0].date(), "end": ds.index[-1].date(),
            "missing": float(np.isnan(ds.values).mean()), "zeros": float(np.nanmean(tr == 0)),
            "near_zero_scale": int((~ok).sum()),
            "scale_q10": np.quantile(s[ok], 0.1), "scale_med": np.median(s[ok]),
            "scale_q90": np.quantile(s[ok], 0.9), "scale_ratio_q90_q10":
                np.quantile(s[ok], 0.9) / np.quantile(s[ok], 0.1),
            "acf24": acf[24], "acf168": acf[168]}


# --------------------------------------------------------------------------- figures
def fig_splits(dss):
    """One timeline per dataset (the two datasets are six years apart, so no shared time axis)."""
    fig, axes = plt.subplots(len(dss), 1, figsize=(8, 1.0 + 1.1 * len(dss)), squeeze=False)
    for ax, ds in zip(axes[:, 0], dss):
        test_start = ds.splits["test"][0]
        days = lambda i: (i - test_start) / 24                # days relative to the test start
        for k, (s, e) in ds.splits.items():
            ax.barh(0, days(e) - days(s), left=days(s), color=SPLIT_COLOR[k], height=0.6,
                    label=f"{k} ({(e - s) // 24} d)" if ax is axes[0, 0] else None)
        ax.text(days(0), 0.4, f"{ds.index[0].date()}", fontsize=8, color=MUTED, ha="left")
        ax.text(0, 0.4, f"test from {ds.index[test_start].date()}", fontsize=8, color=MUTED,
                ha="right")
        ax.set_yticks([0], [ds.name])
        ax.set_ylim(-0.45, 0.65)
        ax.grid(axis="y", visible=False)
    axes[-1, 0].set_xlabel("days relative to the start of the test week")
    fig.suptitle("Chronological splits, no shuffling", x=0.02, ha="left", fontsize=10)
    fig.legend(ncol=4, loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "eda_splits.png", dpi=160)
    plt.close(fig)


def fig_series(ds, days=14):
    s_tr, e_tr = ds.splits["train"]
    ok = np.flatnonzero((ds.scale > NEAR_ZERO) & ~np.isnan(ds.values[e_tr - days * 24:e_tr]).any(0))
    order = ok[np.argsort(ds.scale[ok])]
    picks = [order[int(q * (len(order) - 1))] for q in (0.1, 0.5, 0.9)]
    t = slice(e_tr - days * 24, e_tr)
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 5.4), sharex=True)
    for ax, i, c in zip(axes, picks, PAL):
        ax.plot(ds.index[t], ds.values[t, i], color=c, lw=1.2)
        ax.set_ylabel(f"series {i}", fontsize=9)
        ax.set_title(f"scale $s_i$ = {ds.scale[i]:.3g}", fontsize=9, loc="right", color=MUTED)
        for d in range(0, days * 24, 168):
            ax.axvline(ds.index[t][d], color=MUTED, lw=0.6, ls=":")
    axes[0].set_title(f"{ds.name}: last {days} days of the training split "
                      "(dotted lines one week apart)", loc="left", fontsize=10)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / f"eda_series_{ds.name}.png", dpi=160)
    plt.close(fig)


def fig_scales(dss):
    fig, axes = plt.subplots(1, len(dss), figsize=(4 * len(dss), 3.2))
    for ax, ds, c in zip(np.atleast_1d(axes), dss, PAL):
        s = ds.scale[ds.scale > NEAR_ZERO]
        ax.hist(np.log10(s), bins=40, color=c)
        ax.set_xlabel(r"$\log_{10}$ series scale $s_i$")
        ratio = np.quantile(s, 0.9) / np.quantile(s, 0.1)
        ax.set_title(f"{ds.name}: q90/q10 = {ratio:.0f}x", fontsize=10)
        n0 = int((ds.scale <= NEAR_ZERO).sum())
        if n0:
            ax.text(0.98, 0.95, f"{n0} all-zero series not shown", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color=MUTED)
    np.atleast_1d(axes)[0].set_ylabel("number of series")
    fig.tight_layout()
    fig.savefig(FIG / "eda_scales.png", dpi=160)
    plt.close(fig)


def fig_acf(dss, acfs):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for ds, acf, c in zip(dss, acfs, PAL):
        ax.plot(np.arange(len(acf)), acf, color=c, label=ds.name, lw=1.4)
    for lag in (24, 168, 336):
        ax.axvline(lag, color=MUTED, lw=0.8, ls="--")
        ax.text(lag, 1.02, f"{lag} h", ha="center", fontsize=8, color=MUTED)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("mean autocorrelation")
    ax.set_ylim(-0.6, 1.08)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "eda_acf.png", dpi=160)
    plt.close(fig)


def fig_observed(dss):
    fig, axes = plt.subplots(1, len(dss), figsize=(4 * len(dss), 2.8), squeeze=False)
    for ax, ds, c in zip(axes[0], dss, PAL):
        obs = (~np.isnan(ds.values)).mean(1)
        ax.plot(ds.index, obs, color=c, lw=1.4)
        ax.axvline(ds.index[ds.splits["train"][1]], color=MUTED, lw=0.8, ls="--")
        ax.set_title(f"{ds.name}: {obs.min():.0%} observed at the start", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    axes[0, 0].set_ylabel("share of series observed")
    fig.tight_layout()
    fig.savefig(FIG / "eda_observed.png", dpi=160)
    plt.close(fig)


def write_table(rows):
    lines = ["# Data exploration (training split unless noted)", "",
             "| Dataset | series | hours | period | missing | zeros (train) | all-zero series | "
             "scale q10 / median / q90 | q90/q10 | ACF lag 24 | ACF lag 168 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['series']} | {r['hours']} | {r['start']} – {r['end']} | {r['missing']:.2%} "
            f"| {r['zeros']:.2%} | {r['near_zero_scale']} | {r['scale_q10']:.3g} / {r['scale_med']:.3g} / "
            f"{r['scale_q90']:.3g} | {r['scale_ratio_q90_q10']:.0f}x | {r['acf24']:.2f} | {r['acf168']:.2f} |")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(names):
    FIG.mkdir(parents=True, exist_ok=True)
    dss = [data.load(n) for n in names]
    rows = {ds.name: stats(ds) for ds in dss}
    fig_splits(dss)
    for ds in dss:
        fig_series(ds)
    fig_scales(dss)
    fig_acf(dss, [mean_acf(ds) for ds in dss])
    fig_observed(dss)
    write_table(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(data.NAMES))
    main(ap.parse_args().datasets)
