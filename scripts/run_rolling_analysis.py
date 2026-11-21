"""Rolling-origin summary: every main model on 4 test weeks per dataset (the paper's week + the
3 weeks before it, folds "<ds>_w1".."<ds>_w3" of t6.data.load), seed 0, plus CQR on each week.
Rolling-origin evaluation: Tashman (2000), https://doi.org/10.1016/S0169-2070(00)00065-0 .

Usage: python scripts/run_rolling_analysis.py   (after scripts/run_rolling.sh)
Writes results/tables/rolling.md, results/metrics/<ds>/rolling.csv, figures/rolling.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from summarize import FIG, PAL, TABLES, plt  # noqa: E402
from t6 import conformal as cp, data  # noqa: E402
from t6.experiment import FORECASTS, METRICS, load_forecasts, truth  # noqa: E402
from t6.metrics import interval_metrics  # noqa: E402

# label -> (tag on the paper's week, tag on the extra folds)
MODELS = {"Seasonal naive": ("seasonal_naive_s0", "seasonal_naive_s0"),
          "Linear QR": ("linear_qr_s0", "linear_qr_s0"),
          "LightGBM QR": ("lightgbm_qr_s0", "lightgbm_qr_s0"),
          "DeepAR Gaussian": ("deepar_main_desk_s0", "deepar_main_s0"),
          "DeepAR Student-t": ("deepar_student_t_desk_s0", "deepar_student_t_s0"),
          "PatchTST": ("patchtst_s0", "patchtst_s0"),
          "Chronos-2 †": ("chronos2_s0", "chronos2_s0")}
FOLDS = [0, 1, 2, 3]


def fold_name(name, k):
    return name if k == 0 else f"{name}_w{k}"


def run(name):
    rows = []
    for k in FOLDS:
        fn = fold_name(name, k)
        ds = data.load(fn)
        Yc, Yt = truth(ds, ds.origins("calib")), truth(ds, ds.origins("test"))
        week = f"{ds.index[ds.splits['test'][0]]:%Y-%m-%d}"
        for label, tags in MODELS.items():
            tag = tags[0 if k == 0 else 1]
            f = METRICS / fn / f"{tag}.json"
            if not f.exists() or not (FORECASTS / fn / f"{tag}.npz").exists():
                continue
            m = json.loads(f.read_text())["test"]
            F = load_forecasts(fn, tag)
            q = cp.calibrate(F["F_calib"], Yc, ds.scale, 0.1, "cqr")
            cq = interval_metrics(Yt, *cp.apply(F["F_test"], ds.scale, q, 0.1, "cqr"))
            rows.append({"week": week, "fold": k, "model": label, "rho50": m["rho50"], "rho90": m["rho90"],
                         "crps": m["crps"], "picp90": m["picp90"], "cqr_picp90": cq["picp"]})
    df = pd.DataFrame(rows)
    df["rank"] = df.groupby("week")["crps"].rank()
    df.to_csv(METRICS / name / "rolling.csv", index=False)
    return df


if __name__ == "__main__":
    out = ["# Rolling-origin evaluation (4 test weeks, seed 0)\n",
           "Mean ± std over the weeks. rank = mean CRPS rank among the models within a week (1 = best). "
           "† Chronos-2 was pretrained on versions of both datasets.\n"]
    res = {}
    for nm in ("electricity", "traffic"):
        df = res[nm] = run(nm)
        g = df.groupby("model", sort=False)
        n = g.size()
        out += [f"\n### {nm.capitalize()} (weeks starting {', '.join(sorted(df.week.unique()))})\n",
                "| Model | weeks | ρ0.5 | ρ0.9 | CRPS | PICP90 | CQR PICP90 | rank |", "|---|---|---|---|---|---|---|---|"]
        for model, d in g:
            pm = lambda c: f"{d[c].mean():.3f} ± {d[c].std():.3f}"  # noqa: E731
            out.append(f"| {model} | {n[model]} | {pm('rho50')} | {pm('rho90')} | {pm('crps')} | {pm('picp90')} | "
                       f"{pm('cqr_picp90')} | {d['rank'].mean():.1f} |")
        out.append("\nCRPS per week:\n")
        piv = df.pivot_table(index="model", columns="week", values="crps", sort=False)
        out.append("| Model | " + " | ".join(piv.columns) + " |\n|---|" + "---|" * len(piv.columns))
        out += [f"| {i} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for i, r in piv.iterrows()]
        print(df.round(3).to_string())
    (TABLES / "rolling.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (nm, df) in zip(axes, res.items()):
        for c, model in enumerate(MODELS):
            s = df[df.model == model].sort_values("week")
            ax.plot(s.week, s.crps, marker="o", ms=3, color=PAL[c], label=model)
        ax.set_title(f"{nm.capitalize()}: test CRPS per week", loc="left")
        ax.set_xlabel("first day of the test week")
        ax.tick_params(axis="x", labelsize=8)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="lower center", ncol=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "rolling.png", dpi=160)
    print("written", TABLES / "rolling.md")
