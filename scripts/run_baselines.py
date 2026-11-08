"""Step 4: baselines (seasonal naive, linear QR, LightGBM QR) on Electricity and Traffic.

Usage:  python scripts/run_baselines.py --config configs/baselines.yaml [--datasets electricity]
Writes forecasts for the tune / calib / test splits to results/forecasts/<dataset>/<model>_s<seed>.npz
and test metrics to results/metrics/<dataset>/<model>_s<seed>.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t6 import data  # noqa: E402
from t6.baselines import (LightGBMQR, LinearQR, SeasonalNaive, Timer, flatten,  # noqa: E402
                          make_features, predict_grid, train_origins)
from t6.experiment import (SPLITS, hardware, load_config, save_forecasts, save_metrics,  # noqa: E402
                           truth)
from t6.metrics import evaluate  # noqa: E402


def run(cfg, name):
    ds = data.load(name)
    hw = hardware()
    orig = {sp: ds.origins(sp) for sp in SPLITS}
    Y = {sp: truth(ds, orig[sp]) for sp in SPLITS}

    def record(model, seed, F, secs, n_params, extra=None):
        m = evaluate(F["test"], Y["test"])
        m_tune = evaluate(F["tune"], Y["tune"])
        rec = {"dataset": name, "model": model, "seed": seed, "test": m, "tune": m_tune,
               "train_seconds": secs, "n_params": n_params, "hardware": hw, **(extra or {})}
        save_metrics(name, f"{model}_s{seed}", rec)
        save_forecasts(name, f"{model}_s{seed}", {f"F_{k}": v for k, v in F.items()})
        print(f"[{name}] {model:>14s} seed={seed}  rho50={m['rho50']:.4f} rho90={m['rho90']:.4f} "
              f"crps={m['crps']:.4f} picp90={m['picp90']:.3f} ({secs:.1f}s)", flush=True)

    # ---- seasonal naive: choose the season (24 or 168) on the tune split
    if "seasonal_naive" in cfg["models"]:
        best = None
        for season in cfg["seasonal_naive"]["seasons"]:
            with Timer() as tm:
                sn = SeasonalNaive(season).fit(ds)
                F = {sp: sn.predict(ds, orig[sp]) for sp in SPLITS}
            score = evaluate(F["tune"], Y["tune"])["crps"]
            print(f"[{name}] seasonal naive m={season}: tune CRPS={score:.4f}")
            if best is None or score < best[0]:
                best = (score, season, F, tm.seconds, sn.n_params)
        record("seasonal_naive", 0, best[2], best[3], best[4], {"season": best[1]})

    # ---- tabular features shared by the two QR baselines
    test_hour = int(orig["test"][0])
    tr_orig = train_origins(ds, test_hour)
    Xtr, Ytr, names = make_features(ds, tr_orig)
    Xs = {sp: make_features(ds, orig[sp])[0] for sp in SPLITS}
    Ys = {sp: make_features(ds, orig[sp])[1] for sp in SPLITS}
    print(f"[{name}] training rows (before subsampling): {np.prod(Xtr.shape[:-1]):,}, features {len(names)}")

    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        if "linear_qr" in cfg["models"]:
            c = cfg["linear_qr"]
            X, y = flatten(Xtr, Ytr, rng, c["max_rows"])
            with Timer() as tm:
                lq = LinearQR(epochs=c["epochs"], lr=c["lr"], batch=c["batch"], l2=c["l2"], seed=seed).fit(X, y)
            F = {sp: predict_grid(lq, np.nan_to_num(Xs[sp]), ds.scale) for sp in SPLITS}
            record("linear_qr", seed, F, tm.seconds, lq.n_params)
        if "lightgbm_qr" in cfg["models"]:
            c = cfg["lightgbm_qr"]
            X, y = flatten(Xtr, Ytr, rng, c["max_rows"], drop_nan=False)
            Xv, yv = flatten(Xs["tune"], Ys["tune"], drop_nan=False)
            with Timer() as tm:
                gb = LightGBMQR(seed=seed, n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
                                num_leaves=c["num_leaves"], min_child_samples=c["min_child_samples"],
                                early_stopping=c["early_stopping"]).fit(X, y, Xv, yv, names)
            F = {sp: predict_grid(gb, Xs[sp], ds.scale) for sp in SPLITS}
            record("lightgbm_qr", seed, F, tm.seconds, gb.n_params,
                   {"best_iterations": [int(m.best_iteration_ or 0) for m in gb.models]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baselines.yaml")
    ap.add_argument("--datasets", nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    for nm in a.datasets or cfg["datasets"]:
        run(cfg, nm)
