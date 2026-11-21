"""Extra baselines added on the desktop run: PatchTST (quantile head), AutoETS and Chronos-2.

Usage: python scripts/run_extra_models.py --models patchtst ets chronos2 [--datasets electricity]
Forecasts / metrics use the same layout as the other models, so run_conformal.py and
run_extra_analysis.py pick them up.

* PatchTST: Nie et al. (2023), https://arxiv.org/abs/2211.14730 (see src/t6/patchtst.py). 3 seeds.
* AutoETS: Hyndman, Koehler, Snyder & Grose (2002), https://doi.org/10.1016/S0169-2070(01)00110-8 ,
  via StatsForecast (Garza et al., https://github.com/Nixtla/statsforecast). Local model refitted at
  every forecast origin on the last 28 days, daily season m = 24, quantiles from the analytic
  prediction intervals.
* Chronos-2: Ansari et al. (2025), "Chronos-2: From univariate to universal forecasting",
  https://arxiv.org/abs/2510.15821 , model https://huggingface.co/amazon/chronos-2 , code
  https://github.com/amazon-science/chronos-forecasting . Pretrained foundation model, no training
  on our data; 1024 h of context. Caveat: the Chronos training corpora include versions of
  Electricity and Traffic (Ansari et al. 2024, https://arxiv.org/abs/2403.07815 , Benchmark I), so
  this is "in-domain" rather than strictly zero-shot.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t6 import HORIZON, LEVELS, data  # noqa: E402
from t6.experiment import FORECASTS, SPLITS, hardware, save_forecasts, save_metrics, truth  # noqa: E402
from t6.metrics import evaluate  # noqa: E402

EVAL_SPLITS = ("calib", "test")  # what the training-free models forecast (calib is for conformal)


def record(ds, model, seed, F, secs, n_params, extra=None):
    Y = {sp: truth(ds, ds.origins(sp)) for sp in F}
    m = evaluate(F["test"], Y["test"])
    rec = {"dataset": ds.name, "model": model, "seed": seed, "test": m,
           **({"tune": evaluate(F["tune"], Y["tune"])} if "tune" in F else {}),
           "train_seconds": secs, "n_params": n_params, "hardware": hardware(), **(extra or {})}
    save_metrics(ds.name, f"{model}_s{seed}", rec)
    save_forecasts(ds.name, f"{model}_s{seed}", {f"F_{k}": v for k, v in F.items()})
    print(f"[{ds.name}] {model} s{seed} rho50={m['rho50']:.4f} rho90={m['rho90']:.4f} crps={m['crps']:.4f} "
          f"picp80={m['picp80']:.3f} picp90={m['picp90']:.3f} ({secs:.0f}s)", flush=True)


def run_patchtst(ds, seeds):
    from t6.patchtst import PatchTSTQ
    orig = {sp: ds.origins(sp) for sp in SPLITS}
    for seed in seeds:
        mdl = PatchTSTQ(seed=seed).fit(ds.values, ds.splits["train"][1], orig["tune"],
                                       log=lambda s: print(s, flush=True))
        F = {sp: mdl.predict_quantiles(ds.values, orig[sp]) for sp in SPLITS}
        record(ds, "patchtst", seed, F, mdl.train_seconds, mdl.n_params,
               {"epochs_run": len(mdl.history), "history": mdl.history})


def _ffill(x):
    """Forward-fill NaNs along time (axis 0), then zero-fill any leading NaNs."""
    idx = np.where(~np.isnan(x), np.arange(len(x))[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.nan_to_num(x[idx, np.arange(x.shape[1])])


def run_ets(ds, window=28 * 24):
    import pandas as pd
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    lv = np.round(LEVELS, 2)
    levels = sorted({int(round(100 * (1 - 2 * min(t, 1 - t)))) for t in lv if t != 0.5})
    F, t0 = {}, time.perf_counter()
    for sp in EVAL_SPLITS:
        out = []
        for o in ds.origins(sp):
            o = int(o)
            cache = FORECASTS / ds.name / "ets_cache" / f"{o}.npy"  # resume point (pool can hang on Windows)
            if cache.exists():
                out.append(np.load(cache))
                continue
            Z = _ffill(ds.values[o - window:o])                 # (window, N)
            df = pd.DataFrame({"unique_id": np.repeat(np.arange(ds.N), window),
                               "ds": np.tile(np.arange(window), ds.N), "y": Z.T.ravel()})
            sf = StatsForecast(models=[AutoETS(season_length=24)], freq=1, n_jobs=-1)
            fc = sf.forecast(df=df, h=HORIZON, level=levels).sort_values(["unique_id", "ds"])
            Q = np.empty((ds.N, HORIZON, len(lv)), np.float32)
            for k, t in enumerate(lv):
                if t == 0.5:
                    col = "AutoETS"
                else:
                    col = f"AutoETS-{'lo' if t < 0.5 else 'hi'}-{int(round(100 * (1 - 2 * min(t, 1 - t))))}"
                Q[:, :, k] = fc[col].to_numpy().reshape(ds.N, HORIZON)
            out.append(np.sort(Q, -1))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, out[-1])
            print(f"[{ds.name}] ets {sp} origin {o} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        F[sp] = np.stack(out)
    record(ds, "ets", 0, F, time.perf_counter() - t0, 0, {"window_hours": window, "season": 24})


def run_chronos2(ds, context=1024, model_id="amazon/chronos-2"):
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cuda" if torch.cuda.is_available() else "cpu")
    F, t0 = {}, time.perf_counter()
    for sp in EVAL_SPLITS:
        out = []
        for o in ds.origins(sp):
            o = int(o)
            ctx = ds.values[max(0, o - context):o].T                # (N, C), NaNs allowed
            series = [torch.tensor(c[np.argmax(~np.isnan(c)):], dtype=torch.float32) for c in ctx]
            q, _ = pipe.predict_quantiles(series, prediction_length=HORIZON, quantile_levels=list(LEVELS))
            q = torch.stack(list(q)) if isinstance(q, (list, tuple)) else q
            out.append(np.sort(q.reshape(ds.N, HORIZON, len(LEVELS)).float().cpu().numpy(), -1))
        F[sp] = np.stack(out)
        print(f"[{ds.name}] chronos2 {sp} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    n_params = sum(p.numel() for p in pipe.model.parameters())
    record(ds, "chronos2", 0, F, time.perf_counter() - t0, n_params,
           {"context_hours": context, "model_id": model_id, "note": "pretrained, no fitting; seconds = inference"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["patchtst", "ets", "chronos2"])
    ap.add_argument("--datasets", nargs="*", default=["electricity", "traffic"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    for nm in a.datasets:
        ds = data.load(nm)
        for m in a.models:
            {"patchtst": lambda: run_patchtst(ds, a.seeds), "ets": lambda: run_ets(ds),
             "chronos2": lambda: run_chronos2(ds)}[m]()
