"""Step 5: DeepAR reproduction and ablations.

Usage:
  python scripts/run_deepar.py --config configs/deepar_main.yaml
  python scripts/run_deepar.py --config configs/deepar_ablation.yaml
Each config lists one or more experiments (name + overrides of the defaults), datasets and seeds.
Forecasts: results/forecasts/<dataset>/deepar_<exp>_s<seed>.npz
Metrics:   results/metrics/<dataset>/deepar_<exp>_s<seed>.json
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t6 import data  # noqa: E402
from t6.deepar import DeepAR  # noqa: E402
from t6.experiment import (METRICS, SPLITS, hardware, load_config, save_forecasts,  # noqa: E402
                           save_metrics, truth)
from t6.metrics import evaluate, sample_crps  # noqa: E402


def run_one(ds, exp, params, seed, skip_existing=True):
    tag = f"deepar_{exp}_s{seed}"
    if skip_existing and (METRICS / ds.name / f"{tag}.json").exists():
        print(f"[{ds.name}] {tag} exists, skipping")
        return
    if params.get("likelihood") == "negbin" and ds.name == "traffic":
        print(f"[{ds.name}] {tag}: negative binomial is for counts, not occupancy rates in [0,1]; skipped")
        return
    tf = ds.time_features()
    orig = {sp: ds.origins(sp) for sp in SPLITS}
    Y = {sp: truth(ds, orig[sp]) for sp in SPLITS}
    print(f"[{ds.name}] {tag} params={params}", flush=True)
    kw = dict(params)
    # full_data: train on train+tune+calib (all pre-test data, as in the paper) for a fixed number
    # of epochs; no early stopping, so calib/tune forecasts are in-sample and not used for conformal.
    full = kw.pop("full_data", False)
    model = DeepAR(ds.N, seed=seed, **kw)
    model.fit(ds.values, tf, train_end=ds.splits["test"][0] if full else ds.splits["train"][1],
              val_origins=None if full else orig["tune"], log=lambda s: print(s, flush=True))
    F = {}
    for sp in SPLITS:
        if sp == "test":
            F[sp], samples = model.predict_quantiles(ds.values, tf, orig[sp], keep_samples=True)
        else:
            F[sp] = model.predict_quantiles(ds.values, tf, orig[sp])
    m = evaluate(F["test"], Y["test"])
    m["crps_sample"] = sample_crps(samples.transpose(1, 0, 2, 3), Y["test"])
    rec = {"dataset": ds.name, "model": f"deepar_{exp}", "seed": seed, "params": params,
           "test": m, "tune": evaluate(F["tune"], Y["tune"]), "train_seconds": model.train_seconds,
           "epochs_run": len(model.history), "history": model.history,
           "n_params": model.n_params, "hardware": hardware()}
    save_metrics(ds.name, tag, rec)
    ckpt = METRICS.parent / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(model.net.state_dict(), ckpt / f"{ds.name}_{tag}.pt")
    save_forecasts(ds.name, tag, {f"F_{k}": v for k, v in F.items()})
    print(f"[{ds.name}] {tag} rho50={m['rho50']:.4f} rho90={m['rho90']:.4f} crps={m['crps']:.4f} "
          f"picp80={m['picp80']:.3f} picp90={m['picp90']:.3f} train={model.train_seconds:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in a.datasets or cfg["datasets"]:
        ds = data.load(name)
        for exp in cfg["experiments"]:
            if name not in exp.get("datasets", [name]):
                continue
            params = {**cfg["defaults"], **(exp.get("params") or {})}
            for seed in exp.get("seeds", cfg["seeds"]):
                run_one(ds, exp["name"], params, seed, skip_existing=not a.force)
