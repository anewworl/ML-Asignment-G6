"""Evaluation metrics.

Forecast tensors have shape (n_origins, N, H, K): K quantiles at the levels in ``t6.LEVELS``.
Truth tensors have shape (n_origins, N, H). NaN truth entries are ignored.

* Pinball / quantile loss: Koenker & Bassett (1978), https://doi.org/10.2307/1913643
* rho-risk (normalised quantile loss) as in DeepAR, Salinas et al. (2020),
  https://doi.org/10.1016/j.ijforecast.2019.07.001 :  R_rho = 2 * sum P_rho(z, zhat) / sum |z|
* CRPS: Gneiting & Raftery (2007), https://doi.org/10.1198/016214506000001437 . We use the standard
  quantile approximation CRPS ~= 2 * mean_tau P_tau over the 19-level grid, normalised by sum|z|
  (the "mean weighted quantile loss" reported by GluonTS, https://github.com/awslabs/gluonts).
* PICP (empirical coverage) and normalised interval width (sum of widths / sum |z|).
* ND = sum |z - median| / sum |z| and NRMSE = RMSE / mean |z| (point accuracy, as in DeepAR).
"""
from __future__ import annotations

import numpy as np

from . import LEVELS


def _lvl(levels, tau):
    levels = list(np.round(levels, 4))
    return levels.index(round(tau, 4))


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def evaluate(F: np.ndarray, Y: np.ndarray, levels=LEVELS) -> dict:
    """All metrics for a quantile forecast F (..., K) against truth Y (...)."""
    levels = np.asarray(levels)
    m = ~np.isnan(Y)
    y = Y[m]
    q = F[m]  # (M, K)
    denom = np.abs(y).sum()
    pl = np.stack([pinball(y, q[:, k], t).sum() for k, t in enumerate(levels)])
    med = q[:, _lvl(levels, 0.5)]
    out = {
        "rho50": 2 * pl[_lvl(levels, 0.5)] / denom,
        "rho90": 2 * pl[_lvl(levels, 0.9)] / denom,
        "crps": 2 * pl.mean() / denom,
        "nd": np.abs(y - med).sum() / denom,
        "nrmse": np.sqrt(np.mean((y - med) ** 2)) / np.mean(np.abs(y)),
        "mae": np.mean(np.abs(y - med)),
    }
    for cov, lo, hi in [(80, 0.1, 0.9), (90, 0.05, 0.95)]:
        a, b = q[:, _lvl(levels, lo)], q[:, _lvl(levels, hi)]
        out.update(interval_metrics(y, a, b, prefix=f"{cov}"))
    return {k: float(v) for k, v in out.items()}


def interval_metrics(y, lo, hi, prefix=""):
    m = ~np.isnan(y)
    y, lo, hi = y[m], lo[m], hi[m]
    return {f"picp{prefix}": float(np.mean((y >= lo) & (y <= hi))),
            f"width{prefix}": float(np.sum(hi - lo) / np.abs(y).sum())}


def sample_crps(samples: np.ndarray, y: np.ndarray) -> float:
    """Exact sample CRPS E|X-y| - 0.5 E|X-X'| (normalised), for sample-based models such as DeepAR.

    samples: (S, ...), y: (...). Uses the sorted-sample identity to stay O(S log S).
    """
    m = ~np.isnan(y)
    x = np.sort(samples[:, m], axis=0)  # (S, M)
    yy = y[m]
    S = x.shape[0]
    t1 = np.abs(x - yy).mean(0)
    w = (2 * np.arange(1, S + 1) - S - 1)[:, None]
    t2 = (w * x).sum(0) / (S * S)  # = 0.5 E|X - X'|
    return float((t1 - t2).sum() / np.abs(yy).sum())


def sort_quantiles(F: np.ndarray) -> np.ndarray:
    """Monotone rearrangement to remove quantile crossing (Chernozhukov et al., 2010,
    https://doi.org/10.3982/ECTA7880)."""
    return np.sort(F, axis=-1)
