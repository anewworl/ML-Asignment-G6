"""Conformal prediction on top of any quantile forecaster.

Framework: Vovk, Gammerman & Shafer (2005), https://doi.org/10.1007/b106715 ;
Angelopoulos & Bates (2021), https://arxiv.org/abs/2107.07511 .

* Split conformal (Lei et al., 2018, https://doi.org/10.1080/01621459.2017.1307116): score
  |y - median| / s_i, interval median +- qhat * s_i.
* CQR (Romano, Patterson & Candes, 2019, https://arxiv.org/abs/1905.03222): score
  max(lo - y, y - hi) / s_i, interval [lo - qhat s_i, hi + qhat s_i].
* ACI (Gibbs & Candes, 2021, https://arxiv.org/abs/2106.00170): alpha_{t+1} = alpha_t + gamma (alpha - err_t),
  run online, one alpha per series.
* EnbPI-style sliding residual window (Xu & Xie, 2021, https://arxiv.org/abs/2010.09107): the
  calibration scores are replaced online by the most recent residuals of the same series.

Scores are normalised by the training scale s_i of each series so that they can be pooled over the
series, and one qhat is computed per forecast horizon h (24 groups), because errors grow with h.
Arrays: forecasts (n_origins, N, H, K), truth (n_origins, N, H), scale (N,).
"""
from __future__ import annotations

import numpy as np

from . import LEVELS


def _idx(tau):
    return [round(x, 4) for x in LEVELS].index(round(tau, 4))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1 - alpha) quantile: ceil((n + 1)(1 - alpha)) / n."""
    s = scores[~np.isnan(scores)]
    n = len(s)
    lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, lvl, method="higher"))


def base_interval(F, alpha):
    return F[..., _idx(alpha / 2)], F[..., _idx(1 - alpha / 2)]


def scores_split(F, Y, scale):
    med = F[..., _idx(0.5)]
    return np.abs(Y - med) / scale[None, :, None]


def scores_cqr(F, Y, scale, alpha):
    lo, hi = base_interval(F, alpha)
    return np.maximum(lo - Y, Y - hi) / scale[None, :, None]


def calibrate(F_cal, Y_cal, scale, alpha, method):
    """qhat per horizon, shape (H,)."""
    S = scores_split(F_cal, Y_cal, scale) if method == "split" else scores_cqr(F_cal, Y_cal, scale, alpha)
    H = S.shape[-1]
    return np.array([conformal_quantile(S[..., h].ravel(), alpha) for h in range(H)])


def apply(F, scale, qhat, alpha, method):
    s = scale[None, :, None] * qhat[None, None, :]
    if method == "split":
        med = F[..., _idx(0.5)]
        return med - s, med + s
    lo, hi = base_interval(F, alpha)
    return lo - s, hi + s


def calibrate_groups(F_cal, Y_cal, scale, alpha, groups, method="cqr"):
    """Mondrian (group-conditional) conformal, Vovk et al. (2005, ch. 4): one qhat per group of series,
    pooling the scores of all origins and hours of its members. groups: (N,) int labels.
    groups = arange(N) is per-series calibration. Returns qhat per series, shape (N,)."""
    S = scores_split(F_cal, Y_cal, scale) if method == "split" else scores_cqr(F_cal, Y_cal, scale, alpha)
    q = np.empty(len(groups))
    for g in np.unique(groups):
        m = groups == g
        q[m] = conformal_quantile(S[:, m].ravel(), alpha)
    return q


def apply_groups(F, scale, qhat, alpha, method="cqr"):
    """Interval with a per-series qhat (N,), same convention as ``apply``."""
    s = (scale * qhat)[None, :, None]
    if method == "split":
        med = F[..., _idx(0.5)]
        return med - s, med + s
    lo, hi = base_interval(F, alpha)
    return lo - s, hi + s


def aci(F, Y, scale, cal_scores, alpha, gamma=0.05, method="cqr", window=None):
    """Online conformal over a stream of daily origins (axis 0).

    cal_scores: (n_cal_origins, N, H) normalised scores on the calibration split.
    gamma=0 and window=None gives plain split conformal / CQR (static calibration).
    window=int gives an EnbPI-style sliding window of the most recent ``window`` days of
    residuals per series (feedback arrives once per day, after the 24 hours are observed).
    Returns lo, hi of shape (n_origins, N, H) and the alpha trajectory (n_origins, N).
    """
    n_o, N, H = Y.shape
    alpha_t = np.full(N, alpha)
    pooled = [cal_scores[..., h].ravel() for h in range(H)]
    pooled = [p[~np.isnan(p)] for p in pooled]
    hist = list(cal_scores)  # list of (N, H) per day for the sliding window
    LO = np.zeros_like(Y)
    HI = np.zeros_like(Y)
    traj = np.zeros((n_o, N))
    for t in range(n_o):
        traj[t] = alpha_t
        if window is None:
            # quantile of the pooled calibration scores at level 1 - alpha_t (per series)
            lvl = np.clip(1 - alpha_t, 0, 1)
            q = np.stack([np.quantile(pooled[h], lvl) for h in range(H)], axis=1)  # (N, H)
        else:
            W = np.stack(hist[-window:], 0)  # (w, N, H) per-series recent residuals
            n = W.shape[0] * H
            Wf = W.transpose(1, 0, 2).reshape(N, -1)  # pool the hours of the window per series
            lvl = np.clip(np.ceil((n + 1) * (1 - alpha_t)) / n, 0, 1)
            q = np.stack([np.nanquantile(Wf[i], lvl[i]) for i in range(N)])[:, None].repeat(H, 1)
        s = q * scale[:, None]
        if method == "split":
            med = F[t][..., _idx(0.5)]
            lo, hi = med - s, med + s
        else:
            a, b = base_interval(F[t], alpha)
            lo, hi = a - s, b + s
        LO[t], HI[t] = lo, hi
        y = Y[t]
        err = ((y < lo) | (y > hi)).astype(float)
        err = np.nanmean(np.where(np.isnan(y), np.nan, err), axis=1)
        err = np.nan_to_num(err, nan=alpha)
        alpha_t = alpha_t + gamma * (alpha - err)
        sc = (scores_split(F[t:t + 1], Y[t:t + 1], scale) if method == "split"
              else scores_cqr(F[t:t + 1], Y[t:t + 1], scale, alpha))[0]
        hist.append(sc)
    return LO, HI, traj
