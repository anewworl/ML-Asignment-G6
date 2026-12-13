"""Baselines: seasonal naive, linear quantile regression, LightGBM quantile regression.

All baselines are *global* direct multi-horizon models: one model shared by every series and
horizon, trained on rows (origin o, series i, horizon h) with features known at the origin.
Targets and lag features are divided by the series' training scale s_i so that series of very
different magnitudes can share one model (as DeepAR does with its scale factor nu_i).

* Seasonal naive with empirical residual quantiles: Hyndman & Athanasopoulos, FPP3 (2021),
  https://otexts.com/fpp3/simple-methods.html , https://otexts.com/fpp3/prediction-intervals.html
* Linear quantile regression: Koenker & Bassett (1978), https://doi.org/10.2307/1913643 ,
  fitted by minimising the pinball loss with Adam (all 19 quantiles jointly, one linear head each).
* LightGBM quantile regression: Ke et al. (2017), https://papers.nips.cc/paper/6907 ,
  https://github.com/microsoft/LightGBM (objective="quantile").
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from . import HORIZON, LEVELS
from .data import Dataset
from .metrics import sort_quantiles

H = HORIZON
LAGS_SEASONAL = (24, 48, 168, 336)
MIN_HISTORY = 336


# --------------------------------------------------------------------------- features
def make_features(ds: Dataset, origins: np.ndarray):
    """Return X (n_o, N, H, F), Y (n_o, N, H) in scaled units, and feature names."""
    z = ds.values / ds.scale[None, :]
    tf_hour = ds.index.hour.values
    tf_dow = ds.index.day_of_week.values
    n_o, N = len(origins), ds.N
    feats, names = [], []
    o = origins[:, None]                      # (n_o, 1)
    t = o + np.arange(H)[None, :]             # (n_o, H) target times
    last24 = np.stack([z[origins - k] for k in range(1, 25)], axis=-1)  # (n_o, N, 24)
    feats.append(np.repeat(last24[:, :, None, :], H, axis=2))
    names += [f"lag_o-{k}" for k in range(1, 25)]
    for L in LAGS_SEASONAL:
        feats.append(z[t - L].transpose(0, 2, 1)[..., None])  # (n_o, N, H, 1)
        names.append(f"lag_t-{L}")
    win = np.stack([z[oo - 168:oo] for oo in origins])        # (n_o, 168, N)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(win, axis=1), np.nanstd(win, axis=1)  # (n_o, N)
    feats.append(np.repeat(mu[:, :, None, None], H, axis=2))
    feats.append(np.repeat(sd[:, :, None, None], H, axis=2))
    names += ["mean_168", "std_168"]
    hod = np.broadcast_to(tf_hour[t][:, None, :, None], (n_o, N, H, 1))
    dow = np.broadcast_to(tf_dow[t][:, None, :, None], (n_o, N, H, 1))
    hh = np.broadcast_to(np.arange(H)[None, None, :, None], (n_o, N, H, 1))
    logs = np.broadcast_to(np.log(ds.scale)[None, :, None, None], (n_o, N, H, 1))
    feats += [hod, dow, hh, logs]
    names += ["hour", "dow", "h", "log_scale"]
    X = np.concatenate([f.astype(np.float32) for f in feats], axis=-1)
    Y = z[t].transpose(0, 2, 1).astype(np.float32)
    return X, Y, names


def train_origins(ds: Dataset, test_hour_offset: int) -> np.ndarray:
    """Daily origins inside the training split, at the same hour of day as the test origins."""
    s, e = ds.splits["train"]
    first = MIN_HISTORY + ((test_hour_offset - MIN_HISTORY) % 24)
    return np.arange(first, e - H + 1, 24)


def flatten(X, Y, rng=None, max_rows=None, drop_nan=True):
    Xf = X.reshape(-1, X.shape[-1])
    Yf = Y.reshape(-1)
    keep = ~np.isnan(Yf)
    if drop_nan:
        keep &= ~np.isnan(Xf).any(1)
    idx = np.flatnonzero(keep)
    if max_rows and len(idx) > max_rows:
        idx = rng.choice(idx, max_rows, replace=False)
    return Xf[idx], Yf[idx]


# --------------------------------------------------------------------------- seasonal naive
class SeasonalNaive:
    """yhat_{o+h} = y_{o+h-m}; quantiles = yhat + per-series empirical residual quantiles."""

    def __init__(self, season=24):
        self.season = season

    def fit(self, ds: Dataset):
        s, e = ds.splits["train"]
        z = ds.values[s:e]
        r = (z[self.season:] - z[:-self.season]) / ds.scale[None, :]
        self.rq = np.nanquantile(r, LEVELS, axis=0).T.astype(np.float32)  # (N, K)
        self.rq = np.nan_to_num(self.rq)
        self.n_params = int(self.rq.size)
        return self

    def predict(self, ds: Dataset, origins):
        t = origins[:, None] + np.arange(H)[None, :]
        z = ds.values
        k = int(np.ceil(H / self.season)) * self.season if self.season < H else self.season
        # for season < H, repeat the last observed season (the forecast must not use y after o)
        tt = t - self.season
        tt = np.where(tt >= origins[:, None], tt - k, tt)
        point = z[tt].transpose(0, 2, 1)  # (n_o, N, H)
        F = point[..., None] + (self.rq * ds.scale[:, None])[None, :, None, :]
        return sort_quantiles(F)


# --------------------------------------------------------------------------- linear QR
class LinearQR:
    """Linear quantile regression for all 19 levels, trained with the pinball loss.

    Categorical features (hour, dow, h) are one-hot encoded; numerical features are standardised.
    """

    def __init__(self, epochs=15, lr=1e-2, batch=8192, l2=0.0, seed=0, device=None):
        self.epochs, self.lr, self.batch, self.l2, self.seed = epochs, lr, batch, l2, seed
        self.device = device

    def _design(self, X):
        num = X[:, :-4]
        num = (np.nan_to_num(num) - self.mu) / self.sd
        hour = np.eye(24, dtype=np.float32)[X[:, -4].astype(int)]
        dow = np.eye(7, dtype=np.float32)[X[:, -3].astype(int)]
        hh = np.eye(H, dtype=np.float32)[X[:, -2].astype(int)]
        return np.concatenate([num, X[:, -1:] - self.ls_mu, hour, dow, hh], 1).astype(np.float32)

    def fit(self, X, y):
        import torch
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.seed)
        num = np.nan_to_num(X[:, :-4])
        self.mu, self.sd = num.mean(0), num.std(0) + 1e-6
        self.ls_mu = X[:, -1:].mean()
        D = self._design(X)
        Xt = torch.tensor(D, device=dev)
        yt = torch.tensor(y, device=dev)[:, None]
        tau = torch.tensor(LEVELS, device=dev)[None, :]
        lin = torch.nn.Linear(D.shape[1], len(LEVELS)).to(dev)
        opt = torch.optim.Adam(lin.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        g = torch.Generator(device=dev).manual_seed(self.seed)
        n = len(Xt)
        for ep in range(self.epochs):
            perm = torch.randperm(n, device=dev, generator=g)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                d = yt[b] - lin(Xt[b])
                loss = torch.maximum(tau * d, (tau - 1) * d).mean()
                if self.l2:
                    loss = loss + self.l2 * (lin.weight ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.W = lin.weight.detach().cpu().numpy().T
        self.b = lin.bias.detach().cpu().numpy()
        self.n_params = int(self.W.size + self.b.size)
        return self

    def predict_rows(self, X):
        return self._design(X) @ self.W + self.b


# --------------------------------------------------------------------------- LightGBM QR
class LightGBMQR:
    def __init__(self, seed=0, n_estimators=400, learning_rate=0.05, num_leaves=63,
                 min_child_samples=100, early_stopping=30, n_jobs=-1):
        self.seed = seed
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, min_child_samples=min_child_samples,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, n_jobs=n_jobs, verbose=-1)
        self.early_stopping = early_stopping

    def fit(self, X, y, X_val=None, y_val=None, names=None):
        import lightgbm as lgb
        self.models = []
        cat = [names.index(c) for c in ("hour", "dow", "h")] if names else "auto"
        for tau in LEVELS:
            m = lgb.LGBMRegressor(objective="quantile", alpha=tau, **self.params)
            kw = {}
            if X_val is not None:
                kw = dict(eval_set=[(X_val, y_val)], eval_metric="quantile",
                          callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
            m.fit(X, y, categorical_feature=cat, **kw)
            self.models.append(m)
        self.n_params = int(sum(m.booster_.num_trees() * (2 * self.params["num_leaves"] - 1)
                                for m in self.models))  # nodes, as a size proxy
        return self

    def predict_rows(self, X):
        return np.stack([m.predict(X) for m in self.models], axis=1)


def predict_grid(model, X, scale):
    """Row model -> quantile tensor (n_o, N, H, K) in original units, crossing removed."""
    shp = X.shape[:-1]
    Q = model.predict_rows(X.reshape(-1, X.shape[-1])).reshape(*shp, len(LEVELS))
    Q = Q * scale[None, :, None, None]
    return sort_quantiles(Q)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t
