"""DeepAR (Salinas, Flunkert, Gasthaus & Januschowski, 2020) re-implemented in plain PyTorch.

Paper: https://doi.org/10.1016/j.ijforecast.2019.07.001 (preprint https://arxiv.org/abs/1704.04110).
Reference implementation consulted: GluonTS DeepAR (Alexandrov et al., 2020),
https://github.com/awslabs/gluonts/tree/dev/src/gluonts/torch/model/deepar . No code was copied;
this file was written by the team (with AI assistance, see the report's AI-use declaration).

Model (paper Sec. 3): an LSTM (Hochreiter & Schmidhuber, 1997, https://doi.org/10.1162/neco.1997.9.8.1735)
    h_t = LSTM(h_{t-1}, [z_{t-1}/nu, z_{t-24}/nu, z_{t-168}/nu, x_t, e_i, log nu])
    theta_t = head(h_t),   z_t ~ l(z | theta_t)
trained by maximising sum_t log l(z_t | theta_t) over random windows (context C + horizon H),
with one scale nu_i per window (computed on the context range) and windows sampled with
probability proportional to nu_i (paper Sec. 3.4). Forecasts are obtained by ancestral sampling.

Likelihoods (paper Sec. 3.1): Gaussian, Student-t and negative binomial (with the paper's scale
handling mu = nu * mu~, alpha = alpha~ / sqrt(nu)).

Deviation from the paper (documented in the report): the scale is the mean |z| of the context
(GluonTS default) instead of 1 + mean(z), because Traffic occupancies are in [0, 1] where 1 + mean
does not rescale; and lags z_{t-24}, z_{t-168} are added as inputs as in GluonTS.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import HORIZON, LEVELS

LAGS = (1, 24, 168)


# --------------------------------------------------------------------------- likelihoods
class Gaussian(nn.Module):
    n_out = 2

    def nll(self, p, z):
        mu, sigma = p
        return -torch.distributions.Normal(mu, sigma).log_prob(z)

    def params(self, out, nu):
        mu = out[..., 0] * nu
        sigma = (Fn.softplus(out[..., 1]) + 1e-4) * nu
        return mu, sigma

    def sample(self, p):
        return torch.distributions.Normal(*p).sample()


class StudentT(nn.Module):
    n_out = 3

    def nll(self, p, z):
        df, mu, sigma = p
        return -torch.distributions.StudentT(df, mu, sigma).log_prob(z)

    def params(self, out, nu):
        df = 2.0 + Fn.softplus(out[..., 0])
        mu = out[..., 1] * nu
        sigma = (Fn.softplus(out[..., 2]) + 1e-4) * nu
        return df, mu, sigma

    def sample(self, p):
        return torch.distributions.StudentT(*p).sample()


class NegBin(nn.Module):
    """Negative binomial parameterised by mean mu and shape alpha (paper eq. for count data).
    Var = mu + alpha mu^2. Defined for non-negative values; the log-pmf uses lgamma so it extends
    to non-integer z (as in GluonTS)."""
    n_out = 2

    def params(self, out, nu):
        mu = (Fn.softplus(out[..., 0]) + 1e-4) * nu
        alpha = (Fn.softplus(out[..., 1]) + 1e-4) / torch.sqrt(nu)
        return mu, alpha

    def nll(self, p, z):
        mu, alpha = p
        r = 1.0 / alpha
        z = z.clamp_min(0)
        ll = (torch.lgamma(z + r) - torch.lgamma(r) - torch.lgamma(z + 1)
              + r * torch.log(r / (r + mu)) + z * torch.log(mu / (r + mu)))
        return -ll

    def sample(self, p):
        mu, alpha = p
        r = 1.0 / alpha
        lam = torch.distributions.Gamma(r, r / mu).sample()  # Poisson-Gamma mixture
        return torch.poisson(lam)


LIKELIHOODS = {"gaussian": Gaussian, "student_t": StudentT, "negbin": NegBin}


# --------------------------------------------------------------------------- network
class DeepARNet(nn.Module):
    def __init__(self, n_series, likelihood="gaussian", hidden=40, layers=3, emb_dim=20,
                 n_time_feats=2, dropout=0.1):
        super().__init__()
        self.lik = LIKELIHOODS[likelihood]()
        self.emb = nn.Embedding(n_series, emb_dim)
        n_in = len(LAGS) + n_time_feats + emb_dim + 1
        self.rnn = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, self.lik.n_out)

    def inputs(self, lags, tf, sid, nu):
        """lags: (B, T, L) raw values, tf: (B, T, F), sid: (B,), nu: (B, 1)."""
        B, T, _ = lags.shape
        e = self.emb(sid)[:, None, :].expand(B, T, -1)
        ls = torch.log(nu)[:, None, :].expand(B, T, 1)
        return torch.cat([lags / nu[:, None, :], tf, e, ls], dim=-1)

    def forward(self, x, state=None):
        h, state = self.rnn(x, state)
        return self.head(h), state


# --------------------------------------------------------------------------- data access on GPU
class SeriesBank:
    """Keeps the (T, N) matrix and the time features on the device and gathers windows."""

    def __init__(self, values, time_feats, device):
        v = np.nan_to_num(values, nan=0.0)
        self.obs = torch.tensor(~np.isnan(values), device=device)
        self.z = torch.tensor(v, device=device, dtype=torch.float32)
        self.tf = torch.tensor(time_feats, device=device)
        self.device = device

    def window(self, sid, t0, length):
        """Targets z[t0 : t0+length] and lag inputs for those steps. sid, t0: (B,) long tensors."""
        ar = torch.arange(length, device=self.device)
        t = t0[:, None] + ar[None, :]                                   # (B, L)
        tgt = self.z[t, sid[:, None]]
        obs = self.obs[t, sid[:, None]]
        lags = torch.stack([self.z[t - L, sid[:, None]] for L in LAGS], dim=-1)  # (B, L, n_lags)
        return tgt, obs, lags, self.tf[t]


def _scale(ctx, obs):
    n = obs.float().sum(1, keepdim=True).clamp_min(1.0)
    nu = (ctx.abs() * obs).sum(1, keepdim=True) / n
    return nu.clamp_min(1e-3) if ctx.abs().max() > 10 else nu.clamp_min(1e-5)


class DeepAR:
    def __init__(self, n_series, likelihood="gaussian", context_length=168, hidden=40, layers=3,
                 emb_dim=20, dropout=0.1, lr=1e-3, batch_size=128, epochs=40, batches_per_epoch=100,
                 weighted_sampling=True, num_samples=200, patience=8, seed=0, device=None):
        self.kw = dict(likelihood=likelihood, hidden=hidden, layers=layers, emb_dim=emb_dim, dropout=dropout)
        self.C, self.H = context_length, HORIZON
        self.lr, self.bs, self.epochs, self.bpe = lr, batch_size, epochs, batches_per_epoch
        self.weighted, self.S, self.patience, self.seed = weighted_sampling, num_samples, patience, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_series = n_series
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = DeepARNet(n_series, **self.kw).to(self.device)
        self.n_params = sum(p.numel() for p in self.net.parameters())

    # ---------------------------------------------------------------- training
    def _loss(self, bank, sid, t0):
        L = self.C + self.H
        tgt, obs, lags, tf = bank.window(sid, t0, L)
        nu = _scale(tgt[:, :self.C], obs[:, :self.C])
        x = self.net.inputs(lags, tf, sid, nu)
        out, _ = self.net(x)
        p = self.net.lik.params(out, nu)
        nll = self.net.lik.nll(p, tgt)
        return (nll * obs).sum() / obs.sum().clamp_min(1)

    def _valid_starts(self, values, start, end):
        """For each series, window starts t0 with full lag history and an observed context."""
        first = np.argmax(~np.isnan(values), axis=0)  # first observed index per series
        lo = np.maximum(first + max(LAGS), max(LAGS))
        hi = end - (self.C + self.H)
        return np.maximum(lo, start), hi

    def fit(self, values, time_feats, train_end, val_origins=None, log=print):
        bank = SeriesBank(values, time_feats, self.device)
        lo, hi = self._valid_starts(values, 0, train_end)
        ok = hi > lo
        series = np.flatnonzero(ok)
        if self.weighted:  # sample series proportionally to their scale (paper Sec. 3.4)
            w = np.nanmean(np.abs(values[:train_end, series]), axis=0)
            w = w / w.sum()
        else:
            w = np.full(len(series), 1.0 / len(series))
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        best, best_state, bad, hist = math.inf, None, 0, []
        t_start = time.perf_counter()
        for ep in range(self.epochs):
            self.net.train()
            tot = 0.0
            for _ in range(self.bpe):
                sid = rng.choice(series, self.bs, p=w)
                t0 = rng.integers(lo[sid], hi)
                sid_t = torch.tensor(sid, device=self.device)
                t0_t = torch.tensor(t0, device=self.device)
                loss = self._loss(bank, sid_t, t0_t)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
                opt.step()
                tot += loss.item()
            val = self.val_loss(bank, val_origins) if val_origins is not None else tot / self.bpe
            sched.step(val)
            hist.append({"epoch": ep, "train_nll": tot / self.bpe, "val_nll": val})
            log(f"  epoch {ep:3d} train_nll={tot / self.bpe:.4f} val_nll={val:.4f}")
            if val < best - 1e-4:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.train_seconds = time.perf_counter() - t_start
        self.history = hist
        return self

    @torch.no_grad()
    def val_loss(self, bank, origins):
        """NLL of the 24-h forecast windows starting at the tune-split origins (all series)."""
        self.net.eval()
        N = bank.z.shape[1]
        tot, cnt = 0.0, 0
        for o in origins:
            sid = torch.arange(N, device=self.device)
            t0 = torch.full((N,), int(o) - self.C, device=self.device)
            tgt, obs, lags, tf = bank.window(sid, t0, self.C + self.H)
            nu = _scale(tgt[:, :self.C], obs[:, :self.C])
            out, _ = self.net(self.net.inputs(lags, tf, sid, nu))
            nll = self.net.lik.nll(self.net.lik.params(out, nu), tgt)[:, self.C:]
            m = obs[:, self.C:]
            tot += (nll * m).sum().item()
            cnt += m.sum().item()
        return tot / max(cnt, 1)

    # ---------------------------------------------------------------- forecasting
    @torch.no_grad()
    def sample_paths(self, values, time_feats, origin, num_samples=None, chunk=None):
        """Ancestral sampling of S paths for every series from one origin. Returns (S, N, H)."""
        self.net.eval()
        S = num_samples or self.S
        bank = SeriesBank(values, time_feats, self.device)
        N = bank.z.shape[1]
        chunk = chunk or max(1, 40000 // S)
        outs = []
        for a in range(0, N, chunk):
            sid = torch.arange(a, min(N, a + chunk), device=self.device)
            B = len(sid)
            t0 = torch.full((B,), int(origin) - self.C, device=self.device)
            ctx, obs, lags, tf = bank.window(sid, t0, self.C)
            nu = _scale(ctx, obs)
            _, state = self.net(self.net.inputs(lags, tf, sid, nu))
            # repeat for S samples
            rep = lambda x: x.repeat_interleave(S, dim=0)  # noqa: E731
            state = tuple(s.repeat_interleave(S, dim=1) for s in state)
            sidS, nuS = rep(sid), rep(nu)
            prev = rep(ctx[:, -1])
            fut_t = int(origin) + torch.arange(self.H, device=self.device)
            paths = []
            for h in range(self.H):
                t = fut_t[h]
                l24 = bank.z[t - 24, sidS]
                l168 = bank.z[t - 168, sidS]
                lag = torch.stack([prev, l24, l168], -1)[:, None, :]
                tfh = bank.tf[t][None, None, :].expand(B * S, 1, -1)
                out, state = self.net(self.net.inputs(lag, tfh, sidS, nuS), state)
                z = self.net.lik.sample(self.net.lik.params(out[:, 0], nuS[:, 0]))
                paths.append(z)
                prev = z
            P = torch.stack(paths, -1).view(B, S, self.H).permute(1, 0, 2)
            outs.append(P.cpu())
        return torch.cat(outs, 1).numpy()

    def predict_quantiles(self, values, time_feats, origins, keep_samples=False):
        """Quantile tensor (n_o, N, H, K) and optionally the raw samples."""
        Q, Ss = [], []
        lv = np.asarray(LEVELS)
        for o in origins:
            P = self.sample_paths(values, time_feats, o)
            Q.append(np.quantile(P, lv, axis=0).transpose(1, 2, 0))
            if keep_samples:
                Ss.append(P)
        Q = np.stack(Q).astype(np.float32)
        return (Q, np.stack(Ss)) if keep_samples else Q
