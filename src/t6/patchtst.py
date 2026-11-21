"""PatchTST with a quantile head, a direct multi-horizon transformer baseline.

Nie, Nguyen, Sinthong & Kalagnanam (2023), "A time series is worth 64 words: long-term forecasting
with transformers", ICLR 2023, https://arxiv.org/abs/2211.14730 . Official code consulted:
https://github.com/yuqinie98/PatchTST . No code was copied; written by the team with AI assistance.

What we keep from the paper: channel independence (one univariate model shared by all series),
patching (patch 24 h, stride 12 h over a 168 h context = 13 tokens), a vanilla transformer encoder,
instance normalisation of every input window (RevIN, Kim et al. 2022, https://openreview.net/forum?id=cGDAkQo1C0p)
and a flatten + linear head that outputs the whole 24 h horizon at once.
What we change: the head outputs the 19 quantiles of t6.LEVELS per step and is trained with the
pinball loss (Koenker & Bassett, 1978) instead of MSE, so the model is probabilistic. Windows are
sampled with probability proportional to the series scale, as for DeepAR, so the training loss
matches the scale-weighted evaluation metrics.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import HORIZON, LEVELS


class PatchTSTNet(nn.Module):
    def __init__(self, context=168, patch=24, stride=12, d_model=128, heads=8, layers=3, d_ff=256,
                 dropout=0.2, n_q=len(LEVELS)):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_tok = (context - patch) // stride + 1
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_tok, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_tok * d_model, HORIZON * n_q))
        self.n_q = n_q

    def forward(self, x):
        """x: (B, C) normalised context -> (B, H, K) normalised quantiles."""
        tok = x.unfold(1, self.patch, self.stride)            # (B, n_tok, patch)
        h = self.encoder(self.embed(tok) + self.pos)
        return self.head(h).view(-1, HORIZON, self.n_q)


class PatchTSTQ:
    def __init__(self, context_length=168, lr=1e-3, batch_size=256, epochs=200, batches_per_epoch=100,
                 patience=15, seed=0, device=None, **net_kw):
        self.C, self.H = context_length, HORIZON
        self.lr, self.bs, self.epochs, self.bpe, self.patience, self.seed = lr, batch_size, epochs, batches_per_epoch, patience, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.net = PatchTSTNet(context_length, **net_kw).to(self.device)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.tau = torch.tensor(LEVELS, device=self.device)

    def _norm(self, ctx):
        mu = ctx.mean(1, keepdim=True)
        sd = ctx.std(1, keepdim=True) + 1e-5 + 1e-3 * ctx.abs().mean(1, keepdim=True)
        return (ctx - mu) / sd, mu, sd

    def _forward(self, ctx):
        x, mu, sd = self._norm(ctx)
        q = self.net(x)
        return q * sd[:, :, None] + mu[:, :, None]  # (B, H, K) in original units

    def _pinball(self, q, y, w):
        d = y[..., None] - q                                     # (B, H, K)
        pl = torch.maximum(self.tau * d, (self.tau - 1) * d).mean((1, 2))
        return (pl / w).mean()                                   # scale-free per window

    def _windows(self, Z, sid, t0, L):
        t = t0[:, None] + torch.arange(L, device=self.device)[None, :]
        return Z[t, sid[:, None]]

    def fit(self, values, train_end, val_origins, log=print):
        Z = torch.tensor(np.nan_to_num(values, nan=0.0), device=self.device, dtype=torch.float32)
        first = np.argmax(~np.isnan(values), axis=0)
        lo = first
        hi = train_end - (self.C + self.H)
        series = np.flatnonzero(hi > lo)
        w = np.nanmean(np.abs(values[:train_end, series]), axis=0)
        w = w / w.sum()
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        best, best_state, bad, hist = math.inf, None, 0, []
        t_start = time.perf_counter()
        for ep in range(self.epochs):
            self.net.train()
            tot = 0.0
            for _ in range(self.bpe):
                sid = rng.choice(series, self.bs, p=w)
                t0 = rng.integers(lo[sid], hi)
                sid_t, t0_t = torch.tensor(sid, device=self.device), torch.tensor(t0, device=self.device)
                win = self._windows(Z, sid_t, t0_t, self.C + self.H)
                ctx, y = win[:, :self.C], win[:, self.C:]
                scale = ctx.abs().mean(1).clamp_min(1e-5)
                loss = self._pinball(self._forward(ctx), y, scale)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item()
            val = self._val(Z, values, val_origins)
            sched.step(val)
            hist.append({"epoch": ep, "train_loss": tot / self.bpe, "val_crps": val})
            log(f"  epoch {ep:3d} train={tot / self.bpe:.4f} val_crps={val:.4f}")
            if val < best - 1e-5:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.train_seconds = time.perf_counter() - t_start
        self.history = hist
        return self

    @torch.no_grad()
    def _predict(self, Z, origins):
        self.net.eval()
        N = Z.shape[1]
        sid = torch.arange(N, device=self.device)
        out = []
        for o in origins:
            ctx = self._windows(Z, sid, torch.full((N,), int(o) - self.C, device=self.device), self.C)
            out.append(self._forward(ctx))
        return torch.stack(out)                                   # (n_o, N, H, K)

    def _val(self, Z, values, origins):
        """Scale-weighted CRPS (quantile approximation) of the tune-split forecasts."""
        q = self._predict(Z, origins)
        t = torch.tensor(origins, device=self.device)[:, None] + torch.arange(self.H, device=self.device)
        y = Z[t].permute(0, 2, 1)                                 # (n_o, N, H)
        m = torch.tensor(~np.isnan(values), device=self.device)[t].permute(0, 2, 1)
        d = y[..., None] - q
        pl = torch.maximum(self.tau * d, (self.tau - 1) * d).mean(-1)
        return float(2 * (pl * m).sum() / (y.abs() * m).sum())

    def predict_quantiles(self, values, origins):
        Z = torch.tensor(np.nan_to_num(values, nan=0.0), device=self.device, dtype=torch.float32)
        return np.sort(self._predict(Z, origins).cpu().numpy(), axis=-1).astype(np.float32)
