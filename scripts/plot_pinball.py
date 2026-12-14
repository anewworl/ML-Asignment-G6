"""Figure for the slides: the pinball (quantile) loss and why its minimiser is a quantile.

Usage:  python scripts/plot_pinball.py            -> figures/pinball_loss.png

Left: rho_tau(u) = max(tau * u, (tau - 1) * u) with u = y - q, for tau = 0.1, 0.5, 0.9.
Right: the average pinball loss of a constant forecast q over a skewed sample (a gamma sample, shaped
like hourly load). Each curve is minimised exactly at the sample's tau-quantile (dashed lines), which
is why a model trained with the pinball loss learns quantiles (Koenker & Bassett, 1978,
https://doi.org/10.2307/1913643). Only NumPy and Matplotlib are needed.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
# colours of the presentation deck
NAVY, BLUE, AMBER, INK, MUTED, GRID = "#052C93", "#1689DB", "#E8A317", "#0E1838", "#5D6783", "#DCE2EE"
TAUS = [(0.1, BLUE), (0.5, NAVY), (0.9, AMBER)]


def pinball(u, tau):
    return np.maximum(tau * u, (tau - 1) * u)


def main():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 13,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))

    u = np.linspace(-2, 2, 401)
    for tau, c in TAUS:
        a.plot(u, pinball(u, tau), color=c, lw=2.6, label=f"τ = {tau}")
    a.axvline(0, color=MUTED, lw=0.8)
    a.annotate("forecast too high\ncost (1 − τ) per unit", (-0.12, 1.45), color=MUTED, fontsize=11, ha="right")
    a.annotate("forecast too low\ncost τ per unit", (0.12, 1.45), color=MUTED, fontsize=11)
    a.set_xlabel("u = y − q   (truth minus forecast)")
    a.set_ylabel("pinball loss ρτ(u)")
    a.set_ylim(0, 1.95)
    a.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))

    y = np.random.default_rng(0).gamma(shape=2.0, scale=1.0, size=20000)
    q = np.linspace(0, 7, 701)
    for tau, c in TAUS:
        loss = np.array([pinball(y - qq, tau).mean() for qq in q])
        b.plot(q, loss, color=c, lw=2.6)
        best = q[np.argmin(loss)]
        b.axvline(np.quantile(y, tau), color=c, lw=1.2, ls="--")
        b.plot(best, loss.min(), "o", color=c, ms=8)
    b.set_xlabel("constant forecast q   (sample: skewed, like hourly load)")
    b.set_ylabel("average pinball loss")
    b.set_title("minimum (dot) = sample τ-quantile (dashed)", fontsize=12, color=MUTED, loc="left")

    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "pinball_loss.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
