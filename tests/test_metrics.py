"""Tests for ``t6.metrics`` against known answers.

* pinball loss: its minimiser over a sample is the empirical tau-quantile (Koenker & Bassett, 1978);
* rho-risk at 0.5 equals ND, because 2 * rho_0.5(z - m) = |z - m|;
* CRPS of a Gaussian forecast has the closed form (Gneiting & Raftery, 2007)
      CRPS(N(mu, s^2), y) = s * [ u (2 Phi(u) - 1) + 2 phi(u) - 1/sqrt(pi) ],  u = (y - mu) / s,
  which both the 19-quantile approximation and the exact sample CRPS must match;
* coverage (PICP) and width on hand-made intervals.
Only NumPy and the standard library are needed.
"""
import math
from statistics import NormalDist

import numpy as np
import pytest

from t6 import LEVELS
from t6.metrics import evaluate, interval_metrics, pinball, sample_crps, sort_quantiles

K = len(LEVELS)


def gaussian_crps(mu, s, y):
    u = (y - mu) / s
    Phi = 0.5 * (1 + np.vectorize(math.erf)(u / math.sqrt(2)))
    phi = np.exp(-0.5 * u ** 2) / math.sqrt(2 * math.pi)
    return s * (u * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))


def gaussian_quantiles(mu, s):
    z = np.array([NormalDist().inv_cdf(t) for t in LEVELS])
    return mu[..., None] + s[..., None] * z


@pytest.fixture
def gaussian_case():
    rng = np.random.default_rng(0)
    shape = (4, 30, 24)                       # (origins, series, horizon)
    mu = rng.uniform(5, 20, shape)
    s = rng.uniform(0.5, 3, shape)
    y = mu + s * rng.standard_normal(shape)
    return mu, s, y


# --------------------------------------------------------------------------- pinball loss
def test_pinball_values():
    assert pinball(1.0, 1.0, 0.9) == 0
    assert pinball(1.0, 0.0, 0.9) == pytest.approx(0.9)   # under-prediction costs tau
    assert pinball(0.0, 1.0, 0.9) == pytest.approx(0.1)   # over-prediction costs 1 - tau
    y = np.random.default_rng(1).normal(size=1000)
    assert (pinball(y, 0.3, 0.7) >= 0).all()


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_pinball_minimiser_is_the_quantile(tau):
    y = np.random.default_rng(2).exponential(size=2001)
    grid = np.linspace(y.min(), y.max(), 4001)
    loss = [pinball(y, q, tau).mean() for q in grid]
    best = grid[int(np.argmin(loss))]
    assert best == pytest.approx(np.quantile(y, tau), abs=0.01)


# --------------------------------------------------------------------------- evaluate
def test_perfect_forecast_scores_zero():
    y = np.random.default_rng(3).uniform(1, 10, (2, 5, 24))
    F = np.repeat(y[..., None], K, axis=-1)
    m = evaluate(F, y)
    for key in ("rho50", "rho90", "crps", "nd", "nrmse", "mae", "width80", "width90"):
        assert m[key] == pytest.approx(0, abs=1e-12), key
    assert m["picp80"] == m["picp90"] == 1


def test_rho50_equals_nd(gaussian_case):
    mu, s, y = gaussian_case
    m = evaluate(gaussian_quantiles(mu, s), y)
    assert m["rho50"] == pytest.approx(m["nd"], rel=1e-9)


def test_missing_truth_is_ignored(gaussian_case):
    mu, s, y = gaussian_case
    F = gaussian_quantiles(mu, s)
    y_nan = y.copy()
    y_nan[0, :5] = np.nan
    keep = ~np.isnan(y_nan)
    full = evaluate(F[keep][None], y[keep][None])
    assert evaluate(F, y_nan) == pytest.approx(full)


def test_quantile_crps_matches_gaussian_closed_form(gaussian_case):
    mu, s, y = gaussian_case
    exact = gaussian_crps(mu, s, y).sum() / np.abs(y).sum()
    approx = evaluate(gaussian_quantiles(mu, s), y)["crps"]
    # CRPS = integral over tau in (0, 1) of 2 * pinball. The 19-level grid (0.05 ... 0.95) averages
    # only the middle of the integrand and leaves out the tails, where the loss is small, so it
    # slightly over-estimates the exact value (about 5% here).
    assert approx == pytest.approx(exact, rel=0.10)
    assert approx > exact


def test_sample_crps_matches_gaussian_closed_form(gaussian_case):
    mu, s, y = gaussian_case
    S = 4000
    samples = mu + s * np.random.default_rng(4).standard_normal((S, *mu.shape))
    exact = gaussian_crps(mu, s, y).sum() / np.abs(y).sum()
    assert sample_crps(samples, y) == pytest.approx(exact, rel=0.01)


def test_sample_crps_of_a_point_mass_is_absolute_error():
    y = np.array([1.0, 2.0, 4.0])
    samples = np.tile(np.array([2.0, 2.0, 2.0]), (50, 1))
    assert sample_crps(samples, y) == pytest.approx((1 + 0 + 2) / 7)


def test_calibrated_gaussian_covers_at_nominal_rate(gaussian_case):
    mu, s, y = gaussian_case
    m = evaluate(gaussian_quantiles(mu, s), y)
    n = y.size
    for nominal in (80, 90):
        p = nominal / 100
        # binomial standard error, 4 sigma
        assert abs(m[f"picp{nominal}"] - p) < 4 * math.sqrt(p * (1 - p) / n)


# --------------------------------------------------------------------------- intervals
def test_interval_metrics_by_hand():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    lo = np.array([0.0, 2.5, 2.0, 5.0])
    hi = np.array([2.0, 3.0, 3.0, 6.0])        # covers y[0] and y[2] (bounds included)
    m = interval_metrics(y, lo, hi, prefix="90")
    assert m["picp90"] == 0.5
    assert m["width90"] == pytest.approx((2 + 0.5 + 1 + 1) / 10)


def test_interval_metrics_skip_nan():
    y = np.array([1.0, np.nan, 3.0])
    lo, hi = np.zeros(3), np.full(3, 2.0)
    assert interval_metrics(y, lo, hi)["picp"] == 0.5


# --------------------------------------------------------------------------- quantile crossing
def test_sort_quantiles_removes_crossing():
    rng = np.random.default_rng(5)
    F = rng.normal(size=(3, 4, 24, K))           # heavily crossed
    G = sort_quantiles(F)
    assert (np.diff(G, axis=-1) >= 0).all()
    np.testing.assert_allclose(np.sort(F, axis=-1), G)


def test_sorting_never_hurts_pinball_loss(gaussian_case):
    """Rearranging crossed quantiles cannot increase the quantile loss (Chernozhukov et al., 2010)."""
    mu, s, y = gaussian_case
    F = gaussian_quantiles(mu, s)
    F = F + np.random.default_rng(6).normal(scale=2.0, size=F.shape)   # make them cross
    assert evaluate(sort_quantiles(F), y)["crps"] <= evaluate(F, y)["crps"] + 1e-12
