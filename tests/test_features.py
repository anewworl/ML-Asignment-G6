"""Leakage tests for the baseline features and the seasonal naive forecaster (``t6.baselines``).

A forecast made at origin o may only use observations before o. Each test overwrites every value
from o on with noise and checks that what the model sees (features, seasonal naive forecast) does not
change. If any feature looked at y_t for t >= o, these tests would fail.
"""
import numpy as np
import pytest

from t6 import HORIZON, LEVELS
from t6.baselines import MIN_HISTORY, SeasonalNaive, make_features, train_origins
from t6.data import Dataset


def scramble_from(ds, origin, seed=1):
    """Copy of ds whose values from ``origin`` on are replaced by noise (scale and splits kept)."""
    rng = np.random.default_rng(seed)
    v = ds.values.copy()
    v[origin:] = rng.uniform(-1e6, 1e6, size=v[origin:].shape).astype(np.float32)
    return Dataset(ds.name, v, ds.index, dict(ds.splits), ds.scale.copy())


def test_feature_shapes(toy):
    o = toy.origins("test")
    X, Y, names = make_features(toy, o)
    assert X.shape == (len(o), toy.N, HORIZON, len(names))
    assert Y.shape == (len(o), toy.N, HORIZON)
    assert len(names) == len(set(names)) == 34


@pytest.mark.parametrize("split", ["tune", "calib", "test"])
def test_features_do_not_use_the_future(toy, split):
    for o in toy.origins(split):
        X, _, _ = make_features(toy, np.array([o]))
        X2, _, _ = make_features(scramble_from(toy, o), np.array([o]))
        np.testing.assert_array_equal(X, X2, err_msg=f"feature leak at origin {o}")


def test_targets_are_the_scaled_future_values(toy):
    o = toy.origins("test")
    _, Y, _ = make_features(toy, o)
    for i, oo in enumerate(o):
        np.testing.assert_allclose(Y[i], (toy.values[oo:oo + HORIZON] / toy.scale).T, rtol=1e-6)


def test_train_origins_stay_in_train_and_match_test_hour(toy):
    test_hour = int(toy.origins("test")[0])
    o = train_origins(toy, test_hour)
    s, e = toy.splits["train"]
    assert len(o) > 0
    assert o[0] >= MIN_HISTORY, "enough history for the 336-hour lag"
    assert (o + HORIZON <= e).all(), "training targets must not reach the tune split"
    assert ((o - test_hour) % 24 == 0).all(), "same hour of day as the test origins"


@pytest.mark.parametrize("season", [24, 168])
def test_seasonal_naive_does_not_use_the_future(toy, season):
    sn = SeasonalNaive(season).fit(toy)
    for o in toy.origins("test"):
        F = sn.predict(toy, np.array([o]))
        F2 = sn.predict(scramble_from(toy, o), np.array([o]))
        np.testing.assert_array_equal(F, F2)


def test_seasonal_naive_repeats_last_day(toy):
    sn = SeasonalNaive(24).fit(toy)
    o = toy.origins("test")
    F = sn.predict(toy, o)
    assert F.shape == (len(o), toy.N, HORIZON, len(LEVELS))
    point = F - (sn.rq * toy.scale[:, None])[None, :, None, :]
    for i, oo in enumerate(o):
        last_day = toy.values[oo - 24:oo].T                        # (N, 24)
        np.testing.assert_allclose(point[i], np.repeat(last_day[..., None], len(LEVELS), -1),
                                   rtol=1e-5)


def test_seasonal_naive_quantiles_do_not_cross(toy):
    F = SeasonalNaive(24).fit(toy).predict(toy, toy.origins("test"))
    assert (np.diff(F, axis=-1) >= 0).all()
