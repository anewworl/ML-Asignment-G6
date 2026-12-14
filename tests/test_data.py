"""Tests for the chronological splits and forecast origins in ``t6.data``.

Section 4.2 of the assignment requires time series to be split chronologically without shuffling;
these tests check that the splits are ordered, contiguous, of the documented length, and that no
statistic used for training is computed on later data.
"""
import numpy as np
import pytest

from t6 import HORIZON, data
from t6.experiment import truth

from conftest import DAYS, LATE_START, synthetic_panel, write_cache

DAY = 24


def test_splits_are_ordered_and_contiguous(toy):
    names = list(toy.splits)
    assert names == ["train", "tune", "calib", "test"]
    bounds = [toy.splits[k] for k in names]
    assert bounds[0][0] == 0
    for (s0, e0), (s1, e1) in zip(bounds, bounds[1:]):
        assert e0 == s1, "splits must touch: no gap and no overlap"
        assert s0 < e0 and s1 < e1
    assert bounds[-1][1] == toy.T, "the test split ends at the last observation"


def test_split_lengths(toy):
    length = {k: e - s for k, (s, e) in toy.splits.items()}
    assert length["test"] == data.TEST_DAYS * DAY
    assert length["calib"] == data.CALIB_DAYS * DAY
    assert length["tune"] == data.TUNE_DAYS * DAY
    assert sum(length.values()) == DAYS * DAY


def test_index_is_hourly_and_increasing(toy):
    steps = np.diff(toy.index.values).astype("timedelta64[h]").astype(int)
    assert (steps == 1).all()


@pytest.mark.parametrize("split, n_days", [("tune", data.TUNE_DAYS), ("calib", data.CALIB_DAYS),
                                            ("test", data.TEST_DAYS)])
def test_origins_stay_inside_their_split(toy, split, n_days):
    s, e = toy.splits[split]
    o = toy.origins(split)
    assert len(o) == n_days, "one 24-hour forecast per day, as in the DeepAR protocol"
    assert (np.diff(o) == DAY).all()
    assert o[0] == s
    assert (o + HORIZON <= e).all(), "a forecast window must not cross into the next split"


def test_truth_matches_values(toy):
    o = toy.origins("test")
    Y = truth(toy, o)
    assert Y.shape == (len(o), toy.N, HORIZON)
    for i, oo in enumerate(o):
        np.testing.assert_array_equal(Y[i], toy.values[oo:oo + HORIZON].T)


def test_scale_uses_training_split_only(cache_dir):
    values, index = synthetic_panel()
    write_cache(cache_dir, "electricity", values, index)
    base = data.load("electricity")
    tu = base.splits["train"][1]

    changed = values.copy()
    changed[tu:] *= 1000.0          # change everything after the training split
    write_cache(cache_dir, "electricity", changed, index)
    other = data.load("electricity")

    np.testing.assert_array_equal(base.scale, other.scale)
    expected = np.nanmean(np.abs(values[:tu]), axis=0) + 1e-8
    np.testing.assert_allclose(base.scale, expected, rtol=1e-6)


def test_scale_ignores_missing_values(toy):
    assert np.isnan(toy.values[:LATE_START, 2]).all()
    assert np.isfinite(toy.scale).all() and (toy.scale > 0).all()


def test_rolling_fold_moves_every_split_back_one_week(cache_dir):
    values, index = synthetic_panel()
    write_cache(cache_dir, "electricity", values, index)
    w0 = data.load("electricity")
    w1 = data.load("electricity_w1")
    week = data.TEST_DAYS * DAY
    assert w1.name == "electricity_w1"
    assert w1.T == w0.T - week
    np.testing.assert_array_equal(w1.values, w0.values[:w1.T])
    assert w1.splits["test"][1] == w0.splits["test"][0], "fold 1 is tested on the week before"
    for k in w0.splits:
        assert w1.splits[k][1] == w0.splits[k][1] - week


def test_time_features_are_scaled(toy):
    tf = toy.time_features()
    assert tf.shape == (toy.T, 2)
    assert tf.min() >= -0.5 and tf.max() <= 0.5
    hour = (tf[:, 0] + 0.5) * 23
    np.testing.assert_allclose(hour, toy.index.hour.values, atol=1e-4)


def test_describe_reports_every_split(toy):
    d = data.describe(toy)
    assert d["series"] == toy.N and d["hours"] == toy.T
    for k in toy.splits:
        assert k in d
    assert 0 < d["missing_frac"] < 1
