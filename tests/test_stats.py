import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from beyondmap import stats


@pytest.fixture
def noise():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "z"])


def test_spearman_matches_scipy_and_ignores_missing(noise):
    x, y = noise["a"], noise["a"] + noise["b"]
    x.iloc[0] = np.nan
    got = stats.spearman(x, y, bootstraps=200)
    assert got["rho"] == pytest.approx(spearmanr(x[1:], y[1:]).statistic)
    assert got["low"] < got["rho"] < got["high"]
    assert got["n"] == 299


def test_partial_correlation_removes_a_common_cause(noise):
    x, y = noise["z"] + 0.3 * noise["a"], noise["z"] + 0.3 * noise["b"]
    assert stats.spearman(x, y, bootstraps=0)["rho"] > 0.8
    assert abs(stats.spearman(x, y, noise["z"], bootstraps=0)["rho"]) < 0.15


def test_window_mean_requires_every_month():
    panel = pd.DataFrame(
        {"month": ["m1", "m2", "m1"], "iso3": ["AAA", "AAA", "BBB"], "v": [1.0, 3.0, 9.0]}
    )
    assert stats.window_mean(panel, "v", ["m1", "m2"]).to_dict() == {"AAA": 2.0}
    assert stats.window_mean(panel, "v", ["m1", "m2", "m3"]).empty


def topics(rows):
    return pd.DataFrame(rows, columns=["iso3", "topic", "topic_pct", "beyond_pct"])


def test_decomposition_is_exact_and_attributes_pure_cases():
    table = topics(
        [
            ["USA", "code", 50, 20], ["USA", "chat", 50, 0],
            ["MIX", "code", 100, 20], ["MIX", "chat", 0, 0],
            ["WIN", "code", 50, 40], ["WIN", "chat", 50, 0],
        ]
    )  # fmt: skip
    got = stats.decompose_gap(table)
    assert (got["mix"] + got["within"]).to_numpy() == pytest.approx(got["gap"].to_numpy())
    assert got.loc["MIX", ["mix", "within"]].tolist() == [10, 0]
    assert got.loc["WIN", ["mix", "within"]].tolist() == [0, 10]
