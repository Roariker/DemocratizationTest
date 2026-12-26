"""The committed results must follow from the committed data, and the README from the results."""

import json

import numpy as np
import pytest

from beyondmap import config as cfg
from beyondmap import data, spatial, stats


@pytest.fixture(scope="module")
def summary():
    return json.loads((cfg.RESULTS / "summary.json").read_text(encoding="utf-8"))


def test_headline_numbers_reproduce(summary):
    panel, topics, covariates, borders = data.load()
    gdp = np.log(covariates["gdp_pc_ppp"])
    for name, months in (("early", cfg.EARLY), ("late", cfg.LATE)):
        share = stats.window_mean(panel, "beyond_pct", months)
        rho = stats.spearman(share, gdp, bootstraps=0)["rho"]
        assert rho == pytest.approx(summary["income_link"][name]["rho"], abs=1e-3)
        moran = spatial.global_moran(share, spatial.country_points(borders))["I"]
        assert moran == pytest.approx(summary["moran"][name]["I"], abs=1e-3)


def test_readme_quotes_the_computed_numbers(summary):
    readme = (cfg.ROOT / "README.md").read_text(encoding="utf-8")
    apps, moran, jobs = summary["apps"], summary["moran"], summary["job_satisfaction"]
    correlations = [
        summary["income_link"]["early"], summary["income_link"]["late"],
        apps["beyond_vs_income_given_apps"], apps["earlier_apps_vs_later_rise"],
        apps["earlier_apps_vs_later_rise_given_income"],
        summary["robustness"]["without_software_topic"],
        summary["robustness"]["high_income_only"], summary["robustness"]["not_high_income"],
        jobs["beyond"], jobs["beyond_given_income"],
        summary["access"]["usage_vs_income_early"], summary["access"]["usage_vs_income_late"],
    ]  # fmt: skip
    expected = [f"{c['rho']:+.2f}".replace("-", "−") for c in correlations]
    expected += [f"{moran[k]['I']:.2f}" for k in moran]
    expected += [f"{v:.1f}%" for v in summary["median_beyond_pct"].values()]
    expected += [f"{100 * summary['decomposition_vs_usa']['within_share']:.0f}%"]
    assert [number for number in expected if number not in readme] == []
