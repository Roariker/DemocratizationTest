"""Run every number quoted in the README and write it to results/."""

from __future__ import annotations

import json
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd

from . import config as cfg
from . import data, spatial, stats

BEFORE_FLIP = [f"2025-{m:02d}" for m in range(4, 7)]
MIN_COVERAGE = 80  # percent of a country's usage that must be in published topics


@dataclass
class Analysis:
    panel: pd.DataFrame
    covariates: pd.DataFrame
    borders: gpd.GeoDataFrame
    countries: pd.DataFrame
    monthly: pd.DataFrame
    income_groups: pd.DataFrame
    summary: dict


def without_topic(topics: pd.DataFrame, topic: str) -> pd.Series:
    """Each country's beyond-human share recomputed with one topic removed."""
    rest = topics[topics["topic"] != topic].dropna()
    weighted = (rest["beyond_pct"] * rest["topic_pct"]).groupby(rest["iso3"]).sum()
    return weighted / rest.groupby("iso3")["topic_pct"].sum()


def by_income_third(panel: pd.DataFrame, gdp: pd.Series) -> pd.DataFrame:
    """Monthly means for thirds of a fixed set of countries, split by income."""
    complete = panel.pivot(index="iso3", columns="month", values="beyond_pct").dropna().index
    members = gdp.reindex(complete).dropna()
    third = pd.qcut(members, 3, labels=["Lower-income", "Middle", "Higher-income"])
    frame = panel[panel["iso3"].isin(members.index)]
    frame = frame.assign(income_third=frame["iso3"].map(third).astype(str))
    means = frame.groupby(["month", "income_third"])[["app_pct", "beyond_pct"]].mean()
    return means.reset_index()


def topic_links(topics: pd.DataFrame, gdp: pd.Series, min_countries: int = 60) -> pd.DataFrame:
    """Income correlation inside each request topic."""
    wide = topics.pivot_table(index="iso3", columns="topic", values="beyond_pct")
    rows = {
        topic: stats.spearman(wide[topic], gdp)
        for topic in wide
        if wide[topic].notna().sum() >= min_countries
    }
    return pd.DataFrame(rows).T.rename_axis("topic").sort_values("rho")


def run() -> Analysis:
    panel, topics, covariates, borders = data.load()
    gdp = np.log(covariates["gdp_pc_ppp"]).rename("log_gdp")
    early = stats.window_mean(panel, "beyond_pct", cfg.EARLY)
    late = stats.window_mean(panel, "beyond_pct", cfg.LATE)
    apps = stats.window_mean(panel, "app_pct", cfg.LATE)
    usage_early = stats.window_mean(panel, "usage_index", cfg.EARLY)
    usage_late = stats.window_mean(panel, "usage_index", cfg.LATE)
    apps_before = stats.window_mean(panel, "app_pct", BEFORE_FLIP)
    rise = late - stats.window_mean(panel, "beyond_pct", BEFORE_FLIP)
    points = spatial.country_points(borders)

    log_apps = np.log(apps).rename("log_app_share")
    income_only = stats.fit(late, gdp.to_frame())
    with_apps = stats.fit(late, pd.concat([gdp, log_apps], axis=1))
    income_clusters = spatial.local_clusters(income_only.resid, points)
    raw_clusters = spatial.local_clusters(late, points)

    gap = stats.decompose_gap(topics)
    gap = gap[gap["coverage_pct"] >= MIN_COVERAGE]
    links = topic_links(topics, gdp)
    satisfaction = covariates["job_satisfaction"]
    region = covariates["region"]
    high = covariates.index[covariates["income_group"] == "High income"]
    both = early.index.intersection(late.index)

    monthly = pd.concat(
        [
            stats.monthly_income_link(panel, gdp, balanced, column)
            for column in ("beyond_pct", "usage_index")
            for balanced in (True, False)
        ]
    )
    countries = pd.concat(
        [
            covariates[["country", "region", "income_group", "gdp_pc_ppp", "job_satisfaction"]],
            early.rename("beyond_2024"), late.rename("beyond_2026"), apps.rename("app_2026"),
            usage_early.rename("usage_index_2024"), usage_late.rename("usage_index_2026"),
            gap[["gap", "mix", "within"]].add_prefix("vs_usa_"),
            raw_clusters["cluster"], income_clusters["cluster"].rename("cluster_given_income"),
        ],
        axis=1,
    ).rename_axis("iso3")  # fmt: skip
    countries = countries[countries["beyond_2026"].notna() | countries["beyond_2024"].notna()]

    summary = {
        "windows": {"early": cfg.EARLY, "late": cfg.LATE},
        "median_beyond_pct": {"early": early.median(), "late": late.median()},
        "income_link": {
            "early": stats.spearman(early, gdp),
            "late": stats.spearman(late, gdp),
            "early_same_countries": stats.spearman(early[both], gdp),
            "late_same_countries": stats.spearman(late[both], gdp),
        },
        "access": {
            "usage_vs_income_early": stats.spearman(usage_early, gdp),
            "usage_vs_income_late": stats.spearman(usage_late, gdp),
            "usage_vs_income_late_same_countries": stats.spearman(
                usage_late[usage_late.index.intersection(usage_early.index)], gdp
            ),
        },
        "apps": {
            "apps_vs_income": stats.spearman(apps, gdp),
            "beyond_vs_income_given_apps": stats.spearman(late, gdp, apps),
            "beyond_vs_apps_given_income": stats.spearman(late, apps, gdp),
            "apps_vs_income_before_flip": stats.spearman(apps_before, gdp),
            "earlier_apps_vs_later_rise": stats.spearman(apps_before, rise),
            "earlier_apps_vs_later_rise_given_income": stats.spearman(apps_before, rise, gdp),
        },
        "regression": {
            "r2_income": income_only.rsquared,
            "r2_income_apps": with_apps.rsquared,
            "coefficients": with_apps.params.to_dict(),
            "p_values": with_apps.pvalues.to_dict(),
        },
        "decomposition_vs_usa": {
            "countries": len(gap),
            **gap[["gap", "mix", "within"]].mean().to_dict(),
            "within_share": gap["within"].mean() / gap["gap"].mean(),
        },
        "moran": {
            "early": spatial.global_moran(early, points),
            "late": spatial.global_moran(late, points),
            "late_given_income": spatial.global_moran(income_only.resid, points),
            "late_given_income_apps": spatial.global_moran(with_apps.resid, points),
        },
        "clusters": {
            name: {
                label: sorted(rows.index)
                for label, rows in table.groupby("cluster")
                if label != "Not significant"
            }
            for name, table in (("raw", raw_clusters), ("given_income", income_clusters))
        },
        "robustness": {
            "odd_even_reliability_early": odd_even(panel, cfg.EARLY),
            "odd_even_reliability_late": odd_even(panel, cfg.LATE),
            "without_software_topic": stats.spearman(
                without_topic(topics, "Software Development"), gdp
            ),
            "high_income_only": stats.spearman(late[late.index.isin(high)], gdp),
            "not_high_income": stats.spearman(late[~late.index.isin(high)], gdp),
            "drop_one_region": {
                name: stats.spearman(late[late.index.map(region) != name], gdp)
                for name in sorted(region.unique())
            },
            "moran_late_by_neighbours": {
                k: spatial.global_moran(late, points, k) for k in (4, 8)
            },
            "topics_negative": int((links["rho"] < 0).sum()),
            "topics_tested": len(links),
        },
        "job_satisfaction": {
            "beyond": stats.spearman(late, satisfaction),
            "beyond_given_income": stats.spearman(late, satisfaction, gdp),
            "income": stats.spearman(gdp, satisfaction),
        },
    }  # fmt: skip
    return Analysis(
        panel, covariates, borders, countries, monthly, by_income_third(panel, gdp), summary
    )


def odd_even(panel: pd.DataFrame, months: list[str]) -> dict[str, float]:
    """Do alternate months rank countries the same way? A direct check on sampling noise."""
    halves = [stats.window_mean(panel, "beyond_pct", months[i::2]) for i in (0, 1)]
    return stats.spearman(*halves)


def rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {str(k): rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, float | np.floating) else value


def save(result: Analysis) -> None:
    cfg.RESULTS.mkdir(exist_ok=True)
    options = {"float_format": "%.4f", "lineterminator": "\n"}
    result.countries.to_csv(cfg.RESULTS / "countries.csv", **options)
    result.monthly.to_csv(cfg.RESULTS / "monthly_income_link.csv", index=False, **options)
    result.income_groups.to_csv(cfg.RESULTS / "income_thirds.csv", index=False, **options)
    text = json.dumps(rounded(result.summary), indent=2)
    (cfg.RESULTS / "summary.json").write_text(text + "\n", encoding="utf-8", newline="\n")
