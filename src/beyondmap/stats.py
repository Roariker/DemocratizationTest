"""Rank correlations, bootstrap intervals, regressions and the topic decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

from . import config as cfg


def _rank_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray | None = None) -> float:
    rx, ry = rankdata(x), rankdata(y)
    if control is not None:
        design = np.column_stack([np.ones(len(x)), rankdata(control)])
        rx = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
        ry = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman(
    x: pd.Series, y: pd.Series, control: pd.Series | None = None, bootstraps: int = cfg.BOOTSTRAPS
) -> dict[str, float]:
    """Spearman correlation (partial, if ``control`` is given) with a 95% bootstrap interval.

    Countries are resampled with replacement and re-ranked in every draw.
    """
    parts = [x.rename("x"), y.rename("y")]
    if control is not None:
        parts.append(control.rename("z"))
    values = pd.concat(parts, axis=1).dropna().to_numpy(float)
    rng = np.random.default_rng(cfg.SEED)
    draws = [
        _rank_corr(*values[rng.integers(0, len(values), len(values))].T) for _ in range(bootstraps)
    ]
    low, high = np.nanpercentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan)
    return {"rho": _rank_corr(*values.T), "low": low, "high": high, "n": len(values)}


def window_mean(panel: pd.DataFrame, column: str, months: list[str]) -> pd.Series:
    """Country averages over ``months``, only for countries published in every one of them."""
    wide = panel[panel["month"].isin(months)].pivot(index="iso3", columns="month", values=column)
    return wide.reindex(columns=months).dropna().mean(axis=1).rename(column)


def monthly_income_link(
    panel: pd.DataFrame, gdp: pd.Series, balanced: bool, column: str = "beyond_pct"
) -> pd.DataFrame:
    """Correlation between ``column`` and income, separately for each month."""
    wide = panel.pivot(index="iso3", columns="month", values=column)
    if balanced:
        wide = wide.dropna()
    rows = [{"month": month, **spearman(wide[month], gdp)} for month in wide.columns]
    return pd.DataFrame(rows).assign(
        measure=column, sample="balanced" if balanced else "all published"
    )


def fit(y: pd.Series, predictors: pd.DataFrame):
    """OLS on standardised predictors with heteroskedasticity-robust (HC3) errors."""
    frame = pd.concat([y.rename("y"), predictors], axis=1).dropna()
    x = frame[predictors.columns]
    return sm.OLS(frame["y"], sm.add_constant((x - x.mean()) / x.std())).fit(cov_type="HC3")


def decompose_gap(topics: pd.DataFrame, reference: str = cfg.REFERENCE) -> pd.DataFrame:
    """Split each country's gap with ``reference`` into topic mix and within-topic parts.

    Symmetric (Marshall-Edgeworth) shift-share: mix + within equals the gap exactly, computed
    on topics published for both countries with shares rescaled to sum to one.
    """
    mean = topics.dropna().groupby(["iso3", "topic"])[["topic_pct", "beyond_pct"]].mean()
    base = mean.loc[reference].add_suffix("_ref")
    rows = {}
    for iso3, own in mean.groupby(level="iso3"):
        if iso3 == reference:
            continue
        own = own.droplevel("iso3").add_suffix("_own")
        both = base.join(own, how="inner")
        w_ref = both["topic_pct_ref"] / both["topic_pct_ref"].sum()
        w_own = both["topic_pct_own"] / both["topic_pct_own"].sum()
        v_ref, v_own = both["beyond_pct_ref"], both["beyond_pct_own"]
        rows[iso3] = {
            "coverage_pct": both["topic_pct_own"].sum(),
            "gap": (w_own * v_own).sum() - (w_ref * v_ref).sum(),
            "mix": ((v_ref + v_own) / 2 * (w_own - w_ref)).sum(),
            "within": ((w_ref + w_own) / 2 * (v_own - v_ref)).sum(),
        }
    return pd.DataFrame(rows).T.rename_axis("iso3")
