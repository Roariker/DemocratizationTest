"""Spatial autocorrelation: do neighbouring countries look alike, beyond what income predicts?"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN

from . import config as cfg

LISA_LABELS = {1: "High, neighbours high", 2: "Low, neighbours high",
               3: "Low, neighbours low", 4: "High, neighbours low"}  # fmt: skip


def country_points(borders: gpd.GeoDataFrame) -> pd.DataFrame:
    """Unit-sphere x, y, z for a point inside each country's largest polygon.

    Straight-line distance on the unit sphere ranks pairs exactly as great-circle distance does,
    so nearest neighbours are right near the poles and across the 180th meridian.
    """
    pieces = borders[borders["iso3"].str.fullmatch("[A-Z]{3}")].explode(index_parts=False)
    area = pieces.to_crs("ESRI:54034").area  # equal-area projection
    largest = pieces.loc[(area.groupby(pieces["iso3"].to_numpy()).rank(ascending=False) == 1)]
    point = largest.representative_point()
    lon, lat = np.radians(point.x), np.radians(point.y)
    xyz = {"x": np.cos(lat) * np.cos(lon), "y": np.cos(lat) * np.sin(lon), "z": np.sin(lat)}
    return pd.DataFrame(xyz).set_index(largest["iso3"].to_numpy())


def knn_weights(points: pd.DataFrame, countries: pd.Index, k: int = cfg.NEIGHBORS) -> KNN:
    """Row-standardised weights on the k nearest *published* countries.

    Border contiguity would leave islands with no neighbours at all.
    """
    weights = KNN.from_array(points.loc[countries].to_numpy(), k=k, silence_warnings=True)
    weights.transform = "r"
    return weights


def global_moran(values: pd.Series, points: pd.DataFrame, k: int = cfg.NEIGHBORS) -> dict:
    values = values.dropna()
    np.random.seed(cfg.SEED)
    moran = Moran(
        values.to_numpy(), knn_weights(points, values.index, k), permutations=cfg.PERMUTATIONS
    )
    return {"I": moran.I, "expected": moran.EI, "p": moran.p_sim, "n": len(values), "k": k}


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Which tests stay significant with the false discovery rate held at ``alpha``."""
    order = np.argsort(p)
    passed = p[order] <= alpha * np.arange(1, len(p) + 1) / len(p)
    keep = np.zeros(len(p), dtype=bool)
    if passed.any():
        keep[order[: np.flatnonzero(passed).max() + 1]] = True
    return keep


def local_clusters(values: pd.Series, points: pd.DataFrame) -> pd.DataFrame:
    """Local Moran's I with a false-discovery-rate correction across countries."""
    values = values.dropna()
    lisa = Moran_Local(
        values.to_numpy(), knn_weights(points, values.index),
        permutations=cfg.PERMUTATIONS, seed=cfg.SEED,
    )  # fmt: skip
    keep = benjamini_hochberg(lisa.p_sim)
    label = pd.Series(lisa.q, index=values.index).map(LISA_LABELS).where(keep, "Not significant")
    return pd.DataFrame({"value": values, "local_I": lisa.Is, "p": lisa.p_sim, "cluster": label})
