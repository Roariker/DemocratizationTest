import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, box

from beyondmap import spatial


def test_neighbours_work_across_the_180th_meridian_and_use_the_largest_polygon():
    borders = gpd.GeoDataFrame(
        {"iso3": ["FJI", "WSM", "FRA", "-99"]},
        geometry=[
            box(177, -19, 179, -17),
            box(-173, -15, -171, -13),
            MultiPolygon([box(-1, 44, 6, 49), box(-54, 3, -52, 5)]),  # with French Guiana
            box(0, 0, 1, 1),
        ],
        crs="EPSG:4326",
    )
    points = spatial.country_points(borders)
    assert list(points.index) == ["FJI", "WSM", "FRA"]
    assert np.degrees(np.arcsin(points.loc["FRA", "z"])) == pytest.approx(46.5, abs=0.5)
    weights = spatial.knn_weights(points, points.index, k=1)
    assert weights.neighbors[0] == [1]


@pytest.fixture
def grid():
    lon, lat = np.meshgrid(np.radians(np.arange(0, 50, 5)), np.radians(np.arange(-25, 25, 5)))
    lon, lat = lon.ravel(), lat.ravel()
    names = [f"C{i:03d}" for i in range(len(lon))]
    xyz = {"x": np.cos(lat) * np.cos(lon), "y": np.cos(lat) * np.sin(lon), "z": np.sin(lat)}
    return pd.DataFrame(xyz, index=names), pd.Series(lon, index=names)


def test_moran_finds_a_gradient_but_not_noise(grid):
    points, lon = grid
    assert spatial.global_moran(lon, points)["I"] > 0.8
    shuffled = pd.Series(np.random.default_rng(1).permutation(lon), index=lon.index)
    assert spatial.global_moran(shuffled, points)["p"] > 0.05


def test_benjamini_hochberg_known_case():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    assert spatial.benjamini_hochberg(p).tolist() == [True, False, False, False]
    assert not spatial.benjamini_hochberg(np.array([0.2, 0.9])).any()
