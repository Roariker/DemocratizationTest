"""Download, verify and reduce the raw sources to small tidy tables."""

from __future__ import annotations

import hashlib
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

from . import config as cfg

TIMEOUT = 120
# Eurostat uses two codes that differ from ISO 3166-1 alpha-2.
EUROSTAT_TO_ISO2 = {"EL": "GR", "UK": "GB"}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Stream ``url`` to ``dest``. A file failing its checksum is never left in place."""
    if dest.exists() and (expected_sha256 is None or sha256(dest) == expected_sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
    if expected_sha256 is not None and (actual := sha256(partial)) != expected_sha256:
        partial.unlink()
        raise ValueError(f"checksum mismatch for {url}: got {actual}")
    partial.replace(dest)
    return dest


def widen(rows: pd.DataFrame, metrics: dict[str, str], keys: list[str]) -> pd.DataFrame:
    """Turn long metric rows into one row per key with one renamed column per metric."""
    wide = rows.pivot(index=keys, columns="metric_id", values="value")
    wide = wide.rename(columns=metrics).rename_axis(columns=None).reset_index()
    if "human_only_pct" in wide:
        wide["beyond_pct"] = (100 - wide.pop("human_only_pct")).round(2)
    return wide


def reduce_index(csv_path: Path, chunksize: int = 1_000_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract country-month and country-month-topic tables from the 15M-row index file."""
    overall, topics = [], []
    columns = [
        "date_start", "geo_id", "geo_level", "category_name",
        "hierarchy_level", "metric_id", "value", "node_name",
    ]  # fmt: skip
    # Keep 'NA' (Namibia-style codes, topic names) as text; only an empty value is missing.
    reader = pd.read_csv(
        csv_path, usecols=columns, chunksize=chunksize,
        keep_default_na=False, na_values={"value": [""]},
    )  # fmt: skip
    for chunk in reader:
        country = chunk[chunk["geo_level"] == "country"]
        overall.append(
            country[
                (country["category_name"] == "overall")
                & country["metric_id"].isin(cfg.OVERALL_METRICS)
            ]
        )
        topics.append(
            country[
                (country["category_name"] == "request")
                & (country["hierarchy_level"] == 2)
                & country["metric_id"].isin(cfg.TOPIC_METRICS)
            ]
        )

    def tidy(parts: list[pd.DataFrame]) -> pd.DataFrame:
        frame = pd.concat(parts, ignore_index=True)
        frame["month"] = frame["date_start"].str[:7]
        return frame.rename(columns={"geo_id": "iso3", "node_name": "topic"})

    return (
        widen(tidy(overall), cfg.OVERALL_METRICS, ["month", "iso3"]),
        widen(tidy(topics), cfg.TOPIC_METRICS, ["month", "iso3", "topic"]),
    )


def world_bank_json(path: str, **params: str) -> list[dict]:
    response = requests.get(
        f"{cfg.WORLD_BANK_URL}/{path}",
        params={"format": "json", "per_page": "400", **params},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    header, rows = response.json()
    if header["pages"] != 1:
        raise ValueError(f"World Bank response for {path} was truncated")
    return rows


def parse_eurostat(text: str, series: str = cfg.EUROSTAT_SERIES) -> pd.Series:
    """Return {ISO2: rating} for one series of a Eurostat TSV, dropping flags such as 'b'."""
    ratings = {}
    for line in text.splitlines()[1:]:
        key, value = line.split("\t")[:2]
        prefix, geo = key.strip().rsplit(",", 1)
        number = value.strip().split(" ")[0]
        if prefix == series and number != ":":
            ratings[EUROSTAT_TO_ISO2.get(geo, geo)] = float(number)
    return pd.Series(ratings, name="job_satisfaction", dtype=float)


def build_covariates() -> pd.DataFrame:
    """One row per country: World Bank indicators plus Eurostat job satisfaction."""
    # Aggregates such as 'World' or 'Euro area' have region id 'NA'.
    meta = [c for c in world_bank_json("country") if c["region"]["id"] != "NA"]
    table = pd.DataFrame(
        {
            "iso3": [c["id"] for c in meta],
            "iso2": [c["iso2Code"] for c in meta],
            "country": [c["name"] for c in meta],
            "region": [c["region"]["value"].strip() for c in meta],
            "income_group": [c["incomeLevel"]["value"] for c in meta],
        }
    ).set_index("iso3")
    for name, indicator in cfg.WORLD_BANK.items():
        rows = world_bank_json(f"country/all/indicator/{indicator}", mrnev="1")
        recent = {
            r["countryiso3code"]: r["value"]
            for r in rows
            if int(r["date"]) >= cfg.OLDEST_COVARIATE_YEAR
        }
        table[name] = table.index.map(recent).astype(float)
    response = requests.get(cfg.EUROSTAT_URL, timeout=TIMEOUT)
    response.raise_for_status()
    table["job_satisfaction"] = table["iso2"].map(parse_eurostat(response.text))
    return table.sort_index().reset_index()


def build_borders(raw_geojson: Path) -> gpd.GeoDataFrame:
    """Keep only what the maps need. ISO_A3_EH fixes the missing codes for France and Norway."""
    world = gpd.read_file(raw_geojson)[["ISO_A3_EH", "NAME", "geometry"]]
    world = world.rename(columns={"ISO_A3_EH": "iso3", "NAME": "name"})
    # Natural Earth gives Kosovo no ISO code; XKX is the World Bank's (and the index's) code.
    world.loc[world["name"] == "Kosovo", "iso3"] = "XKX"
    world = world[world["name"] != "Antarctica"].copy()
    world["geometry"] = world.geometry.simplify(0.05, preserve_topology=True)
    return world.reset_index(drop=True)


def fetch(index_csv: Path | None = None) -> None:
    """Rebuild everything in data/processed. Needs about 2 GB of disk."""
    cfg.PROCESSED.mkdir(parents=True, exist_ok=True)
    if index_csv is None:
        index_csv = download(cfg.AEI_URL, cfg.RAW / "claude_ai.csv", cfg.AEI_SHA256)
    elif sha256(index_csv) != cfg.AEI_SHA256:
        raise ValueError(f"{index_csv} is not the pinned Economic Index file")
    country_month, country_topic = reduce_index(index_csv)
    country_month.to_csv(cfg.PROCESSED / "country_month.csv", index=False, lineterminator="\n")
    late = country_topic[country_topic["month"].isin(cfg.LATE)]
    late.to_csv(cfg.PROCESSED / "country_topic_late.csv", index=False, lineterminator="\n")

    build_covariates().to_csv(cfg.PROCESSED / "covariates.csv", index=False, lineterminator="\n")

    borders = build_borders(download(cfg.BORDERS_URL, cfg.RAW / "borders_50m.geojson"))
    target = cfg.PROCESSED / "borders.geojson"
    borders.to_file(target, driver="GeoJSON", COORDINATE_PRECISION=3)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    """Read the committed processed tables."""
    read = {"keep_default_na": False, "na_values": [""]}  # Namibia's ISO2 code is 'NA'
    return (
        pd.read_csv(cfg.PROCESSED / "country_month.csv", **read),
        pd.read_csv(cfg.PROCESSED / "country_topic_late.csv", **read),
        pd.read_csv(cfg.PROCESSED / "covariates.csv", **read).set_index("iso3"),
        gpd.read_file(cfg.PROCESSED / "borders.geojson"),
    )
