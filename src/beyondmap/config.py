"""Pinned sources, analysis windows and paths. Every analytical choice lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# --- Anthropic Economic Index (CC-BY), pinned to one dataset commit -------------------------
AEI_COMMIT = "f2c8dc763ffb71835f6d1a05b76cd4e67351c2a9"
AEI_URL = (
    "https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/"
    f"{AEI_COMMIT}/v1.0/claude_ai.csv"
)
AEI_SHA256 = "ed3f25026ca2d7664eb33d19bfb4e2385cb35cdb93e71da417ab48981eaa3e2f"

# --- Natural Earth borders (public domain), pinned to a release tag -------------------------
BORDERS_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/"
    "geojson/ne_50m_admin_0_countries.geojson"
)

# --- World Bank indicators (CC-BY 4.0): most recent non-empty value -------------------------
WORLD_BANK_URL = "https://api.worldbank.org/v2"
WORLD_BANK = {"gdp_pc_ppp": "NY.GDP.PCAP.PP.CD"}
OLDEST_COVARIATE_YEAR = 2018

# --- Eurostat job satisfaction, 0-10 mean rating, adults 16+, 2023 --------------------------
EUROSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/ilc_pw15?format=TSV"
EUROSTAT_SERIES = "A,TOTAL,AVG,Y_GE16,T,RTG"

# --- Metrics kept from the Economic Index ---------------------------------------------------
OVERALL_METRICS = {
    "human_only_ability_pct": "human_only_pct",
    "artifact_app_or_website_pct": "app_pct",
    "usage_per_capita_index": "usage_index",
}
TOPIC_METRICS = {"pct": "topic_pct", "human_only_ability_pct": "human_only_pct"}

# Same calendar months in both windows, so school terms and holidays cannot drive the contrast.
EARLY = [f"2024-{m:02d}" for m in range(5, 11)]
LATE = [f"2026-{m:02d}" for m in range(5, 11)]

REFERENCE = "USA"
NEIGHBORS = 5
PERMUTATIONS = 9999
BOOTSTRAPS = 2000
SEED = 20261226
