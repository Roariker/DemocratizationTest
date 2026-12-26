import numpy as np
import pandas as pd
import pytest

from beyondmap import config as cfg
from beyondmap import data


def test_parse_eurostat_drops_flags_missing_and_other_series():
    text = (
        "freq,isced11,statinfo,age,sex,unit,geo\\TIME_PERIOD\t2023 \n"
        "A,TOTAL,AVG,Y_GE16,T,RTG,EL\t6.9 b\n"
        "A,TOTAL,AVG,Y_GE16,T,RTG,FR\t: u\n"
        "A,TOTAL,AVG,Y_GE16,F,RTG,DE\t7.0 \n"
    )
    assert data.parse_eurostat(text).to_dict() == {"GR": 6.9}


def test_reduce_index_keeps_only_country_rows_and_inverts_human_only(tmp_path):
    row = ["2026-05-01", "2026-06-01", "NAM", "country", "overall", 0]
    rows = [
        [*row, "human_only_ability_pct", 90.0, "Overall", ""],
        [*row, "artifact_app_or_website_pct", np.nan, "Overall", ""],
        [*row, "multitasking_pct", 5.0, "Overall", ""],
        ["2026-05-01", "2026-06-01", "GLOBAL", "global", "overall", 0,
         "human_only_ability_pct", 50.0, "Overall", ""],
        ["2026-05-01", "2026-06-01", "NAM", "country", "request", 2, "pct", 12.0, "NA", "x"],
        ["2026-05-01", "2026-06-01", "NAM", "country", "request", 1, "pct", 3.0, "Minor", "y"],
    ]  # fmt: skip
    columns = [
        "date_start", "date_end", "geo_id", "geo_level", "category_name", "hierarchy_level",
        "metric_id", "value", "node_name", "node_external_id",
    ]  # fmt: skip
    path = tmp_path / "index.csv"
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)

    overall, topics = data.reduce_index(path, chunksize=2)

    assert overall["iso3"].tolist() == ["NAM"]
    assert overall["beyond_pct"].tolist() == [10.0]
    assert overall["app_pct"].isna().all()
    assert "multitasking_pct" not in overall
    assert topics[["topic", "topic_pct"]].values.tolist() == [["NA", 12.0]]


def test_download_rejects_a_bad_checksum(tmp_path, monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, _):
            yield b"tampered"

    monkeypatch.setattr(data.requests, "get", lambda *_, **__: Response())
    with pytest.raises(ValueError, match="checksum mismatch"):
        data.download("https://example.test/x", tmp_path / "x.csv", "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_committed_tables_are_complete():
    panel, topics, covariates, borders = data.load()
    assert not panel.duplicated(["month", "iso3"]).any()
    assert panel["month"].nunique() == 31
    assert panel["beyond_pct"].between(0, 100).all()
    assert set(topics["month"]) == set(cfg.LATE)
    # The World Bank publishes no separate data for Taiwan; everything else must match.
    assert set(panel["iso3"]) - set(covariates.index) == {"TWN"}
    assert set(panel["iso3"]) <= set(borders["iso3"])
    assert covariates.loc["NAM", "iso2"] == "NA"
