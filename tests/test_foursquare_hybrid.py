"""Unit tests for the Foursquare NYC Hybrid Bronze builder."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from anti_spoofing.foursquare_hybrid import build_hybrid_bronze_from_foursquare, load_foursquare_nyc
from anti_spoofing.schema import SpoofingType


def _make_sample_foursquare_df(n_rows: int = 400) -> pd.DataFrame:
    base = datetime(2012, 4, 3, 18, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(n_rows):
        rows.append(
            {
                "userId": 100 + (i % 20),
                "latitude": 40.7128 + (i % 10) * 0.005,
                "longitude": -74.0060 + (i % 10) * 0.004,
                "timezoneOffset": -240,
                "utcTimestamp": (base + timedelta(minutes=30 * i)).strftime("%a %b %d %H:%M:%S +0000 %Y"),
            }
        )
    return pd.DataFrame(rows)


def test_load_foursquare_nyc_parses_timestamp_and_timezone(tmp_path) -> None:
    csv_path = tmp_path / "dataset_TSMC2014_NYC.csv"
    _make_sample_foursquare_df(50).to_csv(csv_path, index=False)

    loaded = load_foursquare_nyc(csv_path)
    assert len(loaded) == 50
    assert (loaded["timezone_offset_hr"] == -4).all()
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])


def test_load_foursquare_nyc_rejects_missing_columns(tmp_path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"userId": [1], "latitude": [40.7]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required Foursquare NYC columns"):
        load_foursquare_nyc(bad_csv)


def test_build_hybrid_bronze_preserves_contract_and_injects_scenarios(tmp_path) -> None:
    csv_path = tmp_path / "dataset_TSMC2014_NYC.csv"
    _make_sample_foursquare_df(600).to_csv(csv_path, index=False)
    raw = load_foursquare_nyc(csv_path)

    bronze = build_hybrid_bronze_from_foursquare(raw, spoofing_rate=0.08, seed=123)
    assert len(bronze) > 600  # Includes intentional duplicates for Bronze -> Silver dedup
    assert bronze["gps_lat"].isna().sum() > 0

    observed = set(bronze["spoofing_type"].unique())
    for st in SpoofingType:
        assert st.value in observed
