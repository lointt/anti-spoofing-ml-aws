"""Unit tests for canonical schema, feature math parity, and Bronze data generator."""

from __future__ import annotations

import math

import pytest

from anti_spoofing.data_generator import generate_events
from anti_spoofing.features import (
    compute_coord_jitter_std,
    compute_gps_ip_mismatch_ratio,
    compute_timezone_mismatch_hours,
    compute_velocity_kmh,
    haversine_km,
)
from anti_spoofing.schema import METADATA_ONLY_COLUMNS, MODEL_FEATURES, SpoofingType, hash_pii


def test_metadata_excluded_from_model_features() -> None:
    """Prevent target/metadata leakage into model features."""
    overlap = set(MODEL_FEATURES).intersection(METADATA_ONLY_COLUMNS)
    assert overlap == set(), f"Leakage detected: {overlap}"


def test_haversine_nyc_to_philly() -> None:
    """Newark NJ to Philadelphia PA is ~120-130 km."""
    dist = haversine_km(40.7357, -74.1724, 39.9526, -75.1652)
    assert 115.0 < dist < 130.0


def test_haversine_handles_missing_gps() -> None:
    assert haversine_km(None, -74.17, 40.73, -74.17) == -1.0
    assert haversine_km(float("nan"), -74.17, 40.73, -74.17) == -1.0


def test_velocity_calculation() -> None:
    # 100 km in 30 minutes = 200 km/h
    assert math.isclose(compute_velocity_kmh(100.0, 1800.0), 200.0, rel_tol=1e-6)
    # Missing prior event returns sentinel -1.0
    assert compute_velocity_kmh(100.0, None) == -1.0
    assert compute_velocity_kmh(-1.0, 600.0) == -1.0


def test_gps_ip_mismatch_ratio_normalizes_mobile_carrier() -> None:
    # Legit mobile user: 150 km GPS-IP offset with 200 km IP accuracy -> ratio 0.75
    legit_ratio = compute_gps_ip_mismatch_ratio(150.0, 200.0)
    # Spoofer: 150 km GPS-IP offset with 10 km residential IP accuracy -> ratio 15.0
    spoof_ratio = compute_gps_ip_mismatch_ratio(150.0, 10.0)
    assert legit_ratio < 1.0
    assert spoof_ratio == pytest.approx(15.0)


def test_coord_jitter_distinguishes_frozen_vs_natural_stationary() -> None:
    frozen = [(40.7357, -74.1724)] * 5
    natural = [
        (40.73570, -74.17240),
        (40.73578, -74.17235),
        (40.73564, -74.17246),
        (40.73572, -74.17239),
        (40.73568, -74.17242),
    ]
    assert compute_coord_jitter_std(frozen) == 0.0
    assert compute_coord_jitter_std(natural) > 0.0


def test_timezone_mismatch() -> None:
    # New York lon ~ -74 -> expected UTC-5
    assert compute_timezone_mismatch_hours(-5, -74.17, -74.17) == 0.0
    # Client reports UTC+7 while GPS claims New York -> 12h mismatch
    assert compute_timezone_mismatch_hours(7, -74.17, -74.17) == 12.0


def test_pii_hashing_deterministic() -> None:
    h1 = hash_pii("user_123")
    h2 = hash_pii("user_123")
    assert h1 == h2
    assert "user_123" not in h1


def test_data_generator_produces_imbalanced_scenarios_and_hard_negatives() -> None:
    df = generate_events(n_users=100, events_per_user=15, spoofing_rate=0.05, seed=7)
    assert len(df) > 1500  # Includes ~1% intentional duplicates for Bronze -> Silver dedup
    assert 0.01 < df["is_spoofing"].mean() < 0.12

    # Ensure missing GPS values are realistically present
    assert df["gps_lat"].isna().sum() > 0

    # Ensure legitimate VPN hard negatives exist (vpn_proxy with is_spoofing == 0)
    legit_vpn = df[(df["ip_type"] == "vpn_proxy") & (df["is_spoofing"] == 0)]
    assert len(legit_vpn) > 0

    # Ensure all 4 spoofing types are represented
    observed_types = set(df["spoofing_type"].unique())
    for st in SpoofingType:
        assert st.value in observed_types
