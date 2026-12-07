"""Shared feature engineering transformations for Anti-Spoofing ML.

These deterministic functions are the single source of truth for feature computation
across offline training, unit tests, and online ECS Fargate inference to prevent
training-serving skew.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: Optional[float],
    lon1: Optional[float],
    lat2: Optional[float],
    lon2: Optional[float],
) -> float:
    """Calculate great-circle distance in kilometers between two WGS84 coordinates.

    Returns -1.0 when any coordinate is missing so downstream tree models can
    distinguish missing GPS from 0 km distance.
    """
    if lat1 is None or lon1 is None or lat2 is None or lon2 is None:
        return -1.0
    if any(math.isnan(v) for v in (lat1, lon1, lat2, lon2)):
        return -1.0

    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def compute_velocity_kmh(
    distance_km: float,
    delta_seconds: Optional[float],
    min_delta_seconds: float = 1.0,
) -> float:
    """Compute travel velocity in km/h from previous check-in.

    Returns -1.0 if there is no prior event or coordinates are missing.
    """
    if distance_km < 0.0 or delta_seconds is None or math.isnan(delta_seconds):
        return -1.0
    effective_seconds = max(delta_seconds, min_delta_seconds)
    return distance_km / (effective_seconds / 3600.0)


def compute_gps_ip_mismatch_ratio(
    gps_ip_distance_km: float,
    ip_accuracy_km: float,
) -> float:
    """Normalize GPS-to-IP distance by expected IP geolocation uncertainty.

    This feature is critical for reducing False Positives on 4G/5G mobile carrier IPs
    where ip_accuracy_km can legitimately be 100-250 km.
    """
    if gps_ip_distance_km < 0.0:
        return -1.0
    return gps_ip_distance_km / max(ip_accuracy_km, 1.0)


def expected_utc_offset_from_lon(lon: Optional[float]) -> Optional[int]:
    """Approximate expected solar/standard UTC offset from longitude."""
    if lon is None or math.isnan(lon):
        return None
    return int(round(lon / 15.0))


def compute_timezone_mismatch_hours(
    client_timezone_offset: int,
    gps_lon: Optional[float],
    ip_lon: float,
) -> float:
    """Absolute difference in hours between reported client timezone and location longitude."""
    ref_lon = gps_lon if (gps_lon is not None and not math.isnan(gps_lon)) else ip_lon
    expected_offset = expected_utc_offset_from_lon(ref_lon)
    if expected_offset is None:
        return 0.0
    return float(abs(client_timezone_offset - expected_offset))


def compute_coord_jitter_std(coords: Sequence[tuple[float, float]]) -> float:
    """Compute spatial standard deviation (degrees) over recent GPS points.

    Legitimate stationary users still exhibit natural GPS micro-jitter (~3-15m,
    ~3e-5 to 1.5e-4 deg). Mock/fake GPS apps often emit bit-identical coordinates
    (std == 0.0).
    """
    valid = [
        (lat, lon)
        for lat, lon in coords
        if lat is not None and lon is not None and not math.isnan(lat) and not math.isnan(lon)
    ]
    if len(valid) < 2:
        return -1.0

    mean_lat = sum(p[0] for p in valid) / len(valid)
    mean_lon = sum(p[1] for p in valid) / len(valid)
    var_lat = sum((p[0] - mean_lat) ** 2 for p in valid) / len(valid)
    var_lon = sum((p[1] - mean_lon) ** 2 for p in valid) / len(valid)
    return math.sqrt(var_lat + var_lon)
