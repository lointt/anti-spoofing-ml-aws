"""Realistic Geolocation Anti-Spoofing Event Generator (Bronze Layer).

Generates imbalanced geolocation check-in traffic (~4% spoofing) modeled after
compliance-grade geolocation systems (e.g., US state-regulated iGaming/Fintech):

Legitimate traffic includes Hard Negatives to prevent trivial rule-based shortcuts:
  1. Mobile carrier IP offset (100-250 km GPS-IP offset with large ip_accuracy_km)
  2. Legitimate air travel (500-850 km/h between major hubs)
  3. Stationary indoor users (natural GPS micro-jitter ~3-15m)
  4. Legitimate corporate/personal VPN users (vpn_proxy IP with consistent GPS & TZ)

Spoofing scenarios (label = 1, spoofing_type stored strictly as evaluation metadata):
  1. impossible_travel: >1,200 km/h jumps between consecutive check-ins
  2. gps_ip_mismatch: GPS in legal US state, IP far outside expected ip_accuracy_km
  3. border_hopping: Subtle 15-35 km spoof across state border (low GPS jitter / emulator / TZ signals)
  4. device_farm_frozen_gps: Multiple accounts sharing 1 device_id with bit-identical frozen GPS
"""

from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from anti_spoofing.schema import IPType, OSType, SpoofingType, hash_pii


@dataclass(frozen=True)
class CityHub:
    name: str
    lat: float
    lon: float
    tz_offset: int
    near_border: bool = False


US_HUBS: list[CityHub] = [
    CityHub("Newark_NJ", 40.7357, -74.1724, -5, near_border=True),
    CityHub("JerseyCity_NJ", 40.7178, -74.0431, -5, near_border=True),
    CityHub("Philadelphia_PA", 39.9526, -75.1652, -5, near_border=True),
    CityHub("LasVegas_NV", 36.1699, -115.1398, -8, near_border=False),
    CityHub("Chicago_IL", 41.8781, -87.6298, -6, near_border=False),
    CityHub("Denver_CO", 39.7392, -104.9903, -7, near_border=False),
]

OUT_OF_REGION_IPS: list[tuple[float, float, int]] = [
    (10.8231, 106.6297, 7),   # Ho Chi Minh City
    (51.5074, -0.1278, 0),    # London
    (25.7617, -80.1918, -5),  # Miami (non-regulated state example)
    (34.0522, -118.2437, -8), # Los Angeles
]


def generate_events(
    n_users: int = 500,
    events_per_user: int = 20,
    spoofing_rate: float = 0.04,
    missing_gps_rate: float = 0.05,
    duplicate_rate: float = 0.01,
    seed: int = 42,
    start_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """Generate realistic Bronze-layer geolocation events with hard negatives & spoofing."""
    rng = np.random.default_rng(seed)
    base_time = start_date or datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    records: list[dict] = []

    # Shared device pool for device farm spoofing
    farm_devices = [hash_pii(f"farm_device_{i}") for i in range(max(3, n_users // 50))]

    for u_idx in range(n_users):
        user_hash = hash_pii(f"user_{u_idx}")
        device_hash = hash_pii(f"device_{u_idx}")
        os_type = rng.choice([OSType.IOS.value, OSType.ANDROID.value, OSType.WEB.value], p=[0.48, 0.42, 0.10])
        home_hub = US_HUBS[int(rng.integers(0, len(US_HUBS)))]

        # Base home coordinate for this user
        cur_lat = home_hub.lat + float(rng.normal(0, 0.05))
        cur_lon = home_hub.lon + float(rng.normal(0, 0.05))
        cur_tz = home_hub.tz_offset
        cur_time = base_time + timedelta(minutes=int(rng.integers(0, 60 * 24 * 3)))

        # Decide if this user is a legitimate corporate VPN user (~6%)
        is_legit_vpn_user = bool(rng.random() < 0.06)

        for e_idx in range(events_per_user):
            # Advance time realistically (10 min to 18 hours)
            delta_min = int(rng.integers(10, 60 * 18))
            cur_time = cur_time + timedelta(minutes=delta_min)

            is_spoof = bool(rng.random() < spoofing_rate)
            spoof_type = SpoofingType.NONE.value

            # Default legitimate signals
            ip_type = IPType.VPN_PROXY.value if is_legit_vpn_user else rng.choice(
                [IPType.RESIDENTIAL.value, IPType.MOBILE.value], p=[0.55, 0.45]
            )
            is_emulator = 0
            event_device = device_hash

            if not is_spoof:
                # Legitimate behavior + Hard Negatives
                hard_neg_roll = rng.random()

                if hard_neg_roll < 0.08 and delta_min >= 180:
                    # Hard Negative 1: Legitimate flight (possible velocity ~500-800 km/h)
                    dest_hub = US_HUBS[int(rng.integers(0, len(US_HUBS)))]
                    cur_lat = dest_hub.lat + float(rng.normal(0, 0.03))
                    cur_lon = dest_hub.lon + float(rng.normal(0, 0.03))
                    cur_tz = dest_hub.tz_offset
                    gps_lat, gps_lon = cur_lat, cur_lon
                    gps_acc = float(rng.uniform(5.0, 35.0))
                elif hard_neg_roll < 0.35:
                    # Hard Negative 2: Stationary indoor user (natural micro-jitter ~3-15m)
                    gps_lat = cur_lat + float(rng.normal(0, 0.00008))
                    gps_lon = cur_lon + float(rng.normal(0, 0.00008))
                    gps_acc = float(rng.uniform(8.0, 45.0))
                else:
                    # Normal local movement (commute / neighborhood)
                    cur_lat += float(rng.normal(0, 0.015))
                    cur_lon += float(rng.normal(0, 0.015))
                    gps_lat, gps_lon = cur_lat, cur_lon
                    gps_acc = float(rng.uniform(4.0, 25.0))

                # IP geolocation with realistic mobile carrier offset (Hard Negative 3)
                if ip_type == IPType.MOBILE.value:
                    ip_acc_km = float(rng.uniform(40.0, 220.0))
                    # Convert approx km offset to degrees (~111 km/deg)
                    offset_deg = float(rng.uniform(0.2, 1.8))
                    angle = float(rng.uniform(0, 2 * np.pi))
                    ip_lat = gps_lat + offset_deg * np.cos(angle)
                    ip_lon = gps_lon + offset_deg * np.sin(angle)
                elif ip_type == IPType.VPN_PROXY.value:
                    # Hard Negative 4: Legit VPN user (VPN IP may be in neighboring city, TZ & GPS consistent)
                    ip_acc_km = float(rng.uniform(15.0, 60.0))
                    ip_lat = gps_lat + float(rng.normal(0, 0.4))
                    ip_lon = gps_lon + float(rng.normal(0, 0.4))
                else:
                    ip_acc_km = float(rng.uniform(3.0, 25.0))
                    ip_lat = gps_lat + float(rng.normal(0, 0.08))
                    ip_lon = gps_lon + float(rng.normal(0, 0.08))

                tz_reported = cur_tz

            else:
                # Inject 1 of 4 realistic spoofing attacks
                spoof_choice = rng.choice(
                    [
                        SpoofingType.IMPOSSIBLE_TRAVEL.value,
                        SpoofingType.GPS_IP_MISMATCH.value,
                        SpoofingType.BORDER_HOPPING.value,
                        SpoofingType.DEVICE_FARM_FROZEN_GPS.value,
                    ],
                    p=[0.30, 0.30, 0.20, 0.20],
                )
                spoof_type = str(spoof_choice)

                if spoof_type == SpoofingType.IMPOSSIBLE_TRAVEL.value:
                    # Jump to a far hub in just 2-8 minutes
                    cur_time = cur_time - timedelta(minutes=max(0, delta_min - int(rng.integers(2, 9))))
                    far_hub = US_HUBS[int(rng.integers(0, len(US_HUBS)))]
                    while far_hub.name == home_hub.name:
                        far_hub = US_HUBS[int(rng.integers(0, len(US_HUBS)))]
                    gps_lat = far_hub.lat + float(rng.normal(0, 0.02))
                    gps_lon = far_hub.lon + float(rng.normal(0, 0.02))
                    gps_acc = float(rng.uniform(1.0, 12.0))
                    ip_lat = gps_lat + float(rng.normal(0, 0.1))
                    ip_lon = gps_lon + float(rng.normal(0, 0.1))
                    ip_acc_km = float(rng.uniform(5.0, 30.0))
                    ip_type = rng.choice([IPType.VPN_PROXY.value, IPType.DATACENTER.value, IPType.RESIDENTIAL.value], p=[0.45, 0.35, 0.20])
                    is_emulator = int(rng.random() < 0.35)
                    tz_reported = cur_tz  # Often forgets to change device timezone

                elif spoof_type == SpoofingType.GPS_IP_MISMATCH.value:
                    # GPS claims legal US hub, but IP is far outside expected ip_accuracy_km
                    gps_lat = home_hub.lat + float(rng.normal(0, 0.02))
                    gps_lon = home_hub.lon + float(rng.normal(0, 0.02))
                    gps_acc = float(rng.uniform(1.0, 10.0))
                    out_lat, out_lon, out_tz = OUT_OF_REGION_IPS[int(rng.integers(0, len(OUT_OF_REGION_IPS)))]
                    ip_lat = out_lat + float(rng.normal(0, 0.15))
                    ip_lon = out_lon + float(rng.normal(0, 0.15))
                    ip_acc_km = float(rng.uniform(5.0, 25.0))
                    ip_type = rng.choice([IPType.VPN_PROXY.value, IPType.DATACENTER.value, IPType.RESIDENTIAL.value], p=[0.50, 0.30, 0.20])
                    is_emulator = int(rng.random() < 0.25)
                    tz_reported = out_tz if rng.random() < 0.7 else home_hub.tz_offset

                elif spoof_type == SpoofingType.BORDER_HOPPING.value:
                    # Subtle spoof: GPS shifted 15-35 km across state border; small IP distance,
                    # but unnaturally low GPS accuracy/jitter or Android mock/emulator signal
                    gps_lat = round(home_hub.lat, 4)  # Suspiciously rounded coordinate
                    gps_lon = round(home_hub.lon, 4)
                    gps_acc = float(rng.choice([0.0, 1.0, 1.5, 2.0]))
                    ip_lat = gps_lat + float(rng.uniform(0.15, 0.35))
                    ip_lon = gps_lon + float(rng.uniform(0.15, 0.35))
                    ip_acc_km = float(rng.uniform(3.0, 12.0))
                    ip_type = rng.choice([IPType.RESIDENTIAL.value, IPType.MOBILE.value, IPType.VPN_PROXY.value], p=[0.50, 0.30, 0.20])
                    is_emulator = int(rng.random() < 0.45)
                    tz_reported = home_hub.tz_offset

                else:  # DEVICE_FARM_FROZEN_GPS
                    # Shared farm device with bit-identical frozen coordinates
                    event_device = farm_devices[int(rng.integers(0, len(farm_devices)))]
                    gps_lat = 40.735700
                    gps_lon = -74.172400
                    gps_acc = 1.0
                    ip_lat = 40.7357 + float(rng.normal(0, 0.05))
                    ip_lon = -74.1724 + float(rng.normal(0, 0.05))
                    ip_acc_km = float(rng.uniform(5.0, 20.0))
                    ip_type = rng.choice([IPType.DATACENTER.value, IPType.VPN_PROXY.value], p=[0.6, 0.4])
                    is_emulator = int(rng.random() < 0.75)
                    tz_reported = -5

            # Inject realistic missing GPS values (~5% of events)
            if rng.random() < missing_gps_rate:
                gps_lat_val = None
                gps_lon_val = None
                gps_acc_val = None
            else:
                gps_lat_val = float(np.clip(gps_lat, -90.0, 90.0))
                gps_lon_val = float(np.clip(gps_lon, -180.0, 180.0))
                gps_acc_val = float(max(0.0, gps_acc))

            rec = {
                "event_id": str(uuid.uuid4()),
                "user_id_hash": user_hash,
                "device_id_hash": event_device,
                "timestamp": cur_time,
                "gps_lat": gps_lat_val,
                "gps_lon": gps_lon_val,
                "gps_accuracy_m": gps_acc_val,
                "ip_lat": float(np.clip(ip_lat, -90.0, 90.0)),
                "ip_lon": float(np.clip(ip_lon, -180.0, 180.0)),
                "ip_accuracy_km": ip_acc_km,
                "ip_type": str(ip_type),
                "os_type": str(os_type),
                "is_emulator": int(is_emulator),
                "timezone_offset": int(tz_reported),
                "is_spoofing": int(is_spoof),
                "spoofing_type": spoof_type,
            }
            records.append(rec)

    df = pd.DataFrame(records)

    # Inject small duplicate rate (~1%) to exercise Bronze -> Silver deduplication
    if duplicate_rate > 0 and len(df) > 0:
        n_dups = max(1, int(len(df) * duplicate_rate))
        dup_rows = df.sample(n=n_dups, random_state=seed)
        df = pd.concat([df, dup_rows], ignore_index=True)

    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def write_bronze_partitioned_parquet(df: pd.DataFrame, output_dir: Path) -> None:
    """Write Bronze DataFrame as Hive-partitioned Parquet (year/month/day) for S3/Glue/Athena."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["year"] = ts.dt.year.astype(str)
    df["month"] = ts.dt.month.astype(str).str.zfill(2)
    df["day"] = ts.dt.day.astype(str).str.zfill(2)
    df.to_parquet(
        output_dir,
        engine="pyarrow",
        index=False,
        partition_cols=["year", "month", "day"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bronze-layer anti-spoofing geolocation events.")
    parser.add_argument("--n-users", type=int, default=500)
    parser.add_argument("--events-per-user", type=int, default=20)
    parser.add_argument("--spoofing-rate", type=float, default=0.04)
    parser.add_argument("--output-dir", type=Path, default=Path("data/bronze"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_events(
        n_users=args.n_users,
        events_per_user=args.events_per_user,
        spoofing_rate=args.spoofing_rate,
        seed=args.seed,
    )
    write_bronze_partitioned_parquet(df, args.output_dir)

    print(f"Generated {len(df):,} Bronze events -> {args.output_dir}")
    print(f"Spoofing rate: {df['is_spoofing'].mean():.2%}")
    print("Breakdown by spoofing_type:")
    print(df["spoofing_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
