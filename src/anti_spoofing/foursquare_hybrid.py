"""Hybrid Bronze Dataset Builder: Real Foursquare NYC Check-ins + Controlled Spoofing Injection.

Uses the public Foursquare NYC Check-in dataset (`dataset_TSMC2014_NYC.csv`, ~227k real
human check-ins in the NY/NJ metro area) as authentic ground-truth human mobility
(`userId`, `latitude`, `longitude`, `timezoneOffset`, `utcTimestamp`), then:

1. Hashes real user & device identifiers (SHA-256) before lakehouse ingestion.
2. Enriches legitimate check-ins with realistic IP/device telemetry and Hard Negatives:
   - Mobile carrier (4G/5G) IP offsets (50-220 km with corresponding ip_accuracy_km)
   - Legitimate corporate/personal VPN users (consistent GPS & timezone)
   - Realistic ~5% missing GPS events (indoor / permission denied)
3. Injects controlled Location Spoofing attacks (~4% imbalanced positive rate):
   - impossible_travel
   - gps_ip_mismatch
   - border_hopping (NY <-> NJ border spoof with low jitter / rounded coordinates)
   - device_farm_frozen_gps (multiple accounts sharing 1 farm device + frozen GPS)

Dataset download (Kaggle):
  https://www.kaggle.com/datasets/chetanism/foursquare-nyc-and-tokyo-checkin-dataset
  Place `dataset_TSMC2014_NYC.csv` at `data/raw/dataset_TSMC2014_NYC.csv`.
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from anti_spoofing.data_generator import OUT_OF_REGION_IPS, write_bronze_partitioned_parquet
from anti_spoofing.schema import IPType, OSType, SpoofingType, hash_pii

# Standard Foursquare TSMC2014 NYC column names
REQUIRED_FOURSQUARE_COLS = {"userId", "latitude", "longitude", "timezoneOffset", "utcTimestamp"}

# Far US cities for impossible travel jumps from NYC
FAR_US_COORDS: list[tuple[float, float, int]] = [
    (36.1699, -115.1398, -8),  # Las Vegas
    (41.8781, -87.6298, -6),   # Chicago
    (39.7392, -104.9903, -7),  # Denver
    (34.0522, -118.2437, -8),  # Los Angeles
]


def load_foursquare_nyc(csv_path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load and validate raw Foursquare NYC CSV."""
    df = pd.read_csv(csv_path, nrows=max_rows)
    missing = REQUIRED_FOURSQUARE_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required Foursquare NYC columns: {sorted(missing)}. "
            f"Found: {list(df.columns)}"
        )

    df = df[list(REQUIRED_FOURSQUARE_COLS)].dropna().copy()
    df["timestamp"] = pd.to_datetime(df["utcTimestamp"], utc=True, format="mixed")
    # Foursquare timezoneOffset is in minutes (e.g. -240 or -300 for NYC) -> hours
    df["timezone_offset_hr"] = (df["timezoneOffset"] / 60.0).round().astype(int).clip(-12, 14)
    df = df.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    return df


def build_hybrid_bronze_from_foursquare(
    raw_df: pd.DataFrame,
    spoofing_rate: float = 0.04,
    missing_gps_rate: float = 0.05,
    duplicate_rate: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Enrich real Foursquare NYC check-ins into Bronze Anti-Spoofing events."""
    rng = np.random.default_rng(seed)
    n = len(raw_df)
    if n == 0:
        raise ValueError("Input Foursquare DataFrame is empty.")

    # Pre-assign stable hashed user_id, primary device_id, OS, and legit-VPN flag per real user
    unique_users = raw_df["userId"].unique()
    user_to_hash = {u: hash_pii(f"fsq_user_{u}") for u in unique_users}
    user_to_device = {u: hash_pii(f"fsq_dev_{u}") for u in unique_users}
    user_to_os = {
        u: str(rng.choice([OSType.IOS.value, OSType.ANDROID.value, OSType.WEB.value], p=[0.50, 0.42, 0.08]))
        for u in unique_users
    }
    user_is_legit_vpn = {u: bool(rng.random() < 0.06) for u in unique_users}

    farm_devices = [hash_pii(f"farm_device_{i}") for i in range(max(5, len(unique_users) // 40))]

    is_spoof_flags = rng.random(n) < spoofing_rate
    spoof_choices = rng.choice(
        [
            SpoofingType.IMPOSSIBLE_TRAVEL.value,
            SpoofingType.GPS_IP_MISMATCH.value,
            SpoofingType.BORDER_HOPPING.value,
            SpoofingType.DEVICE_FARM_FROZEN_GPS.value,
        ],
        size=n,
        p=[0.30, 0.30, 0.20, 0.20],
    )
    missing_gps_flags = rng.random(n) < missing_gps_rate

    records: list[dict] = []

    for idx, row in enumerate(raw_df.itertuples(index=False)):
        raw_user = row.userId
        user_hash = user_to_hash[raw_user]
        device_hash = user_to_device[raw_user]
        os_type = user_to_os[raw_user]
        ts = row.timestamp
        real_lat = float(row.latitude)
        real_lon = float(row.longitude)
        real_tz = int(row.timezone_offset_hr)

        is_spoof = bool(is_spoof_flags[idx])
        spoof_type = SpoofingType.NONE.value
        is_emulator = 0

        if not is_spoof:
            # Authentic Foursquare human check-in + realistic network telemetry & Hard Negatives
            gps_lat = real_lat + float(rng.normal(0, 0.00005))  # Natural GPS sensor noise (~5m)
            gps_lon = real_lon + float(rng.normal(0, 0.00005))
            gps_acc = float(rng.uniform(5.0, 35.0))

            if user_is_legit_vpn[raw_user]:
                ip_type = IPType.VPN_PROXY.value
                ip_acc_km = float(rng.uniform(15.0, 60.0))
                ip_lat = gps_lat + float(rng.normal(0, 0.35))
                ip_lon = gps_lon + float(rng.normal(0, 0.35))
            else:
                ip_type = str(rng.choice([IPType.RESIDENTIAL.value, IPType.MOBILE.value], p=[0.52, 0.48]))
                if ip_type == IPType.MOBILE.value:
                    # Hard Negative: legitimate 4G/5G carrier IP offset (50-220 km)
                    ip_acc_km = float(rng.uniform(45.0, 220.0))
                    offset_deg = float(rng.uniform(0.25, 1.7))
                    angle = float(rng.uniform(0, 2 * np.pi))
                    ip_lat = gps_lat + offset_deg * np.cos(angle)
                    ip_lon = gps_lon + offset_deg * np.sin(angle)
                else:
                    ip_acc_km = float(rng.uniform(3.0, 25.0))
                    ip_lat = gps_lat + float(rng.normal(0, 0.08))
                    ip_lon = gps_lon + float(rng.normal(0, 0.08))

            tz_reported = real_tz

        else:
            spoof_type = str(spoof_choices[idx])

            if spoof_type == SpoofingType.IMPOSSIBLE_TRAVEL.value:
                far_lat, far_lon, _ = FAR_US_COORDS[int(rng.integers(0, len(FAR_US_COORDS)))]
                gps_lat = far_lat + float(rng.normal(0, 0.02))
                gps_lon = far_lon + float(rng.normal(0, 0.02))
                gps_acc = float(rng.uniform(1.0, 10.0))
                ip_lat = gps_lat + float(rng.normal(0, 0.1))
                ip_lon = gps_lon + float(rng.normal(0, 0.1))
                ip_acc_km = float(rng.uniform(5.0, 25.0))
                ip_type = str(rng.choice([IPType.VPN_PROXY.value, IPType.DATACENTER.value, IPType.RESIDENTIAL.value], p=[0.45, 0.35, 0.20]))
                is_emulator = int(rng.random() < 0.35)
                tz_reported = real_tz

            elif spoof_type == SpoofingType.GPS_IP_MISMATCH.value:
                gps_lat = real_lat
                gps_lon = real_lon
                gps_acc = float(rng.uniform(1.0, 10.0))
                out_lat, out_lon, out_tz = OUT_OF_REGION_IPS[int(rng.integers(0, len(OUT_OF_REGION_IPS)))]
                ip_lat = out_lat + float(rng.normal(0, 0.15))
                ip_lon = out_lon + float(rng.normal(0, 0.15))
                ip_acc_km = float(rng.uniform(5.0, 25.0))
                ip_type = str(rng.choice([IPType.VPN_PROXY.value, IPType.DATACENTER.value, IPType.RESIDENTIAL.value], p=[0.50, 0.30, 0.20]))
                is_emulator = int(rng.random() < 0.25)
                tz_reported = out_tz if rng.random() < 0.70 else real_tz

            elif spoof_type == SpoofingType.BORDER_HOPPING.value:
                # Subtle NY <-> NJ border spoof: rounded GPS, suspiciously low accuracy
                gps_lat = round(40.7178, 4)  # Jersey City, NJ
                gps_lon = round(-74.0431, 4)
                gps_acc = float(rng.choice([0.0, 1.0, 1.5, 2.0]))
                ip_lat = real_lat + float(rng.uniform(0.15, 0.35))
                ip_lon = real_lon + float(rng.uniform(0.15, 0.35))
                ip_acc_km = float(rng.uniform(3.0, 12.0))
                ip_type = str(rng.choice([IPType.RESIDENTIAL.value, IPType.MOBILE.value, IPType.VPN_PROXY.value], p=[0.50, 0.30, 0.20]))
                is_emulator = int(rng.random() < 0.45)
                tz_reported = real_tz

            else:  # DEVICE_FARM_FROZEN_GPS
                device_hash = farm_devices[int(rng.integers(0, len(farm_devices)))]
                gps_lat = 40.735700
                gps_lon = -74.172400
                gps_acc = 1.0
                ip_lat = 40.7357 + float(rng.normal(0, 0.05))
                ip_lon = -74.1724 + float(rng.normal(0, 0.05))
                ip_acc_km = float(rng.uniform(5.0, 20.0))
                ip_type = str(rng.choice([IPType.DATACENTER.value, IPType.VPN_PROXY.value], p=[0.60, 0.40]))
                is_emulator = int(rng.random() < 0.75)
                tz_reported = -5

        if bool(missing_gps_flags[idx]):
            gps_lat_val = None
            gps_lon_val = None
            gps_acc_val = None
        else:
            gps_lat_val = float(np.clip(gps_lat, -90.0, 90.0))
            gps_lon_val = float(np.clip(gps_lon, -180.0, 180.0))
            gps_acc_val = float(max(0.0, gps_acc))

        records.append(
            {
                "event_id": str(uuid.uuid4()),
                "user_id_hash": user_hash,
                "device_id_hash": device_hash,
                "timestamp": ts,
                "gps_lat": gps_lat_val,
                "gps_lon": gps_lon_val,
                "gps_accuracy_m": gps_acc_val,
                "ip_lat": float(np.clip(ip_lat, -90.0, 90.0)),
                "ip_lon": float(np.clip(ip_lon, -180.0, 180.0)),
                "ip_accuracy_km": ip_acc_km,
                "ip_type": ip_type,
                "os_type": os_type,
                "is_emulator": is_emulator,
                "timezone_offset": tz_reported,
                "is_spoofing": int(is_spoof),
                "spoofing_type": spoof_type,
            }
        )

    bronze_df = pd.DataFrame(records)

    if duplicate_rate > 0 and len(bronze_df) > 0:
        n_dups = max(1, int(len(bronze_df) * duplicate_rate))
        dup_rows = bronze_df.sample(n=n_dups, random_state=seed)
        bronze_df = pd.concat([bronze_df, dup_rows], ignore_index=True)

    return bronze_df.sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Hybrid Bronze Parquet dataset from real Foursquare NYC Check-ins."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/raw/dataset_TSMC2014_NYC.csv"),
        help="Path to Kaggle Foursquare NYC CSV file",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/bronze"))
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for quick local tests")
    parser.add_argument("--spoofing-rate", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_df = load_foursquare_nyc(args.input_csv, max_rows=args.max_rows)
    bronze_df = build_hybrid_bronze_from_foursquare(
        raw_df,
        spoofing_rate=args.spoofing_rate,
        seed=args.seed,
    )
    write_bronze_partitioned_parquet(bronze_df, args.output_dir)

    print(f"Loaded {len(raw_df):,} real Foursquare NYC check-ins -> {len(bronze_df):,} Bronze events")
    print(f"Saved partitioned Parquet -> {args.output_dir}")
    print(f"Spoofing rate: {bronze_df['is_spoofing'].mean():.2%}")
    print(bronze_df["spoofing_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
