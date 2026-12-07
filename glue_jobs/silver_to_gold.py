"""AWS Glue PySpark Job: Silver -> Gold (Vectorized Anti-Spoofing Feature Engineering).

Uses native Spark SQL Window Functions (no Python UDFs) to compute scalable features
for millions/billions of geolocation events, maintaining strict parity with
`src/anti_spoofing/features.py` (consistent preprocessing between training and serving).

AWS Glue job parameters:
  --SOURCE_S3_PATH  e.g. s3://<bucket>/silver/
  --TARGET_S3_PATH  e.g. s3://<bucket>/gold/
"""

from __future__ import annotations

import argparse
import sys

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

EARTH_RADIUS_KM = 6371.0088


def spark_haversine_km(lat1: Column, lon1: Column, lat2: Column, lon2: Column) -> Column:
    """Vectorized Spark SQL Haversine distance in km (-1.0 when any coordinate is null)."""
    phi1 = F.radians(lat1)
    phi2 = F.radians(lat2)
    d_phi = F.radians(lat2 - lat1)
    d_lambda = F.radians(lon2 - lon1)

    a = F.pow(F.sin(d_phi / 2.0), 2) + F.cos(phi1) * F.cos(phi2) * F.pow(F.sin(d_lambda / 2.0), 2)
    c = 2.0 * F.atan2(F.sqrt(a), F.sqrt(F.greatest(F.lit(0.0), F.lit(1.0) - a)))
    dist = F.lit(EARTH_RADIUS_KM) * c

    any_null = lat1.isNull() | lon1.isNull() | lat2.isNull() | lon2.isNull()
    return F.when(any_null, F.lit(-1.0)).otherwise(dist)


def transform_silver_to_gold(silver_df: DataFrame) -> DataFrame:
    """Build Gold feature table using time-ordered Spark Window Functions (no future leakage)."""
    df = silver_df.withColumn("ts_epoch", F.col("timestamp").cast("long"))

    # Per-user chronological window (strictly past-looking -> zero future data leakage)
    user_time_win = Window.partitionBy("user_id_hash").orderBy("ts_epoch", "event_id")
    user_last_5_win = user_time_win.rowsBetween(-4, 0)

    # Per-device 24-hour rolling window (86,400 seconds) for device farm detection
    device_24h_win = (
        Window.partitionBy("device_id_hash")
        .orderBy("ts_epoch")
        .rangeBetween(-86400, 0)
    )

    df = (
        df
        .withColumn("gps_missing_flag", F.when(F.col("gps_lat").isNull() | F.col("gps_lon").isNull(), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("prev_gps_lat", F.lag("gps_lat", 1).over(user_time_win))
        .withColumn("prev_gps_lon", F.lag("gps_lon", 1).over(user_time_win))
        .withColumn("prev_ts_epoch", F.lag("ts_epoch", 1).over(user_time_win))
        .withColumn(
            "time_since_last_event_sec",
            F.when(F.col("prev_ts_epoch").isNull(), F.lit(-1.0))
            .otherwise((F.col("ts_epoch") - F.col("prev_ts_epoch")).cast("double")),
        )
        .withColumn(
            "distance_from_prev_km",
            spark_haversine_km(
                F.col("prev_gps_lat"), F.col("prev_gps_lon"), F.col("gps_lat"), F.col("gps_lon")
            ),
        )
        .withColumn(
            "velocity_kmh",
            F.when(
                (F.col("distance_from_prev_km") < 0.0) | (F.col("time_since_last_event_sec") < 0.0),
                F.lit(-1.0),
            ).otherwise(
                F.col("distance_from_prev_km")
                / (F.greatest(F.col("time_since_last_event_sec"), F.lit(1.0)) / F.lit(3600.0))
            ),
        )
        .withColumn(
            "gps_ip_distance_km",
            spark_haversine_km(F.col("gps_lat"), F.col("gps_lon"), F.col("ip_lat"), F.col("ip_lon")),
        )
        .withColumn(
            "gps_ip_mismatch_ratio",
            F.when(F.col("gps_ip_distance_km") < 0.0, F.lit(-1.0))
            .otherwise(F.col("gps_ip_distance_km") / F.greatest(F.col("ip_accuracy_km"), F.lit(1.0))),
        )
        .withColumn(
            "ref_lon",
            F.coalesce(F.col("gps_lon"), F.col("ip_lon")),
        )
        .withColumn(
            "timezone_mismatch_hours",
            F.abs(F.col("timezone_offset") - F.round(F.col("ref_lon") / F.lit(15.0))).cast("double"),
        )
        # Spatial micro-jitter over last 5 check-ins (detects bit-identical frozen fake GPS)
        .withColumn("lat_std_5", F.stddev_pop("gps_lat").over(user_last_5_win))
        .withColumn("lon_std_5", F.stddev_pop("gps_lon").over(user_last_5_win))
        .withColumn("valid_gps_cnt_5", F.count("gps_lat").over(user_last_5_win))
        .withColumn(
            "coord_std_last_5",
            F.when(F.col("valid_gps_cnt_5") < 2, F.lit(-1.0))
            .otherwise(F.sqrt(F.pow(F.coalesce(F.col("lat_std_5"), F.lit(0.0)), 2) + F.pow(F.coalesce(F.col("lon_std_5"), F.lit(0.0)), 2))),
        )
        # Multi-account device farm signal (distinct users per device in rolling 24h)
        .withColumn(
            "unique_users_per_device_24h",
            F.size(F.collect_set("user_id_hash").over(device_24h_win)).cast("double"),
        )
        # Fill missing gps_accuracy_m with -1.0 sentinel matching inference contract
        .withColumn("gps_accuracy_m", F.coalesce(F.col("gps_accuracy_m"), F.lit(-1.0)))
    )

    gold_columns = [
        "event_id",
        "user_id_hash",
        "device_id_hash",
        "timestamp",
        "gps_missing_flag",
        "gps_accuracy_m",
        "ip_accuracy_km",
        "is_emulator",
        "gps_ip_distance_km",
        "gps_ip_mismatch_ratio",
        "velocity_kmh",
        "time_since_last_event_sec",
        "timezone_mismatch_hours",
        "coord_std_last_5",
        "unique_users_per_device_24h",
        "ip_type",
        "os_type",
        "is_spoofing",
        "spoofing_type",
        "year",
        "month",
        "day",
    ]
    return df.select(*gold_columns)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AWS Glue Silver -> Gold PySpark Feature Job")
    parser.add_argument("--SOURCE_S3_PATH", required=True)
    parser.add_argument("--TARGET_S3_PATH", required=True)
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    args = parse_args(sys.argv[1:])
    spark = SparkSession.builder.appName("anti-spoofing-silver-to-gold").getOrCreate()

    silver_df = spark.read.parquet(args.SOURCE_S3_PATH)
    gold_df = transform_silver_to_gold(silver_df)

    gold_df.write.mode("overwrite").partitionBy("year", "month", "day").parquet(args.TARGET_S3_PATH)
    spark.stop()


if __name__ == "__main__":
    main()
