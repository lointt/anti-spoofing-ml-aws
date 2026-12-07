"""AWS Glue PySpark Job: Bronze -> Silver (Schema Enforcement, Deduplication, Data Quality).

Runs natively on AWS Glue 4.0 (Spark 3.3+) and also supports local PySpark execution
for unit/integration testing.

AWS Glue job parameters:
  --SOURCE_S3_PATH   e.g. s3://<bucket>/bronze/
  --TARGET_S3_PATH   e.g. s3://<bucket>/silver/
  --QUARANTINE_PATH  e.g. s3://<bucket>/quarantine/bronze_invalid/
"""

from __future__ import annotations

import argparse
import sys

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, TimestampType

VALID_IP_TYPES = ["residential", "mobile", "datacenter", "vpn_proxy"]
VALID_OS_TYPES = ["iOS", "Android", "Web"]


def transform_bronze_to_silver(bronze_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Validate, cast, and deduplicate Bronze geolocation events.

    Returns:
        (silver_valid_df, quarantine_invalid_df)
    """
    typed_df = (
        bronze_df
        .withColumn("event_id", F.col("event_id").cast(StringType()))
        .withColumn("user_id_hash", F.col("user_id_hash").cast(StringType()))
        .withColumn("device_id_hash", F.col("device_id_hash").cast(StringType()))
        .withColumn("timestamp", F.col("timestamp").cast(TimestampType()))
        .withColumn("gps_lat", F.col("gps_lat").cast(DoubleType()))
        .withColumn("gps_lon", F.col("gps_lon").cast(DoubleType()))
        .withColumn("gps_accuracy_m", F.col("gps_accuracy_m").cast(DoubleType()))
        .withColumn("ip_lat", F.col("ip_lat").cast(DoubleType()))
        .withColumn("ip_lon", F.col("ip_lon").cast(DoubleType()))
        .withColumn("ip_accuracy_km", F.col("ip_accuracy_km").cast(DoubleType()))
        .withColumn("ip_type", F.col("ip_type").cast(StringType()))
        .withColumn("os_type", F.col("os_type").cast(StringType()))
        .withColumn("is_emulator", F.col("is_emulator").cast(IntegerType()))
        .withColumn("timezone_offset", F.col("timezone_offset").cast(IntegerType()))
        .withColumn("is_spoofing", F.col("is_spoofing").cast(IntegerType()))
        .withColumn("spoofing_type", F.col("spoofing_type").cast(StringType()))
    )

    # Data quality validation predicate
    is_valid_cond = (
        F.col("event_id").isNotNull()
        & F.col("user_id_hash").isNotNull()
        & F.col("device_id_hash").isNotNull()
        & F.col("timestamp").isNotNull()
        & F.col("ip_lat").between(-90.0, 90.0)
        & F.col("ip_lon").between(-180.0, 180.0)
        & (F.col("ip_accuracy_km") > 0.0)
        & (F.col("gps_lat").isNull() | F.col("gps_lat").between(-90.0, 90.0))
        & (F.col("gps_lon").isNull() | F.col("gps_lon").between(-180.0, 180.0))
        & (F.col("gps_accuracy_m").isNull() | (F.col("gps_accuracy_m") >= 0.0))
        & F.col("ip_type").isin(VALID_IP_TYPES)
        & F.col("os_type").isin(VALID_OS_TYPES)
        & F.col("is_emulator").isin([0, 1])
        & F.col("timezone_offset").between(-12, 14)
    )

    valid_df = (
        typed_df.filter(is_valid_cond)
        .dropDuplicates(["event_id"])
        .withColumn("year", F.date_format("timestamp", "yyyy"))
        .withColumn("month", F.date_format("timestamp", "MM"))
        .withColumn("day", F.date_format("timestamp", "dd"))
    )

    invalid_df = typed_df.filter(~is_valid_cond)
    return valid_df, invalid_df


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AWS Glue Bronze -> Silver PySpark ETL")
    parser.add_argument("--SOURCE_S3_PATH", required=True)
    parser.add_argument("--TARGET_S3_PATH", required=True)
    parser.add_argument("--QUARANTINE_PATH", required=False, default="")
    args, _ = parser.parse_known_args(argv)
    return args


def main() -> None:
    args = parse_args(sys.argv[1:])
    spark = SparkSession.builder.appName("anti-spoofing-bronze-to-silver").getOrCreate()

    bronze_df = spark.read.parquet(args.SOURCE_S3_PATH)
    silver_df, invalid_df = transform_bronze_to_silver(bronze_df)

    silver_df.write.mode("overwrite").partitionBy("year", "month", "day").parquet(args.TARGET_S3_PATH)

    if args.QUARANTINE_PATH:
        invalid_count = invalid_df.count()
        if invalid_count > 0:
            invalid_df.write.mode("append").parquet(args.QUARANTINE_PATH)

    spark.stop()


if __name__ == "__main__":
    main()
