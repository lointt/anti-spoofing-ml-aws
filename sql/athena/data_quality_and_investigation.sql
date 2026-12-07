-- ============================================================================
-- Amazon Athena SQL: Data Quality Validation & Spoofing Anomaly Investigation
-- Database: anti_spoofing_lakehouse (AWS Glue Data Catalog)
-- ============================================================================

-- 1. Daily Data Quality Audit (Null GPS rate, volume, spoofing prevalence)
SELECT
    year,
    month,
    day,
    COUNT(*)                                                          AS total_events,
    COUNT(DISTINCT event_id)                                          AS unique_events,
    ROUND(100.0 * AVG(CAST(gps_missing_flag AS DOUBLE)), 2)           AS pct_missing_gps,
    ROUND(100.0 * AVG(CAST(is_spoofing AS DOUBLE)), 2)                AS pct_spoofing
FROM anti_spoofing_lakehouse.gold_events
GROUP BY year, month, day
ORDER BY year, month, day;


-- 2. Feature Distribution by Spoofing Attack Type (Validate Signal Strength)
SELECT
    spoofing_type,
    COUNT(*)                                                          AS event_count,
    ROUND(APPROX_PERCENTILE(velocity_kmh, 0.5), 1)                    AS p50_velocity_kmh,
    ROUND(APPROX_PERCENTILE(velocity_kmh, 0.95), 1)                   AS p95_velocity_kmh,
    ROUND(APPROX_PERCENTILE(gps_ip_mismatch_ratio, 0.5), 2)           AS p50_gps_ip_ratio,
    ROUND(AVG(unique_users_per_device_24h), 2)                        AS avg_users_per_device_24h
FROM anti_spoofing_lakehouse.gold_events
GROUP BY spoofing_type
ORDER BY event_count DESC;


-- 3. Investigate Potential Device Farms (Devices shared by >= 3 accounts in 24h)
SELECT
    device_id_hash,
    MAX(unique_users_per_device_24h)                                  AS max_users_24h,
    COUNT(*)                                                          AS total_events,
    ROUND(AVG(CASE WHEN coord_std_last_5 >= 0 THEN coord_std_last_5 END), 6) AS avg_gps_jitter,
    ROUND(100.0 * AVG(CAST(is_spoofing AS DOUBLE)), 2)                AS confirmed_spoof_pct
FROM anti_spoofing_lakehouse.gold_events
GROUP BY device_id_hash
HAVING MAX(unique_users_per_device_24h) >= 3
ORDER BY max_users_24h DESC
LIMIT 50;


-- 4. False-Positive Risk Audit: Legitimate Mobile Carrier IP Offset vs Confirmed Spoofing
SELECT
    ip_type,
    is_spoofing,
    COUNT(*)                                                          AS events,
    ROUND(APPROX_PERCENTILE(gps_ip_distance_km, 0.9), 1)              AS p90_raw_gps_ip_km,
    ROUND(APPROX_PERCENTILE(gps_ip_mismatch_ratio, 0.9), 2)           AS p90_normalized_ratio
FROM anti_spoofing_lakehouse.gold_events
WHERE gps_missing_flag = 0
GROUP BY ip_type, is_spoofing
ORDER BY ip_type, is_spoofing;
