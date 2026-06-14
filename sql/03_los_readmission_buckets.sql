-- Length-of-stay outliers and readmission association
SELECT
    CASE
        WHEN time_in_hospital <= 3 THEN '1-3 days'
        WHEN time_in_hospital <= 7 THEN '4-7 days'
        WHEN time_in_hospital <= 14 THEN '8-14 days'
        ELSE '15+ days (rare)'
    END AS los_bucket,
    COUNT(*) AS encounters,
    ROUND(100.0 * AVG(readmit_30d), 2) AS readmit_30d_rate_pct,
    ROUND(AVG(num_medications), 1) AS avg_medications,
    ROUND(AVG(number_diagnoses), 1) AS avg_diagnoses
FROM admissions
GROUP BY los_bucket
ORDER BY
    CASE los_bucket
        WHEN '1-3 days' THEN 1
        WHEN '4-7 days' THEN 2
        WHEN '8-14 days' THEN 3
        ELSE 4
    END;
