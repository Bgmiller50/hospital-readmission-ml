-- 30-day readmission rate by race and gender
SELECT
    race,
    gender,
    COUNT(*) AS encounters,
    ROUND(100.0 * AVG(readmit_30d), 2) AS readmit_30d_rate_pct,
    ROUND(AVG(time_in_hospital), 1) AS avg_los_days
FROM admissions
GROUP BY race, gender
HAVING COUNT(*) >= 500
ORDER BY readmit_30d_rate_pct DESC;
