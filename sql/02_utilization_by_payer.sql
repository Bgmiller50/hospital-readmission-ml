-- Utilization and readmission by primary payer
SELECT
    COALESCE(payer_code, 'Unknown') AS payer_code,
    COUNT(*) AS encounters,
    ROUND(100.0 * AVG(readmit_30d), 2) AS readmit_30d_rate_pct,
    ROUND(AVG(number_emergency), 2) AS avg_ed_visits_prior_year,
    ROUND(AVG(number_inpatient), 2) AS avg_inpatient_visits_prior_year,
    ROUND(AVG(num_medications), 1) AS avg_medications
FROM admissions
GROUP BY payer_code
HAVING COUNT(*) >= 1000
ORDER BY readmit_30d_rate_pct DESC;
