-- Show the final eight scores, including the injected spike at observation 96.
-- TimesFM and Timestral score forecast errors; Kumo-Anomaly scores reconstruction errors.
WITH aiDetectAnomalies(
    arrayMap(x -> if(x = 96, 100.0, 10.0 + sin(x / 5.0)), range(100)),
    '{}'
) AS results
SELECT
    step - 1 AS observation,
    prediction.expected,
    prediction.lower_bound,
    prediction.upper_bound,
    prediction.anomaly_score,
    prediction.is_anomaly
FROM (SELECT results)
ARRAY JOIN results AS prediction, arrayEnumerate(results) AS step
WHERE step > length(results) - 8
ORDER BY observation
FORMAT PrettyCompact;
