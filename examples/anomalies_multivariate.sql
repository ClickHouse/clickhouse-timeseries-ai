-- Requires TIMESERIES_MODEL=kumo-anomaly. One joint score per observed timestamp.
WITH arrayMap(i -> if(i = 75, 12., sin(i / 5)), range(100)) AS a,
     arrayMap(x -> 2 * x, a) AS b,
     aiDetectAnomaliesMultivariate([a, b], '{"threshold_strategy":"scs"}') AS scores
SELECT index - 1 AS step, score.anomaly_score, score.is_anomaly
FROM (SELECT scores)
ARRAY JOIN arrayEnumerate(scores) AS index, scores AS score
WHERE score.is_anomaly = 1
ORDER BY step;
