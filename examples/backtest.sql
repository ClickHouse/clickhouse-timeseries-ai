-- Two weeks of hourly data. Compare the last three days with a daily seasonal baseline.
-- Replace the inner arrays with ordered, regularly sampled observations per service.
SELECT
    service,
    score.model,
    score.points,
    score.windows_won,
    round(score.mae, 3) AS model_mae,
    round(score.baseline_mae, 3) AS yesterday_mae,
    round(100 * score.mae_skill, 1) AS mae_reduction_pct,
    round(score.wape_pct, 2) AS wape_pct,
    round(100 * score.coverage_80, 1) AS coverage_pct,
    round(score.inference_ms, 1) AS inference_ms
FROM
(
    SELECT
        if(number = 0, 'growing', 'daily') AS service,
        aiBacktest(
            arrayMap(i -> 100.0 + 10 * sin(2 * pi() * (i % 24) / 24)
                + if(number = 0, 0.2 * i, 0.0), range(336)),
            '{"horizon":24,"windows":3,"season_length":24}'
        ) AS score
    FROM numbers(2)
)
ORDER BY service
SETTINGS max_threads = 1
FORMAT PrettyCompact;
