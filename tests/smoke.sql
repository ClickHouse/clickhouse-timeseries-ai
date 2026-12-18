-- Run with clickhouse-client --multiquery. A failed assertion fails the query.
-- Repeating the previous four samples on a unit ramp misses every point by four.
WITH aiBacktest(arrayMap(i -> toFloat64(i), range(64)),
    '{"horizon":4,"windows":2,"season_length":4}') AS score
SELECT throwIf(score.points != 8 OR score.windows != 2 OR score.windows_won > 2
    OR length(score.model_revision) != 40 OR NOT isFinite(score.mae)
    OR score.baseline_mae != 4 OR score.baseline_rmse != 4 OR isNull(score.mae_skill)
    OR abs(score.mae_skill - (1 - score.mae / 4)) > 1e-8
    OR isNull(score.coverage_80) OR score.coverage_80 < 0 OR score.coverage_80 > 1, 'invalid backtest');

WITH aiForecast(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), toUInt32(4)) AS prediction
SELECT throwIf(length(prediction) != 4 OR arrayExists(p -> NOT isFinite(p.expected)
    OR isNull(p.lower_bound) OR isNull(p.upper_bound) OR p.lower_bound > p.expected OR p.expected > p.upper_bound, prediction), 'invalid forecast');

WITH aiForecast(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), toUInt32(4)) AS prediction
SELECT throwIf(arrayExists(p -> length(p.quantiles) NOT IN (9, 21, 103)
    OR aiForecastQuantile(p, 0.5) != p.expected
    OR aiForecastQuantile(p, 0.8) < p.expected
    OR aiForecastInterval(p, 0.8).lower_bound != p.lower_bound
    OR aiForecastInterval(p, 0.8).upper_bound != p.upper_bound
    OR aiForecastInterval(p, 0.6).lower_bound != aiForecastQuantile(p, 0.2), prediction), 'invalid quantile selection');

WITH aiForecastMultivariate(
    [arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), arrayMap(x -> 20.0 + 2 * sin(x / 5.0), range(64))],
    toUInt32(4),
    [arrayMap(x -> toFloat64(x % 7), range(64))],
    [arrayMap(x -> toFloat64(x % 7 < 2), range(68))]
) AS prediction
SELECT throwIf(length(prediction) != 2 OR arrayExists(c -> length(c) != 4, prediction), 'invalid multivariate forecast');

WITH aiDetectAnomalies(
    arrayMap(x -> if(x = 60, 100.0, 10.0 + sin(x / 5.0)), range(64)),
    '{"score_last_n":4,"horizon":4}'
) AS prediction
SELECT throwIf(length(prediction) != 64 OR arrayCount(p -> isNotNull(p.expected), prediction) != 4 OR prediction[61].is_anomaly != 1, 'invalid trailing anomaly result');

WITH aiDetectAnomalies(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), '{"horizon":16}') AS prediction
SELECT throwIf(length(prediction) != 64 OR arrayCount(p -> isNotNull(p.expected), prediction) != 32, 'invalid historical anomaly result');

WITH aiDetectAnomalies(
    arrayMap(x -> if(x = 60, 100.0, 10.0 + sin(x / 5.0)), range(64)),
    toJSONString(CAST(
        (4, 4, 3,
         [arrayMap(x -> toFloat64(x % 7), range(64))],
         [arrayMap(x -> toFloat64(x % 7 < 2), range(64))]),
        'Tuple(score_last_n UInt32, horizon UInt32, threshold Float64, past_covariates Array(Array(Float64)), future_covariates Array(Array(Float64)))'
    ))
) AS prediction
SELECT throwIf(length(prediction) != 64
    OR arrayCount(p -> isNotNull(p.expected), prediction) != 4
    OR prediction[61].is_anomaly != 1, 'invalid anomaly result with covariates');
