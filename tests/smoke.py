"""Functional smoke requests against a running model service (not a benchmark)."""

import json
import math
import os
import urllib.request

from udf import evaluate


endpoint = os.environ.get("TIMESERIES_URL", "http://127.0.0.1:8091")
key = os.environ.get("TIMESERIES_API_KEY", "local-evaluation-only")
model = os.environ.get("TIMESERIES_MODEL", "timesfm-3.0")
values = [10 + math.sin(i / 5) for i in range(64)]


def request(operation, **fields):
    body = {"model": model, **fields}
    req = urllib.request.Request(endpoint + "/v1/timeseries/" + operation,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=190) as response:
        result = json.load(response)
    assert result["model"] == model
    assert len(result["model_revision"]) == 40
    assert result["usage"]["model_calls"] > 0
    print(operation, "OK", result["usage"])
    return result


if model == "kumo-anomaly":
    series = [math.sin(i / 5) for i in range(100)]
    series[75] = 12.
    targets = [series, [2 * x for x in series]]
    result = evaluate({"targets": targets, "options": "{}"}, "anomalies-multivariate", endpoint, key)
    assert len(result) == len(series) and all(math.isfinite(p['anomaly_score']) for p in result)
    assert all(p['expected'] is None and p['lower_bound'] is None and p['upper_bound'] is None for p in result)
    print("joint reconstruction scores OK")
    raise SystemExit(0)

forecast = request("forecast", horizon=4, inputs=[{"targets": [values]}])
points = forecast["predictions"][0]["expected"][0]
assert len(points) == 4 and all(map(math.isfinite, points))
score = evaluate({"values": list(range(64)), "options": '{"horizon":4,"windows":2,"season_length":4}'},
                 "backtest", endpoint, key)
assert score["model"] == model and score["model_revision"] == forecast["model_revision"]
assert score["points"] == 8 and score["baseline_mae"] == 4 and math.isfinite(score["mae"])
assert score["coverage_80"] is None if model == "kumo-forecast" else 0 <= score["coverage_80"] <= 1
print("rolling backtest OK")
if model == "kumo-forecast":
    assert forecast["interval_quantiles"] == []
    udf_result = evaluate({"values": values, "horizon": 4}, "forecast", endpoint, key)
    assert udf_result == [dict(expected=p, lower_bound=None, upper_bound=None, quantiles=[]) for p in points]
    print("point forecast executable UDF client OK")
    raise SystemExit(0)

assert len(forecast["predictions"][0]["expected"][0]) == 4
levels = forecast["predictions"][0]["quantile_levels"]
assert all(q in levels for q in (0.1, 0.5, 0.9))
if model == "timesfm-3.0":
    assert levels == [i / 10 for i in range(1, 10)]
elif model == "timestral-209m":
    assert levels == [0.01, 0.05, *[i / 20 for i in range(2, 19)], 0.95, 0.99]
elif model == "chronos-3":
    assert levels == [0.001, 0.005, *[i / 100 for i in range(1, 100)], 0.995, 0.999]
assert len(forecast["predictions"][0]["quantiles"][0][0]) == len(levels)
multi = request("forecast", horizon=4, inputs=[{
    "targets": [values, [2 * x for x in values]],
    "past_covariates": [[float(i % 7) for i in range(64)]],
    "future_covariates": [[float(i % 7 < 2) for i in range(68)]],
}])
assert len(multi["predictions"][0]["expected"]) == 2
values[60] = 100
anomalies = request("anomalies", horizon=4, score_last_n=4, inputs=[{"targets": [values]}])
prediction = anomalies["predictions"][0]
assert prediction["expected"][0][:60] == [None] * 60
assert prediction["is_anomaly"][0][60]
assert len(prediction["expected"][0]) == 64
historical = request("anomalies", horizon=16, inputs=[{"targets": [values]}])
assert historical["usage"]["model_calls"] == 2
assert historical["predictions"][0]["expected"][0][:32] == [None] * 32
udf_result = evaluate({"values": values, "horizon": 4}, "forecast", endpoint, key)
assert len(udf_result) == 4 and len(udf_result[0]["quantiles"]) == len(levels)
print("executable UDF client OK")
