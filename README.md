# Time-series foundation models in ClickHouse

Run TimesFM 3.0, Timestral-209M, or Chronos-3 locally and call it from ClickHouse SQL for zero-shot forecasting,
multivariate forecasting, rolling backtests, and historical anomaly detection. No per-series training,
cloud account, internal gateway, or hosted inference service is required.
NVIDIA Kumo-Forecast is also available for univariate point forecasts, and
Kumo-Anomaly for retrospective anomaly detection across one or more signals.

This is a local evaluation demo, not a production service. Google's downloaded
TimesFM 3.0 weights have **non-commercial, non-production restrictions**. Read the [checkpoint license](https://huggingface.co/google/timesfm-3.0-pytorch/blob/43046b85ec22d584a13f8098c2ed39c889e129c2/LICENSE) before downloading or using them.
The code license in this repository does not change the model-weight license.
Timestral weights have a separate [Modified MIT license](https://huggingface.co/mistralai/Timestral-209M/blob/9874d252ab0aae16f7f7c999f98f98d6ad7d8365/LICENSE).
Review the applicable license before downloading or using either checkpoint.

## Quick start

Requirements: Docker with Compose v2, internet access for the first build and
checkpoint download, and enough memory for PyTorch, the model, and ClickHouse.
Allow roughly 8 GB of available memory and several GB of disk space as a starting
point; this is not a measured minimum. The default is CPU-only on Linux containers,
including Docker Desktop and OrbStack on macOS. No GPU is required.

After cloning this repository, run from its root:

```sh
docker compose up --build -d --wait --wait-timeout 1200
```

The first start downloads the pinned checkpoint. Later starts reuse the model-cache
volume. ClickHouse starts after the model is ready. If startup takes longer than
20 minutes, inspect `docker compose logs model`; the wait command timing out does
not remove the containers or cache.

Run the forecast, backtest, and anomaly examples:

```sh
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/forecast.sql
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/backtest.sql
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/anomalies.sql
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/multivariate.sql
```

Or send SQL over HTTP:

```sh
curl --fail-with-body -sS http://127.0.0.1:8125/ --data-binary @examples/forecast.sql
```

All five executable UDFs and both SQL selection helpers are registered on first
startup. You do not need to create them manually. Inputs in these examples are synthetic, and inference
results come from the real pretrained model, not stored outputs.

### Select the model

One model is loaded per server process, TimesFM by default.
To select a Timestral model (after reviewing the Timestral weight license) switch the Compose stack with:

```sh
TIMESERIES_MODEL=timestral-209m docker compose up --build -d --wait --wait-timeout 1200
```

Set `TIMESERIES_MODEL=timestral-209m` in `.env` to persist the selection. Compose
passes it as the model server's `--model` command-line argument and sets the same
model name for ClickHouse's UDF client. To switch back, set it to `timesfm-3.0` and
recreate the services with the same command. Cached weights for both models are
retained. SQL function names, arguments, output tuple types, and anomaly options
do not change; there is no per-query model selection or trailing params argument.

For Chronos-3, the demo uses Amazon's [pinned Small checkpoint](https://huggingface.co/amazon/chronos-3-small/tree/807c03969daac1d7048aa2af2b7dadcee11d4747) (156M parameters, 311 MB download, Apache-2.0) for CPU inference:

```sh
TIMESERIES_MODEL=chronos-3 docker compose up --build -d --wait --wait-timeout 1200
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/multivariate.sql
```

It supports numeric targets, past-only and known-future covariates, and causal anomaly scoring. Text steering is not exposed.

For a Kumo point forecast:

```sh
TIMESERIES_MODEL=kumo-forecast docker compose up --build -d --wait --wait-timeout 1200
docker compose exec -T clickhouse clickhouse-client --query \
  'SELECT arrayMap(p -> p.expected, aiForecast(arrayMap(x -> 10.0 + sin(x / 5.0), range(64)), toUInt32(4)))'
```

The same `aiForecast(values, horizon)` call works on all four forecasting backends. Select
`p.expected` for the native point forecast from Kumo or the median from the other models. Kumo uses
the [pinned NVIDIA checkpoint](https://huggingface.co/nvidia/Kumo-Forecast/tree/402caa11b7ff585141e912c6743026141f648892)
and bundled standardizer with the [official NVIDIA Kumo-TS SDK](https://github.com/NVIDIA/Kumo-TS/tree/ad459475d1302fc8365e7117e39837a8ecb6a7e3/Kumo-Forecast).
Its MOMENT encoder uses only the pinned `AutonLab/MOMENT-1-large` architecture config;
all weights (including the encoder) are loaded strictly from NVIDIA's checkpoint.
The two Kumo SDKs run in separate Python 3.12 environments because both install a top-level `sdk` package.
This is direct inference without DARR retrieval: shorter histories are left-padded and masked,
longer ones use their latest 512 steps, and horizons over 72 roll forward using predictions.
No native intervals, covariates, joint multivariate forecasts, or anomaly scoring are exposed
for Kumo-Forecast.

### Kumo-Anomaly: score an observed window

```sh
TIMESERIES_MODEL=kumo-anomaly docker compose up --build -d --wait --wait-timeout 1200
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/anomalies.sql
docker compose exec -T clickhouse clickhouse-client --multiquery < examples/anomalies_multivariate.sql
```

Use `aiDetectAnomalies(values, '{}')` for one signal, or
`aiDetectAnomaliesMultivariate([signal_a, signal_b], '{}')` for a joint score.
Both return one tuple per timestamp, **not one score per input channel**.
`anomaly_score` is the SDK's reconstruction MAE in preprocessed space;
`is_anomaly` is the SDK's adaptive decision. `expected`, `lower_bound`, and
`upper_bound` are NULL because no forecast was made. The detector can use later
observations in the submitted window. Don't interpret the result as a causal
alert replay or compare its score magnitude with the forecast-based scorer.

This backend accepts one window per request, 1–8 aligned numeric signals and
100–500 observations per signal. The only option is `threshold_strategy`:
`"scs"` (default) or `"macs"`. Forecast horizons, warmup, scalar thresholds,
covariates and `score_last_n` are rejected. Use a short window first on CPU.
The demo fixes diffusion sampling at three draws to bound inference cost; this
is not the upstream default of 15. No model fitting or threshold tuning was done.

For HTTP, use `POST /v1/timeseries/anomalies` with `model: "kumo-anomaly"`,
`inputs: [{"targets": [signal_a, signal_b]}]` (substitute arrays for the signals),
and an optional top-level `threshold_strategy`. The response identifies
`scoring_method: "reconstruction_mae"`; score and flag arrays are `[1][steps]`.
This model does not serve `/forecast`. The original TimesFM/Timestral scorer
and its options are unchanged.

The [NVIDIA SDK](https://github.com/NVIDIA/Kumo-TS/tree/ad459475d1302fc8365e7117e39837a8ecb6a7e3/Kumo-Anomaly)
requires a separate Python 3.12 environment due to NumPy and Hugging Face Hub
version constraints. Compose selects it automatically. The checkpoint and YAML
are fetched at startup from the same [pinned revision](https://huggingface.co/nvidia/Kumo-Anomaly/tree/5724bc9d0459c1cc8b114a67288925298ed380c8);
the SDK loads the weights during each detection request. Only use trusted
checkpoint revisions: the upstream loader uses pickle. To run it on the host:

```sh
export TIMESERIES_API_KEY=local-evaluation-only
export KUMO_ANOMALY_REVISION=5724bc9d0459c1cc8b114a67288925298ed380c8
uv run --project server/kumo_anomaly_runtime --python 3.12 --frozen python server/serve.py --model kumo-anomaly
```

## How it works

```text
ClickHouse SQL → Python executable UDF → local HTTP service → selected model
              ← typed arrays/tuples   ← JSON predictions   ← model output
```

SQL constructs ordered numerical arrays. The UDF sends one HTTP request per row.
The HTTP service validates inputs, runs the model, and returns point forecasts
and any native quantiles. Historical scoring with TimesFM, Timestral, or Chronos-3
forecasts held-out observations from earlier
history, then compares the forecasts with actual values. It does not train a model.

| File | Purpose |
|---|---|
| `compose.yaml` | CPU model service, ClickHouse, health checks, and persistent volumes |
| `server/model_registry.py` | Pinned model selection and forecast adapters |
| `server/engine.py` | Input bounds, forecasts, backtests, causal scoring, and usage counts |
| `server/serve.py` | Bearer authentication, body limit, and one active request |
| `clickhouse/udf.py` | JSONEachRow HTTP client and named tuple output |
| `clickhouse/functions.xml` | Executable UDF definitions |
| `clickhouse/helpers.sql` | SQL-only native quantile and interval selection |
| `examples/` | SQL and HTTP requests using synthetic data |
| `tests/` | Unit tests, HTTP smoke, and SQL assertions |

## SQL interface

```sql
aiForecast(values, horizon)
aiForecastMultivariate(targets, horizon, past_covariates, future_covariates)
aiBacktest(values, options_json)
aiDetectAnomalies(values, options_json)
aiDetectAnomaliesMultivariate(targets, options_json)  -- Kumo-Anomaly only
```

`values` is `Array(Float64)`; `horizon` is `UInt32`. Forecast output is an array
of named tuples `(expected, lower_bound, upper_bound, quantiles)`, one tuple per
future step. `quantiles` is `Array(Tuple(level Float64, value Float64))` and contains
all native levels returned by the same model call: nine levels (q10 through q90)
for TimesFM, or 21 for Timestral (q1, q5, q10 through q90 in steps of five, q95, q99).
Chronos-3 returns 103 levels: every percentile from 1 to 99, plus 0.1%, 0.5%, 99.5%, and 99.9%.
The convenience fields remain the median and q10/q90 for all three models.
For Kumo, `expected` is the point forecast, both bounds are `NULL`, and `quantiles` is empty.
**Type change:** `aiForecast` now declares both bounds as `Nullable(Float64)` for all backends.
The arguments, `expected Float64`, quantile array type, and `aiForecastMultivariate` signature are unchanged.

Given one forecast step `point`, `aiForecastQuantile(point, 0.8)` selects q80.
`aiForecastInterval(point, 0.6)` returns named q20/q80 bounds for a nominal 60%
interval. Use `arrayMap(p -> aiForecastQuantile(p, 0.8), forecast)` to select a
trajectory from a stored or returned forecast array. Neither helper makes a model
request. They require native levels and reject unsupported requests, including a
95% interval; there is no interpolation, extrapolation, or implicit calibration.
Timestral additionally supports native 90% (q5/q95) and 98% (q1/q99) intervals;
95% coverage still requires unavailable q2.5/q97.5 and is rejected.
The helpers use a small numerical tolerance when matching levels so arithmetic
such as `(1 - 0.8) / 2` can select q10.

Multivariate inputs are `Array(Array(Float64))`: one inner array per target or
covariate channel. All history channels have the same length. Known-future
covariates must cover history **plus** the forecast horizon. The result contains
one forecast array per target. For no covariates, use
`CAST([], 'Array(Array(Float64))')` for each absent covariate argument.

Anomaly output is aligned to the input history and contains
`(expected, lower_bound, upper_bound, anomaly_score, is_anomaly)`. Options are a JSON
string; use `'{}'` for defaults. For TimesFM, Timestral, and Chronos-3 the options are:

| Option | Default | Meaning |
|---|---|---|
| `warmup` | 32 | Initial context-only observations, minimum 8 |
| `horizon` | 16 | Number of observations forecast in each held-out window |
| `score_last_n` | 0 | Score only the last N observations; 0 scores all after warmup |
| `threshold` | 1.0 | Flag scores strictly greater than this positive value |
| `past_covariates` | `[]` | Feature arrays available only before each scored window |
| `future_covariates` | `[]` | Feature arrays known in advance, including the scored window |

`score_last_n` selects which observations receive scores; it does not truncate
the preceding model history. Covariates are nested numeric arrays, with one
inner array per feature and the same length as `values`. The service supplies
past-only features through each forecast origin and known-future features
through the end of that scored window. Held-out target values are not model
inputs. The function returns one flat array of anomaly tuples.

SQL can build covariate options with `toJSONString` on a named tuple; see
the calendar-aware request in `tests/smoke.sql`.

The bounds are q10 and q90: a **nominal 80% prediction interval**, not a calibrated
confidence guarantee. The anomaly score divides the absolute forecast error by
the distance from the median to the corresponding interval bound, with a numerical
floor. It is **not a probability**. Threshold 1 tests the nominal interval and is
not a calibrated alert threshold. Unscored positions have null predictions and
scores, with false flags; they were not evaluated as normal.
Anomaly output does not include the forecast quantile array. Its q10/q90 reference
and score threshold remain fixed independently of forecast interval selection.

SQL owns ordering, aggregation, timezones, regular sampling, and gap filling. The
model receives numbers, not timestamps. Independent series belong in separate UDF
rows; related targets can share a multivariate input. A failed inference fails the
query instead of returning apparently normal scores.

### Does the model beat a simple baseline?

`aiBacktest` returns one named tuple per series. For hourly data, compare three
one-day forecasts against repeating the previous day. This example assumes
`hourly` has exactly one row per service per hour, with no gaps. The query
keeps the latest 8,192 observations per service and skips services with fewer
than 96. This leaves at least 24 hours of history before the three 24-hour
forecast windows.

```sql
WITH recent AS
(
    SELECT service, hour, value
    FROM hourly
    ORDER BY service, hour DESC
    LIMIT 8192 BY service
)
SELECT service, score.mae, score.baseline_mae, score.windows_won,
       round(100 * score.mae_skill, 1) AS mae_reduction_pct
FROM
(
    SELECT service, aiBacktest(
        arrayMap(p -> p.2, arraySort(p -> p.1, groupArray((hour, value)))),
        '{"horizon":24,"windows":3,"season_length":24}'
    ) AS score
    FROM recent
    GROUP BY service
    HAVING count() >= 96
)
SETTINGS max_threads = 1;
```

[Run the self-contained example](examples/backtest.sql) to compare a growing
series with one that repeats exactly every day. A positive `mae_skill` means
the model reduced mean absolute error. A negative value favors the baseline.
If the baseline was perfect, compare the two MAEs directly.

Use `'{}'` for defaults. All lengths count observations.

| Option | Default | Meaning |
|---|---|---|
| `horizon` | 16 | Steps predicted together per window, 1–256 |
| `windows` | 3 | Number of full, non-overlapping windows at the end of the series, 1–128 |
| `season_length` | 1 | Repeat this many observations immediately preceding each window. Use 1 for the last value, 7 for weekly seasonality on daily data. |
| `past_covariates`, `future_covariates` | `[]` | Feature arrays aligned with the complete input, as for historical anomaly scoring |

The first forecast uses all observations before the final `windows * horizon`
points. This initial history must contain at least `max(8, season_length)` points.
Each subsequent forecast adds the actual observations from the previous window
to its history. Only known-future features can extend into the window being
scored. Supply only information available at forecast time. The baseline repeats
the same historical season throughout each window, even for longer horizons.

The result includes `model`, `model_revision`, `horizon`, `windows`, `season_length`,
and `points` (the number scored). Errors are pooled over all scored points.

| Field | Interpretation |
|---|---|
| `mae`, `rmse`, `baseline_mae`, `baseline_rmse` | Mean absolute and root mean squared errors in the series' units |
| `wape_pct`, `baseline_wape_pct` | 100 × sum of absolute errors / sum of absolute actuals, or NULL for an all-zero holdout |
| `mae_skill` | 1 − model MAE / baseline MAE, or NULL when baseline MAE is zero |
| `windows_won` | Number of windows with strictly lower model MAE |
| `coverage_80` | Fraction of actuals inside the inclusive q10–q90 bounds, or NULL for Kumo-Forecast |
| `inference_ms` | Total time in milliseconds for model calls and output checks, excluding HTTP and SQL |

Each window uses one call to the selected forecaster. Start with a few windows
on CPU. To compare models, rerun on the same observations and options after
switching models. Kumo-Forecast accepts no covariates. Kumo-Anomaly cannot
forecast and rejects backtests.

## HTTP API

The model service listens on `http://127.0.0.1:8091`. All inference routes require a bearer key:

```text
POST /v1/timeseries/forecast
POST /v1/timeseries/backtest
POST /v1/timeseries/anomalies
```

```sh
curl --fail-with-body -sS http://127.0.0.1:8091/v1/timeseries/forecast \
  -H 'Authorization: Bearer local-evaluation-only' \
  -H 'Content-Type: application/json' \
  --data-binary @examples/forecast.json
```

Each `inputs` entry has `targets` shaped `[target][history_step]`, plus optional
`past_covariates` and `future_covariates`. The required `model` field must match
the server's startup selection: `"timesfm-3.0"`, `"timestral-209m"`, `"chronos-3"`, `"kumo-forecast"`, or `"kumo-anomaly"`.
Kumo-Forecast accepts one target per input and no covariates on `/forecast`. It returns
the same prediction fields, with `null` bounds and an empty quantile vector at each step;
`quantile_levels` and `interval_quantiles` are empty arrays.
For Timestral or Chronos-3, replace the model value in `examples/forecast.json` when making
a direct HTTP request. The other request and response fields are unchanged.
For anomaly and backtest requests, known-future covariates cover the submitted history only.

For `/backtest`, send one target per input. Put `horizon`, `windows`, and
`season_length` at the top level and optional covariates inside each input.
Each `predictions` entry holds the metrics for the corresponding input.
The response includes `model`, `model_revision`, and `usage` at the top level.

```json
{"model":"timesfm-3.0","horizon":2,"windows":2,"season_length":2,
 "inputs":[{"targets":[[1,2,1,2,1,2,1,2,2,4,3,-1]]}]}
```

For `/anomalies`, scoring options (`score_last_n`, `warmup`, `horizon`, and `threshold`) use the
same names as the SQL JSON options and go at the request top level. Covariates
belong inside each `inputs` entry. The point forecast and bounds are
`[target][step]` matrices.
Forecast predictions also include `quantile_levels` and a numeric `quantiles`
array shaped `[target][step][quantile]`. Anomaly predictions retain their original
shape and do not expose the quantile cube. Responses identify the exact
checkpoint revision and count model calls and numerical input/output values.

`GET /healthz` requires no key and becomes available after model loading. Invalid
requests return 400, bad credentials 401, oversized bodies 413, and concurrent
model calls 429. Responses exceeding 4 MiB also return 413; reduce the number of
inputs, targets, or horizon if this occurs. There are no automatic retries. The UDF waits up to 190 seconds
per HTTP request. Large historical-scoring jobs can exceed that timeout on CPU.

## Configuration and security

Defaults are enough for the quick start. To change keys or host ports:

```sh
cp .env.example .env
chmod 600 .env
# Edit .env, then recreate the services:
docker compose up -d --wait --wait-timeout 1200
```

`.env` is ignored by Git and excluded from Docker builds. Compose gives the same
service key to the UDF and model server. Credentials do not go in SQL. If you change
the key, update the HTTP examples accordingly. `MODEL_PORT` and `CLICKHOUSE_PORT`
change host ports without changing communication inside the Compose network.

Only loopback ports are published. ClickHouse uses its default user without a
password for this isolated local demo; the model uses a known development key.
**Do not expose these ports to a network, use real sensitive data, or treat this
as a production security boundary.** Other local users/processes can reach them.
There is no TLS, rate limiter, monetary budget enforcement, or production auth.

The service limits requests to 16 inputs, 8 total channels per input, 8–8,192
historical steps, a horizon of 1–256, 131,072 submitted values, 128 historical
windows, and 2,097,152 context-value work units. Request bodies are bounded to
4 MiB; the UDF also bounds response reads to 4 MiB. Only one inference request
runs at a time. These are demo limits, not the model's advertised capacity.

The checkpoint pin defaults to `43046b85ec22d584a13f8098c2ed39c889e129c2`.
Changing `TIMESFM_REVISION` requires another full 40-character commit SHA, a
compatible checkpoint, and a review of its license. The checkpoint is downloaded
from Hugging Face; weights are not included in this repository or its images.
Timestral defaults to checkpoint revision `9874d252ab0aae16f7f7c999f98f98d6ad7d8365`
from `mistralai/Timestral-209M`, controlled by `TIMESTRAL_REVISION` with the same
full-SHA validation. Its inference package is pinned separately to source commit
`a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`. Only the selected checkpoint is
downloaded. Both adapters disable non-negative clipping and symmetric averaging,
preserving support for signed series without an extra mirrored inference pass.

## Run the model on the host instead

For development, install [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13:

```sh
uv sync --frozen
export TIMESFM_REVISION=43046b85ec22d584a13f8098c2ed39c889e129c2
export TIMESFM_DEVICE=cpu
export TIMESERIES_API_KEY=local-evaluation-only
uv run --frozen python server/serve.py
```

For Timestral instead (after reviewing its weight license):

```sh
export TIMESTRAL_REVISION=9874d252ab0aae16f7f7c999f98f98d6ad7d8365
export TIMESTRAL_DEVICE=cpu
export TIMESERIES_API_KEY=local-evaluation-only
uv run --frozen python server/serve.py --model timestral-209m
```

For Chronos-3 on the host, set `TIMESERIES_API_KEY` as above and run:

```sh
export CHRONOS_REVISION=807c03969daac1d7048aa2af2b7dadcee11d4747
uv run --frozen python server/serve.py --model chronos-3
```

Use `--model timesfm-3.0` to select TimesFM explicitly, or `--help` to list
choices. The host server selects its model only through this argument; it does
not read `TIMESERIES_MODEL`. Set `TIMESERIES_MODEL` to the matching name in any
separately launched UDF client or smoke-test process. `TIMESFM_DEVICE`, `TIMESTRAL_DEVICE`, and
`CHRONOS_DEVICE` configure their respective host adapters; Compose uses CPU.

For Kumo on the host, set `TIMESERIES_API_KEY` as above and run:

```sh
export KUMO_REVISION=402caa11b7ff585141e912c6743026141f648892
uv run --project server/kumo_forecast_runtime --python 3.12 --frozen python server/serve.py --model kumo-forecast
```

`KUMO_DEVICE` defaults to `cpu`. Only select a trusted Kumo revision: the loader
reads a serialized `standardizer.pkl` from the same pinned snapshot as the weights.

This starts the model server only, on loopback port 8091. It does not start or
reconfigure ClickHouse. The default Compose path runs both components together.
Linux installs use CPU-only PyTorch wheels; this lockfile is for CPU evaluation,
not a CUDA deployment. On macOS, the native PyTorch package also runs on CPU here.

## Tests

Unit tests do not download pretrained weights. They test the adapters and startup
selection, including real Timestral and Chronos pipelines initialized with synthetic weights:

```sh
uv run --frozen python tests/run.py
```

Against the running Compose stack, verify the actual model and UDF HTTP client:

```sh
docker compose exec -T model python smoke.py
```

Or run the same checks from the host:

```sh
PYTHONPATH=clickhouse uv run --frozen python tests/smoke.py
```

The host command uses port 8091 and key `local-evaluation-only` by default. Override
`TIMESERIES_URL`, `TIMESERIES_API_KEY`, and `TIMESERIES_MODEL` for custom settings;
it does not load `.env`. For Timestral, set `TIMESERIES_MODEL=timestral-209m`.
Then run the end-to-end SQL assertions:

```sh
docker compose exec -T clickhouse clickhouse-client --multiquery < tests/smoke.sql
docker compose exec -T -e TIMESERIES_CLICKHOUSE_URL=http://127.0.0.1:8123 clickhouse python3 - < tests/check_helpers.py
```

The SQL smoke is for TimesFM, Timestral, and Chronos-3; on either Kumo model use the Python
smoke or the corresponding SQL example above. The SQL smoke prints seven zeroes on success. It checks backtests, forecasts, native quantile
and interval selection, multivariate
forecasts with covariates, trailing anomaly scoring, historical scoring, and
anomaly scoring with past-only and known-future features.
These are functional checks, not accuracy or performance benchmarks. GitHub
Actions runs unit tests and validates Compose configuration without downloading
model weights.

If you update an existing demo, rebuild the images and register the SQL helpers
in its existing database volume:

```sh
docker compose up --build -d --wait --wait-timeout 1200
docker compose exec -T clickhouse clickhouse-client --multiquery < clickhouse/helpers.sql
```

Do not delete the volume to update the executable UDF: its script is installed
outside the data directory, so rebuilding the image updates the code. Helper SQL
runs automatically only on first database initialization. Forecast tuples have
four fields; named median and q10/q90 fields retain their meanings, but positional
consumers must account for the quantile array.

## Stop and troubleshoot

```sh
docker compose logs -f model
docker compose ps
docker compose down
```

`down` keeps ClickHouse data and cached weights. `docker compose down --volumes`
deletes both volumes permanently; use it only when you want to discard that data
and download the checkpoint again next time.

If a port is in use, choose other host ports in `.env`. For out-of-memory errors,
increase Docker's memory allocation and reduce history length or target count.
For slow first starts, check Docker's access to PyPI, the PyTorch CPU wheel index,
and Hugging Face. For UDF failures, inspect `docker compose logs model clickhouse`.

## License

The demo code is MIT-licensed; see [LICENSE](LICENSE). TimesFM, PyTorch, ClickHouse,
and other dependencies retain their own licenses. In particular, the TimesFM 3.0
checkpoint's non-commercial, non-production terms apply independently. Timestral's
inference code is Apache-2.0-licensed, while its weights have the separate Modified
MIT terms linked above. This demo does not register
functions in ClickHouse Cloud.
