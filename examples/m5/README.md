# Kumo vs. TimesFM and Timestral on M5 store sales

The comparison reproduces the [blog's forecasting example](https://clickhouse.com/blog/clickhouse-time-series-foundation-models#forecasting-daily-sales) on CPU. The runner selects `p.expected` from `aiForecast` for every model. The input was 730 ordered daily unit totals per store, ending March 27, 2016. Each of ten stores was forecast independently for March 28–April 24. No holdout sales, calendar features, clipping, or per-store training were used. For Kumo the effective context is its last 512 observations; the 28-day horizon fits in one native forward pass. This evaluates the released `run8_best_model_cr.pt` in direct point-forecast mode, not retrieval-enhanced DARR.

| Method | Blog window MAE (units) | RMSE (units) | WAPE | Three-window WAPE |
|---|---:|---:|---:|---:|
| TimesFM 3.0 (median) | 250.77 | 338.56 | 5.93% | 7.17% |
| Timestral-209M (median) | 257.78 | 342.94 | 6.10% | 7.17% |
| Four-week weekday mean | 313.98 | 426.85 | 7.43% | 8.53% |
| Repeat last week | 454.22 | 643.28 | 10.75% | 11.03% |
| Kumo-Forecast | 752.91 | 977.67 | 17.81% | 16.95% |

All metrics are pooled over store-days, without rounding individual forecasts. WAPE is total absolute error divided by total observed sales. The last column also includes the 28-day windows starting February 1 and February 29 (840 points in total; 280 in the blog window). Kumo's WAPE was 16.63%, 16.40%, and 17.81% respectively. The TimesFM rerun reproduced the original evaluation's pooled MAE of 301.65 units and WAPE of 7.17%.

![Observed sales and point forecasts for CA_1 in the blog holdout](ca1-holdout.png)

Kumo missed the weekend rise. Across all ten stores in the blog window, observed sales averaged 3,828 units on weekdays and 5,226 on weekends; Kumo predicted 4,084 and 3,894, respectively. These are ten aggregate retail series, not the official hierarchical M5 benchmark or a general ranking of model quality. Public-series pretraining overlap is unknown. No interval or anomaly metrics were calculated.

## Reproduce

Use the repository's default checkpoint pins (`.env.example`), Python 3.11+ and a `clickhouse` binary with `local` support on your PATH. The measured run used ClickHouse Local 26.12.1.1561 on Apple silicon, CPU inference, and `timecopilot-kumo-forecast==0.1.0`. Kumo weights and scaler came from `nvidia/Kumo-Forecast@402caa11b7ff585141e912c6743026141f648892`. Review the [M5 dataset terms](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and each model's license first. From the repository root:

```sh
curl -fL https://raw.githubusercontent.com/Nixtla/m5-forecasts/72b8e7fd3b565b3c538adcb1d1a05117d8562d7e/datasets/m5.zip -o /tmp/m5.zip
export TIMESERIES_API_KEY=local-evaluation-only  # match the model service
for model in kumo-forecast timesfm-3.0 timestral-209m; do
  TIMESERIES_MODEL="$model" docker compose up --build -d --wait --wait-timeout 1200 model || break
  python3 examples/m5/compare_points.py /tmp/m5.zip --model "$model" --points "/tmp/$model.csv" || break
done
uv run --no-project --with matplotlib python examples/m5/plot_points.py \
  /tmp/kumo-forecast.csv /tmp/timesfm-3.0.csv /tmp/timestral-209m.csv /tmp/ca1-holdout.png
```

The runner verifies the archive checksum, sums the 30,490 item/store series by store, then feeds **only the history** to a temporary ClickHouse Local instance using the repository's UDF definition. It scores SQL predictions against held-out actuals and prints one JSON metrics record per window plus the pooled result. `--points` is optional and won't overwrite existing CSVs. For an already-running model server, skip the Compose step; set `TIMESERIES_URL` if it isn't at `http://127.0.0.1:8091`.
