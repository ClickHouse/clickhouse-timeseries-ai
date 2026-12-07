FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
COPY server/kumo_anomaly_runtime/pyproject.toml server/kumo_anomaly_runtime/uv.lock ./server/kumo_anomaly_runtime/
COPY server/kumo_forecast_runtime/pyproject.toml server/kumo_forecast_runtime/uv.lock ./server/kumo_forecast_runtime/
ARG MODEL_NAME=timesfm-3.0
RUN case "$MODEL_NAME" in \
    chronos-3) uv sync --frozen --no-dev --extra chronos ;; \
    kumo-anomaly) apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev linux-libc-dev \
      && UV_PROJECT_ENVIRONMENT=/app/.venv uv sync --project server/kumo_anomaly_runtime --frozen --no-dev ;; \
    kumo-forecast) UV_PROJECT_ENVIRONMENT=/app/.venv uv sync --project server/kumo_forecast_runtime --frozen --no-dev ;; \
    *) uv sync --frozen --no-dev ;; esac
COPY server/ ./server/
COPY clickhouse/udf.py tests/smoke.py ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "server/serve.py"]
