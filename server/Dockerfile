FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
ARG MODEL_NAME=timesfm-3.0
RUN if [ "$MODEL_NAME" = kumo-forecast ]; then uv sync --frozen --no-dev --extra kumo; else uv sync --frozen --no-dev; fi
COPY server/ ./server/
COPY clickhouse/udf.py tests/smoke.py ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "server/serve.py"]
