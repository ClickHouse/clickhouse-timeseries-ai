"""Bounded forecasting and causal historical scoring for the evaluation API."""

import math
from time import perf_counter

MODEL = "timesfm-3.0"
MAX_POINTS = 8192
MAX_HORIZON = 256
MAX_INPUTS = 16
MAX_CHANNELS = 8
MAX_VALUES = 131072
MAX_WINDOWS = 128
MAX_WORK = 2097152


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def matrix(value, name, length=None, required=False):
    if not isinstance(value, list) or len(value) > MAX_CHANNELS:
        raise ValueError(f"{name} must be an array of at most {MAX_CHANNELS} channels")
    if required and not value:
        raise ValueError(f"{name} must contain at least one channel")
    for channel in value:
        if not isinstance(channel, list) or not channel or len(channel) > MAX_POINTS + MAX_HORIZON:
            raise ValueError(f"{name} channels must be nonempty bounded arrays")
        if length is None:
            length = len(channel)
        if len(channel) != length:
            raise ValueError(f"{name} channels have an incorrect length")
        if any(type(x) not in (int, float) or abs(x) > 1e20 or not math.isfinite(x) for x in channel):
            raise ValueError(f"{name} values must be finite numbers with magnitude at most 1e20")
    return value


def validate(body, operation, model_name=MODEL):
    if not isinstance(body, dict) or body.get("model") != model_name:
        raise ValueError(f"model must be {model_name}")
    allowed = {"model", "inputs", "horizon"}
    if operation == "anomalies":
        allowed |= {"score_last_n", "warmup", "threshold"}
    elif operation == "backtest":
        allowed |= {"windows", "season_length"}
    if set(body) - allowed:
        raise ValueError("unknown request field")
    horizon = integer(body.get("horizon", 16), "horizon", 1, MAX_HORIZON)
    inputs = body.get("inputs")
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= MAX_INPUTS:
        raise ValueError(f"inputs must contain 1 to {MAX_INPUTS} series")
    count = work = windows = 0
    season_length = None
    if operation == "backtest":
        season_length = integer(body.get("season_length", 1), "season_length", 1, MAX_POINTS)
        last = horizon * integer(body.get("windows", 3), "windows", 1, MAX_WINDOWS)
        warmup = max(8, season_length)
    else:
        warmup = integer(body.get("warmup", 32), "warmup", 8, MAX_POINTS - 1)
        last = integer(body.get("score_last_n", 0), "score_last_n", 0, MAX_POINTS)
    threshold = body.get("threshold", 1.0)
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a finite positive number")
    validated = []
    for item in inputs:
        if not isinstance(item, dict) or set(item) - {"targets", "past_covariates", "future_covariates"}:
            raise ValueError("each input must contain targets and optional covariates")
        targets = matrix(item.get("targets"), "targets", required=True)
        size = len(targets[0])
        integer(size, "history length", 8, MAX_POINTS)
        past = matrix(item.get("past_covariates", []), "past_covariates", size)
        future_size = size + horizon if operation == "forecast" else size
        future = matrix(item.get("future_covariates", []), "future_covariates", future_size)
        channels = len(targets) + len(past) + len(future)
        if model_name == "kumo-forecast" and channels != 1:
            raise ValueError("kumo-forecast requires one target and no covariates per input")
        if channels > MAX_CHANNELS:
            raise ValueError(f"at most {MAX_CHANNELS} total channels per input")
        item_values = sum(len(c) for c in targets + past + future)
        count += item_values
        if operation == "forecast":
            work += item_values
            validated.append((item, size))
            continue
        if operation == "backtest":
            if len(targets) != 1:
                raise ValueError("backtest requires one target per input")
            if size - last < warmup:
                raise ValueError(f"backtest needs at least {warmup + last} observations "
                                 f"({warmup} initial history and {last} held out)")
        else:
            if size <= warmup:
                raise ValueError("history must be longer than warmup")
            if last and last > size - warmup:
                raise ValueError("score_last_n must leave at least warmup observations")
        start = size - last if last else warmup
        validated.append((item, start))
        for offset in range(start, size, horizon):
            work += offset * channels
            windows += 1
    if count > MAX_VALUES or work > MAX_WORK or windows > MAX_WINDOWS:
        raise ValueError("request exceeds the total values or forecast-window work limit")
    return validated, horizon, float(threshold), season_length


def check_prediction(prediction, channels, horizon, require_quantiles=False):
    for name in ("expected", "lower_bound", "upper_bound"):
        values = prediction[name]
        if len(values) != channels or any(len(c) != horizon for c in values):
            raise RuntimeError("model returned an incorrect prediction shape")
        if any(not math.isfinite(x) for c in values for x in c):
            raise RuntimeError("model returned a nonfinite prediction")
    for c in range(channels):
        for t in range(horizon):
            if not prediction["lower_bound"][c][t] <= prediction["expected"][c][t] <= prediction["upper_bound"][c][t]:
                raise RuntimeError("model returned unordered quantiles")
    if require_quantiles:
        levels = prediction.get("quantile_levels")
        if (not isinstance(levels, list) or not levels
                or any(type(q) not in (int, float) or not math.isfinite(q) or not 0 < q < 1 for q in levels)
                or any(a >= b for a, b in zip(levels, levels[1:]))
                or any(q not in levels for q in (0.1, 0.5, 0.9))):
            raise RuntimeError("model returned invalid quantile levels")
        quantiles = prediction.get("quantiles")
        if (not isinstance(quantiles, list) or len(quantiles) != channels
                or any(not isinstance(channel, list) or len(channel) != horizon for channel in quantiles)):
            raise RuntimeError("model returned an incorrect quantile shape")
        for c, channel in enumerate(quantiles):
            for t, values in enumerate(channel):
                if (not isinstance(values, list) or len(values) != len(levels)
                        or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
                    raise RuntimeError("model returned invalid quantile values")
                if any(a > b for a, b in zip(values, values[1:])):
                    raise RuntimeError("model returned unordered quantiles")
                for name, level in (("expected", 0.5), ("lower_bound", 0.1), ("upper_bound", 0.9)):
                    if prediction[name][c][t] != values[levels.index(level)]:
                        raise RuntimeError("model returned inconsistent quantile summaries")


def backtest_metrics(values, horizon, season_length, forecasts):
    """Compare full, trailing forecast windows against the same seasonal baseline."""
    errors, baseline_errors = [], []
    covered = wins = 0
    inference_ms = 0.0
    for offset, prediction, elapsed_ms in forecasts:
        inference_ms += elapsed_ms
        actual = values[offset:offset + horizon]
        # Repeat the last *observed* season, even when forecasting multiple seasons.
        season = values[offset - season_length:offset]
        expected = prediction["expected"][0]
        window_errors = [abs(y - p) for y, p in zip(actual, expected, strict=True)]
        naive_errors = [abs(y - season[t % season_length]) for t, y in enumerate(actual)]
        wins += math.fsum(window_errors) < math.fsum(naive_errors)
        errors.extend(window_errors)
        baseline_errors.extend(naive_errors)
        lower, upper = prediction["lower_bound"][0], prediction["upper_bound"][0]
        if lower[0] is None:
            covered = None
        else:
            covered += sum(lo <= y <= hi for lo, y, hi in zip(lower, actual, upper))

    points = len(errors)
    total = math.fsum(abs(y) for y in values[-points:])
    error, baseline = math.fsum(errors), math.fsum(baseline_errors)
    return {
        "horizon": horizon, "windows": points // horizon, "points": points,
        "season_length": season_length, "windows_won": wins,
        "mae": error / points, "rmse": math.sqrt(math.fsum(e * e for e in errors) / points),
        "wape_pct": 100 * error / total if total else None,
        "baseline_mae": baseline / points,
        "baseline_rmse": math.sqrt(math.fsum(e * e for e in baseline_errors) / points),
        "baseline_wape_pct": 100 * baseline / total if total else None,
        "mae_skill": 1 - error / baseline if baseline else None,
        "coverage_80": covered / points if covered is not None else None,
        "inference_ms": inference_ms,
    }


class Engine:
    def __init__(self, model, revision, model_name=MODEL):
        self.model = model
        self.revision = revision
        self.model_name = model_name

    def _predict(self, item, horizon, usage, *, require_quantiles=False):
        result = self.model.predict(item, horizon)
        channels = len(item["targets"])
        if self.model_name == "kumo-forecast":
            values = result["expected"]
            if len(values) != 1 or len(values[0]) != horizon or not all(map(math.isfinite, values[0])):
                raise RuntimeError("model returned an invalid point forecast")
            result.update(lower_bound=[[None] * horizon], upper_bound=[[None] * horizon],
                          quantile_levels=[], quantiles=[[[] for _ in range(horizon)]])
        else:
            check_prediction(result, channels, horizon, require_quantiles=require_quantiles)
        usage["model_calls"] += 1
        usage["input_values"] += sum(len(c) for rows in item.values() for c in rows)
        usage["output_values"] += channels * horizon
        return result

    def _historical_forecasts(self, item, start, horizon, usage):
        size = len(item["targets"][0])
        for offset in range(start, size, horizon):
            steps = min(horizon, size - offset)
            window = {"targets": [c[:offset] for c in item["targets"]]}
            for name in ("past_covariates", "future_covariates"):
                end = offset if name == "past_covariates" else offset + steps
                window[name] = [c[:end] for c in item.get(name, [])]
            before = perf_counter()
            prediction = self._predict(window, steps, usage)
            yield offset, prediction, (perf_counter() - before) * 1000

    def run(self, body, operation):
        if operation not in ("forecast", "anomalies", "backtest"):
            raise ValueError("unknown operation")
        point_only = self.model_name == "kumo-forecast"
        if point_only and operation == "anomalies":
            raise ValueError("kumo-forecast does not support anomaly scoring")
        inputs, horizon, threshold, season_length = validate(body, operation, self.model_name)
        predictions = []
        usage = {"model_calls": 0, "input_values": 0, "output_values": 0}
        for item, start in inputs:
            targets = item["targets"]
            channels, size = len(targets), len(targets[0])
            if operation == "forecast":
                result = self._predict(item, horizon, usage, require_quantiles=True)
            elif operation == "backtest":
                forecasts = self._historical_forecasts(item, start, horizon, usage)
                result = backtest_metrics(targets[0], horizon, season_length, forecasts)
            else:
                result = {name: [[None] * size for _ in targets] for name in ("expected", "lower_bound", "upper_bound", "anomaly_score")}
                result["is_anomaly"] = [[False] * size for _ in targets]
                for offset, pred, _ in self._historical_forecasts(item, start, horizon, usage):
                    steps = len(pred["expected"][0])
                    for c in range(channels):
                        for t in range(steps):
                            index = offset + t
                            for name in ("expected", "lower_bound", "upper_bound"):
                                result[name][c][index] = pred[name][c][t]
                            expected = pred["expected"][c][t]
                            observed = targets[c][index]
                            side = pred["upper_bound"][c][t] - expected if observed >= expected else expected - pred["lower_bound"][c][t]
                            scale = max(side, max(abs(expected), 1.0) * 1e-6)
                            score = abs(observed - expected) / scale
                            result["anomaly_score"][c][index] = score
                            result["is_anomaly"][c][index] = score > threshold
            predictions.append(result)
        return {
            "model": self.model_name,
            "model_revision": self.revision,
            "operation": operation,
            "interval_quantiles": [] if point_only else [0.1, 0.9],
            "predictions": predictions,
            "usage": usage,
        }
