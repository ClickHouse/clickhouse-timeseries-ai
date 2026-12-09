"""Load only the selected, pinned checkpoint when the server starts."""

import os
import re

from engine import Engine

PREFIXES = {"timesfm-3.0": "TIMESFM", "timestral-209m": "TIMESTRAL", "kumo-forecast": "KUMO",
            "kumo-anomaly": "KUMO_ANOMALY", "chronos-3": "CHRONOS"}
MODEL_NAMES = tuple(PREFIXES)


def load_engine(model_name="timesfm-3.0"):
    if model_name not in MODEL_NAMES:
        raise ValueError("unsupported model")
    prefix = PREFIXES[model_name]
    revision = os.environ.get(prefix + "_REVISION", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{prefix}_REVISION must pin a 40-character Hugging Face commit SHA")

    if model_name == "kumo-anomaly":
        from kumo_anomaly import ReconstructionEngine
        return ReconstructionEngine.load(revision)

    device = os.environ.get(prefix + "_DEVICE", "cpu")
    if model_name == "chronos-3":
        from chronos import Chronos3Pipeline

        pipeline = Chronos3Pipeline.from_pretrained(
            "amazon/chronos-3-small", revision=revision, device_map=device,
        )
        return Engine(ChronosModel(pipeline), revision, model_name)

    if model_name == "kumo-forecast":
        from nvidia_forecast import KumoModel
        return Engine(KumoModel.load(revision, device), revision, model_name)

    if model_name == "timestral-209m":
        from timestral import TimestralForecaster

        forecaster = TimestralForecaster.from_pretrained(
            "mistralai/Timestral-209M", revision=revision, device=device,
        )
        return Engine(TimestralModel(forecaster), revision, model_name)

    from timesfm3 import ModelConfig, TimesFM3Evaluator

    config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        revision=revision,
        per_core_batch_size=4,
        device=device,
    )
    return Engine(TimesFMModel(TimesFM3Evaluator(config)), revision)


class ChronosModel:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, item, horizon):
        import numpy as np

        target = np.asarray(item["targets"], dtype=np.float32)
        past = {f"past_{i}": np.asarray(row, dtype=np.float32)
                for i, row in enumerate(item.get("past_covariates", []))}
        future = {}
        for i, row in enumerate(item.get("future_covariates", [])):
            # Chronos matches a known feature's history and forecast by name.
            values = np.asarray(row, dtype=np.float32)
            past[f"known_{i}"] = values[:target.shape[1]]
            future[f"known_{i}"] = values[target.shape[1]:]

        forecast, = self.pipeline.predict(
            [{"target": target, "past_covariates": past, "future_covariates": future}],
            prediction_length=horizon, symmetric_averaging=False, clip_nonnegative=False,
            snap_integers=False,
        )
        # Chronos: [target, quantile, step]; service: [target, step, quantile].
        quantiles = forecast.transpose(1, 2)
        levels = self.pipeline.quantiles
        return {
            "expected": quantiles[:, :, levels.index(0.5)].tolist(),
            "lower_bound": quantiles[:, :, levels.index(0.1)].tolist(),
            "upper_bound": quantiles[:, :, levels.index(0.9)].tolist(),
            "quantile_levels": levels,
            "quantiles": quantiles.tolist(),
        }


class TimesFMModel:
    def __init__(self, forecaster):
        self.forecaster = forecaster

    def predict(self, item, horizon):
        import numpy as np

        def optional(name):
            rows = item.get(name)
            return [np.asarray(rows, dtype=np.float32)] if rows else None

        outputs = list(self.forecaster.predict_batch(
            contexts=[np.asarray(item["targets"], dtype=np.float32)],
            horizon=horizon,
            past_only_covariates=optional("past_covariates"),
            past_future_covariates=optional("future_covariates"),
            return_quantiles=True,
            make_positive=False,
            sort_quantiles=True,
            use_symmetric_averaging=False,
        ))
        quantiles = np.asarray(outputs[0].quantiles)
        if quantiles.ndim == 2:
            quantiles = quantiles[None, :, :]
        return {
            "expected": quantiles[:, :, 4].tolist(),
            "lower_bound": quantiles[:, :, 0].tolist(),
            "upper_bound": quantiles[:, :, 8].tolist(),
            "quantile_levels": [i / 10 for i in range(1, 10)],
            "quantiles": quantiles.tolist(),
        }


class TimestralModel:
    def __init__(self, forecaster):
        self.forecaster = forecaster

    def predict(self, item, horizon):
        import numpy as np

        def optional(name):
            rows = item.get(name)
            return np.asarray([rows], dtype=np.float32) if rows else None

        forecast = self.forecaster.forecast(
            context=np.asarray([item["targets"]], dtype=np.float32),
            prediction_length=horizon,
            past_covariates=optional("past_covariates"),
            known_covariates=optional("future_covariates"),
            symmetric_averaging=False,
            clip_nonnegative=False,
        )
        # Timestral returns a torch tensor, possibly on a GPU, with a batch axis.
        quantiles = forecast.quantiles.detach().cpu().numpy()[0]
        levels = list(forecast.quantile_levels)
        return {
            "expected": quantiles[:, :, levels.index(0.5)].tolist(),
            "lower_bound": quantiles[:, :, levels.index(0.1)].tolist(),
            "upper_bound": quantiles[:, :, levels.index(0.9)].tolist(),
            "quantile_levels": levels,
            "quantiles": quantiles.tolist(),
        }
