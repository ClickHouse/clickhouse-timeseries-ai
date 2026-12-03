"""NVIDIA's retrospective, joint reconstruction scorer (not a forecaster)."""

import math
from pathlib import Path

from engine import integer, matrix


class ReconstructionEngine:
    model_name = "kumo-anomaly"

    def __init__(self, detect, revision):
        self.detect = detect
        self.revision = revision

    @classmethod
    def load(cls, revision):
        import pandas as pd
        from huggingface_hub import snapshot_download
        from sdk.anomaly_analysis import perform_anomaly_analysis_with_diffusion

        files = ["final_model.pth", "curriculum_medium.yaml"]
        folder = Path(snapshot_download("nvidia/Kumo-Anomaly", revision=revision, allow_patterns=files))
        weights, config = (folder / name for name in files)

        def detect(targets, strategy):
            # Upstream falls back to downloading from main if a path is absent.
            if not (weights.is_file() and config.is_file()):
                raise RuntimeError("pinned Kumo-Anomaly files missing")
            frame = pd.DataFrame({f"signal_{i}": values for i, values in enumerate(targets)})
            try:
                result = perform_anomaly_analysis_with_diffusion(frame, threshold_strategy=strategy,
                    model_path=weights, model_config_path=config, nsample=3)
            except ValueError as exc:
                # Only our own validation messages are safe to return as HTTP 400s.
                raise RuntimeError("Kumo-Anomaly inference failed") from exc
            return result["MAE"].tolist(), result["Anomaly"].tolist()

        return cls(detect, revision)

    def run(self, body, operation):
        if operation != "anomalies":
            raise ValueError("kumo-anomaly supports anomaly detection only")
        if not isinstance(body, dict) or body.get("model") != self.model_name:
            raise ValueError("model must be kumo-anomaly")
        if body.keys() - {"model", "inputs", "threshold_strategy"}:
            raise ValueError("kumo-anomaly accepts only model, inputs and threshold_strategy")
        strategy = body.get("threshold_strategy", "scs")
        if strategy not in ("scs", "macs"):
            raise ValueError("threshold_strategy must be scs or macs")
        inputs = body.get("inputs")
        if not isinstance(inputs, list) or len(inputs) != 1:
            raise ValueError("provide one input per reconstruction request")
        item = inputs[0]
        if not isinstance(item, dict) or item.keys() != {"targets"}:
            raise ValueError("provide only observed targets; covariates are not supported")
        targets = matrix(item["targets"], "targets", required=True)
        size = integer(len(targets[0]), "reconstruction history length", 100, 500)
        scores, flags = self.detect(targets, strategy)
        if (len(scores) != size or len(flags) != size or any(not math.isfinite(x) or x < 0 for x in scores)
                or any(f not in (0, 1) for f in flags)):
            raise RuntimeError("invalid Kumo-Anomaly output")
        # One joint score series, never one copy per input signal. No forecast was made.
        prediction = {k: [[None] * size] for k in ("expected", "lower_bound", "upper_bound")}
        prediction.update(anomaly_score=[scores], is_anomaly=[[bool(f) for f in flags]])
        return {"model": self.model_name, "model_revision": self.revision, "operation": operation,
                "scoring_method": "reconstruction_mae", "threshold_strategy": strategy,
                "interval_quantiles": [], "predictions": [prediction],
                "usage": {"model_calls": 1, "input_values": size * len(targets), "output_values": size}}
