"""Direct forecasting with the pinned NVIDIA Kumo-TS SDK; no retrieval context."""

import json
from pathlib import Path

CONTEXT, NATIVE_HORIZON = 512, 72
BACKBONE_REVISION = "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc"


class KumoModel:
    def __init__(self, model, scaler, device):
        self.model, self.scaler, self.device = model, scaler, device

    @classmethod
    def load(cls, revision, device):
        import torch
        from backbone import BackbonePipeline
        from huggingface_hub import hf_hub_download, snapshot_download
        from sdk.forecasting import _load_standardizer_artifact

        folder = Path(snapshot_download("nvidia/Kumo-Forecast", revision=revision,
                                        allow_patterns=["run8_best_model_cr.pt", "standardizer.pkl"]))
        config = hf_hub_download("AutonLab/MOMENT-1-large", "config.json", revision=BACKBONE_REVISION)
        # Equivalent to the SDK's build_model + Kumo checkpoint overlay, without
        # downloading base weights that the full Kumo state dict replaces.
        model = BackbonePipeline(json.loads(Path(config).read_text()), model_kwargs={
            'task_name': 'forecasting', 'seq_len': CONTEXT, 'forecast_horizon': NATIVE_HORIZON,
            'head_dropout': 0., 'use_cross_channel': True,
        })
        model.init()
        state = torch.load(folder / 'run8_best_model_cr.pt', map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return cls(model, _load_standardizer_artifact(str(folder / "standardizer.pkl")), device)

    def predict(self, item, horizon):
        import numpy as np
        import torch
        from torch.nn.functional import pad

        # The DataFrame API requires a full context. Use the same SDK model and
        # scaler, with an explicit observation mask for shorter ClickHouse arrays.
        history = np.asarray(item['targets'][0][-CONTEXT:], dtype=np.float32)
        x = torch.as_tensor(self.scaler.transform(history), dtype=torch.float32, device=self.device).reshape(1, 1, -1)
        mask = torch.ones((1, len(history)), device=self.device, dtype=torch.long)
        x, mask = (pad(t, (CONTEXT - len(history), 0)) for t in (x, mask))
        parts = []
        with torch.inference_mode():
            for start in range(0, horizon, NATIVE_HORIZON):
                block = self.model(x_enc=x, input_mask=mask).forecast[:, :, :min(NATIVE_HORIZON, horizon-start)]
                parts.append(block)
                if start + NATIVE_HORIZON < horizon:
                    x = torch.cat((x, block), dim=-1)[:, :, -CONTEXT:]
                    mask = pad(mask[:, block.shape[-1]:], (0, block.shape[-1]), value=1)
        points = torch.cat(parts, dim=-1)[0].cpu().numpy()
        return {"expected": self.scaler.inverse(points).tolist()}
