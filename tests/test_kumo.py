import os
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import torch

from engine import Engine
from model_registry import load_engine
from nvidia_forecast import BACKBONE_REVISION, KumoModel


class KumoTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.return_value.forecast = torch.tensor([[[2.25, 3.]]])
        scaler = Mock(transform=lambda x: x, inverse=lambda x: x)
        self.engine = Engine(KumoModel(self.backend, scaler, 'cpu'), 'a' * 40, 'kumo-forecast')
        self.body = dict(model='kumo-forecast', horizon=2, inputs=[dict(targets=[[1] * 8])])

    def test_loader_uses_only_pinned_local_artifacts(self):
        sdk, backbone = Mock(), Mock()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'KUMO_REVISION': 'a' * 40}, clear=True), patch.dict(
                sys.modules, {'sdk.forecasting': sdk, 'backbone': backbone}), patch('torch.load') as weights, patch(
                'huggingface_hub.hf_hub_download') as config, patch('huggingface_hub.snapshot_download', return_value=tmp) as fetch:
            config.return_value = Path(tmp) / 'config.json'
            config.return_value.write_text('{}')
            load_engine('kumo-forecast')
            fetch.assert_called_once_with('nvidia/Kumo-Forecast', revision='a' * 40,
                                          allow_patterns=['run8_best_model_cr.pt', 'standardizer.pkl'])
            config.assert_called_once_with('AutonLab/MOMENT-1-large', 'config.json', revision=BACKBONE_REVISION)
            backbone.BackbonePipeline.return_value.load_state_dict.assert_called_once_with(weights.return_value, strict=True)

    def test_point_only(self):
        with self.assertRaisesRegex(ValueError, 'anomaly scoring'):
            self.engine.run(self.body, 'anomalies')
        self.backend.assert_not_called()
        result = self.engine.run(self.body, 'forecast')
        self.assertEqual(result['predictions'], [{'expected': [[2.25, 3.]], 'lower_bound': [[None, None]],
            'upper_bound': [[None, None]], 'quantile_levels': [], 'quantiles': [[[], []]]}])
        self.assertEqual(result['interval_quantiles'], [])
        mask = self.backend.call_args.kwargs['input_mask']
        self.assertEqual(mask.tolist(), [[0] * 504 + [1] * 8])

    def test_float64_scaler_output_reaches_model_as_float32(self):
        self.engine.model.scaler.transform = lambda x: x.astype('float64')
        self.engine.run(self.body, 'forecast')
        self.assertEqual(self.backend.call_args.kwargs['x_enc'].dtype, torch.float32)

    def test_point_only_backtest(self):
        body = dict(self.body, windows=2, inputs=[dict(targets=[[1] * 12])])
        result = self.engine.run(body, 'backtest')
        scores, = result['predictions']
        self.assertEqual(result['usage']['model_calls'], 2)
        self.assertEqual(scores['mae'], 1.625)
        self.assertIsNone(scores['coverage_80'])
        self.assertIsNone(scores['mae_skill'])
        self.assertEqual(result['interval_quantiles'], [])

    def test_rollout_keeps_padding_masked(self):
        self.backend.return_value.forecast = torch.ones(1, 1, 72)
        result = self.engine.run({**self.body, 'horizon': 75}, 'forecast')
        self.assertEqual(result['predictions'][0]['expected'], [[1.] * 75])
        self.assertEqual(self.backend.call_args.kwargs['input_mask'].tolist(), [[0]*432 + [1]*80])

    def test_unsupported_inputs(self):
        for item in (dict(targets=[[1]*8]*2), dict(targets=[[1]*8], past_covariates=[[2]*8]),
                     dict(targets=[[1]*8], future_covariates=[[2]*10])):
            with self.assertRaisesRegex(ValueError, 'one target and no covariates'):
                self.engine.run({**self.body, 'inputs': [item]}, 'forecast')
        self.backend.assert_not_called()

    def test_malformed_output(self):
        for values in ([[3.]], [[float('nan'), 0]], [[float('inf'), 0]], [[1, 2], [1, 2]]):
            self.backend.return_value.forecast = torch.tensor([values])
            with self.assertRaisesRegex(RuntimeError, 'invalid point forecast'):
                self.engine.run(self.body, 'forecast')
