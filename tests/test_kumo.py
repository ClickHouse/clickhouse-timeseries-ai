import os
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from engine import Engine
from model import KumoModel, load_engine


class KumoTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.forecast.return_value = np.array([[2.25, 3.]])
        self.engine = Engine(KumoModel(self.backend), 'a' * 40, 'kumo-forecast')
        self.body = dict(model='kumo-forecast', horizon=2, inputs=[dict(targets=[[1] * 8])])

    def test_loader_uses_only_pinned_local_artifacts(self):
        with patch.dict(os.environ, {'KUMO_REVISION': 'a' * 40}, clear=True), patch.dict(
                sys.modules, {'kumo_forecast': Mock()}), patch('huggingface_hub.snapshot_download') as fetch:
            load_engine('kumo-forecast')
            fetch.assert_called_once_with('nvidia/Kumo-Forecast', revision='a' * 40,
                                          allow_patterns=['run8_best_model_cr.pt', 'standardizer.pkl'])
            sys.modules['kumo_forecast'].load_kumo_forecast.assert_called_once_with(
                repo_id=fetch.return_value, device='cpu', local_files_only=True)

    def test_point_only(self):
        with self.assertRaisesRegex(ValueError, 'anomaly scoring'):
            self.engine.run(self.body, 'anomalies')
        self.backend.forecast.assert_not_called()
        result = self.engine.run(self.body, 'forecast')
        self.assertEqual(result['predictions'], [{'expected': [[2.25, 3.]], 'lower_bound': [[None, None]],
            'upper_bound': [[None, None]], 'quantile_levels': [], 'quantiles': [[[], []]]}])
        self.assertEqual(result['interval_quantiles'], [])
        self.backend.forecast.assert_called_once_with([[1]*8], h=2)

    def test_unsupported_inputs(self):
        for item in (dict(targets=[[1]*8]*2), dict(targets=[[1]*8], past_covariates=[[2]*8]),
                     dict(targets=[[1]*8], future_covariates=[[2]*10])):
            with self.assertRaisesRegex(ValueError, 'one target and no covariates'):
                self.engine.run({**self.body, 'inputs': [item]}, 'forecast')
        self.backend.forecast.assert_not_called()

    def test_malformed_output(self):
        for values in ([[3.]], [[np.nan, 0]], [[np.inf, 0]], [[1, 2], [1, 2]]):
            self.backend.forecast.return_value = np.array(values)
            with self.assertRaisesRegex(RuntimeError, 'invalid point forecast'):
                self.engine.run(self.body, 'forecast')
