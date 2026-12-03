import json
import os
import unittest
from unittest.mock import Mock, patch

from kumo_anomaly import ReconstructionEngine
from model_registry import load_engine
from udf import evaluate


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.detect = Mock(return_value=([0.1] * 99 + [1.5], [0] * 99 + [1]))
        self.engine = ReconstructionEngine(self.detect, 'a' * 40)
        self.targets = [[0.] * 100, [2.] * 100]
        self.body = {'model': 'kumo-anomaly', 'inputs': [{'targets': self.targets}]}

    def test_joint_score_not_repeated_per_channel(self):
        result = self.engine.run(self.body, 'anomalies')
        self.detect.assert_called_once_with(self.targets, 'scs')
        self.assertEqual(result['scoring_method'], 'reconstruction_mae')
        self.assertEqual(result['interval_quantiles'], [])
        self.assertEqual(result['usage'], dict(model_calls=1, input_values=200, output_values=100))
        prediction = result['predictions'][0]
        self.assertEqual(prediction['anomaly_score'], [self.detect.return_value[0]])
        self.assertEqual(prediction['is_anomaly'], [[False] * 99 + [True]])
        for field in ('expected', 'lower_bound', 'upper_bound'):
            self.assertEqual(prediction[field], [[None] * 100])

    def test_reject_before_inference(self):
        for changes in ({'model': 'kumo-forecast'}, {'warmup': 32}, {'threshold': 1}, {'score_last_n': 10},
                        {'horizon': 7}, {'threshold_strategy': 'other'}, {'inputs': []},
                        {'inputs': self.body['inputs'] * 2}, {'inputs': [{'targets': [[1.] * 99]}]},
                        {'inputs': [{'targets': [[1.] * 501]}]}, {'inputs': [{'targets': [[1.] * 100, [1.]]}]},
                        {'inputs': [{'targets': self.targets, 'past_covariates': []}]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.engine.run({**self.body, **changes}, 'anomalies')
        with self.assertRaisesRegex(ValueError, 'anomaly detection only'):
            self.engine.run(self.body, 'forecast')
        with patch.dict(os.environ, {'KUMO_ANOMALY_REVISION': 'main'}), self.assertRaisesRegex(ValueError, 'pin'):
            load_engine('kumo-anomaly')
        self.detect.assert_not_called()

    def test_invalid_output_fails_closed(self):
        for scores, flags in [([0.] * 99, [0] * 100), ([float('nan')] * 100, [0] * 100),
                              ([0.] * 100, [0] * 99), ([0.] * 100, [2] * 100)]:
            self.detect.return_value = scores, flags
            with self.assertRaises(RuntimeError):
                self.engine.run(self.body, 'anomalies')

    def test_joint_udf_contract(self):
        with patch.dict(os.environ, {'TIMESERIES_MODEL': 'kumo-anomaly'}), patch('urllib.request.build_opener') as op:
            resp = op.return_value.open.return_value.__enter__.return_value
            resp.read.return_value = json.dumps(self.engine.run(self.body, 'anomalies')).encode()
            points = evaluate(dict(targets=self.targets, options='{"threshold_strategy":"macs"}'),
                              'anomalies-multivariate', 'http://localhost:8091', 'key')
            request = op.return_value.open.call_args.args[0]
            self.assertTrue(request.full_url.endswith('/v1/timeseries/anomalies'))
            self.assertEqual(json.loads(request.data), {**self.body, 'threshold_strategy': 'macs'})
            self.assertEqual(len(points), 100)
            self.assertEqual(points[-1], dict(anomaly_score=1.5, is_anomaly=True, expected=None,
                                              lower_bound=None, upper_bound=None))
