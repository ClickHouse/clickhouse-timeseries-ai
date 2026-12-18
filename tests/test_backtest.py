"""Rolling-origin forecasts, baseline arithmetic and SQL/HTTP contracts."""

import json
import math
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from engine import Engine, MODEL
from kumo_anomaly import ReconstructionEngine
from serve import create_app
from test_engine import RecordingModel
from udf import evaluate


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.model = RecordingModel()
        self.engine = Engine(self.model, "a" * 40)
        self.values = [1, 2] * 4 + [2, 4, 3, -1]
        self.item = {"targets": [self.values]}
        self.body = dict(model=MODEL, inputs=[self.item], horizon=2, windows=2, season_length=2)

    def test_pooled_metrics_and_causal_inputs(self):
        self.item.update(past_covariates=[list(range(12))], future_covariates=[list(range(12))])
        result = self.engine.run(self.body, "backtest")
        self.assertEqual(result["usage"], dict(model_calls=2, input_values=58, output_values=4))
        for call, origin in zip(self.model.calls, (8, 10), strict=True):
            self.assertEqual(call["targets"], [self.values[:origin]])
            self.assertEqual(call["past_covariates"], [list(range(origin))])
            self.assertEqual(call["future_covariates"], [list(range(origin + 2))])
        scores, = result["predictions"]
        # Absolute errors: [0, 2, 1, 5] vs [1, 2, 1, 5]. The second window ties.
        self.assertEqual(scores["windows_won"], 1)
        self.assertEqual(scores["mae"], 2)
        self.assertAlmostEqual(scores["rmse"], math.sqrt(30 / 4))
        self.assertEqual(scores["wape_pct"], 80)
        self.assertEqual(scores["baseline_mae"], 2.25)
        self.assertAlmostEqual(scores["baseline_rmse"], math.sqrt(31 / 4))
        self.assertEqual(scores["baseline_wape_pct"], 90)
        self.assertAlmostEqual(scores["mae_skill"], 1 / 9)
        self.assertEqual(scores["coverage_80"], 0.5)
        self.assertGreaterEqual(scores["inference_ms"], 0)

    def test_season_repeats_without_reading_inside_the_holdout(self):
        self.item["targets"] = [[1, 2] * 4 + [5, 2, 1, 2, 1]]
        scores, = self.engine.run(dict(self.body, horizon=5, windows=1), "backtest")["predictions"]
        self.assertEqual(scores["baseline_mae"], 4 / 5)
        self.assertEqual(scores["mae"], 1)
        self.assertEqual(scores["mae_skill"], -0.25)
        self.assertEqual(scores["windows_won"], 0)

    def test_defaults_and_independent_series(self):
        inputs = [{"targets": [list(range(56))]}, {"targets": [[0] * 60]}]
        result = self.engine.run(dict(model=MODEL, inputs=inputs), "backtest")
        first, second = result["predictions"]
        self.assertEqual(result["usage"]["model_calls"], 6)
        self.assertEqual((first["horizon"], first["windows"], first["points"]), (16, 3, 48))
        self.assertEqual(first["season_length"], 1)
        self.assertEqual(first["baseline_mae"], 8.5)
        self.assertEqual(first["mae_skill"], 0)
        self.assertEqual(second["mae"], 0)
        for field in ("wape_pct", "baseline_wape_pct", "mae_skill"):
            self.assertIsNone(second[field])
        json.dumps(result, allow_nan=False)

    def test_perfect_seasonal_baseline_and_imperfect_model(self):
        self.item["targets"] = [[1, 2] * 6]
        scores, = self.engine.run(self.body, "backtest")["predictions"]
        self.assertEqual(scores["baseline_mae"], 0)
        self.assertGreater(scores["mae"], 0)
        self.assertIsNone(scores["mae_skill"])

    def test_invalid_configuration_rejected_before_any_model_call(self):
        for change in (
            {"windows": 0}, {"windows": True}, {"windows": 129}, {"windows": 3},
            {"horizon": 0}, {"horizon": 1.5}, {"horizon": 257}, {"season_length": 9},
            {"season_length": 0}, {"season_length": False}, {"warmup": 8}, {"threshold": 2},
            {"score_last_n": 2}, {"inputs": [{"targets": [self.values, self.values]}]},
            {"inputs": [self.item, {"targets": [self.values[:-1]]}]},
            {"inputs": [dict(self.item, future_covariates=[[0] * 14])]},
            {"inputs": [dict(self.item, past_covariates=[[0] * 11])]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.engine.run({**self.body, **change}, "backtest")
        self.assertFalse(self.model.calls)

    def test_request_wide_limits(self):
        for count, size, windows, features in ((2, 80, 65, 0), (1, 8192, 100, 2)):
            item = {"targets": [[0] * size], "past_covariates": [[0] * size] * features}
            body = dict(self.body, inputs=[item] * count, horizon=1, windows=windows)
            with self.assertRaisesRegex(ValueError, "work limit"):
                self.engine.run(body, "backtest")
        self.assertFalse(self.model.calls)

    def test_reconstruction_is_not_a_forecast(self):
        with self.assertRaisesRegex(ValueError, "anomaly detection only"):
            ReconstructionEngine(None, "b" * 40).run(dict(self.body, model="kumo-anomaly"), "backtest")

    def test_failed_window_cannot_produce_a_partial_score(self):
        first = self.model.predict({"targets": [[1] * 8]}, 2)
        malformed = {**first, "expected": [[float("nan"), 1]]}
        with patch.object(self.model, "predict", side_effect=[first, malformed]):
            with self.assertRaisesRegex(RuntimeError, "nonfinite prediction"):
                self.engine.run(self.body, "backtest")

    def test_http_and_executable_udf(self):
        options = dict(horizon=2, windows=2, season_length=2,
                       past_covariates=[[0] * 12], future_covariates=[[1] * 12])
        row = dict(values=self.values, options=json.dumps(options))
        with patch.dict(os.environ, TIMESERIES_API_KEY="key", TIMESERIES_MODEL=MODEL), patch(
            "urllib.request.build_opener"
        ) as opener:
            client = TestClient(create_app(self.engine))
            route = "/v1/timeseries/backtest"
            self.assertEqual(client.post(route, json=self.body).status_code, 401)
            headers = {"Authorization": "Bearer key"}
            self.assertEqual(client.post(route, headers=headers, json=dict(self.body, windows=0)).status_code, 400)

            def dispatch(request, **kwargs):
                self.assertEqual(request.full_url, "http://testserver" + route)
                response = client.post(route, content=request.data, headers=dict(request.header_items()))
                self.assertEqual(response.status_code, 200)
                opener.return_value.open.return_value.__enter__.return_value.read.return_value = response.content
                return opener.return_value.open.return_value

            opener.return_value.open.side_effect = dispatch
            scores = evaluate(row, "backtest", "http://testserver", "key")
        self.assertEqual(scores["mae"], 2)
        self.assertEqual(scores["model"], MODEL)
        self.assertEqual(scores["model_revision"], "a" * 40)
        self.assertEqual(self.model.calls[0]["future_covariates"], [[1] * 10])
        self.assertEqual(self.model.calls[0]["past_covariates"], [[0] * 8])

    def test_udf_rejects_unknown_options_before_http(self):
        for options in ("[]", '{"model":"other"}', '{"inputs":[]}', '{"threshold":1}'):
            with patch("urllib.request.build_opener") as opener, self.assertRaises(ValueError):
                evaluate(dict(values=self.values, options=options), "backtest", "http://testserver", "key")
            opener.assert_not_called()
