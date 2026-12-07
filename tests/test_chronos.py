import os
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import numpy as np
import torch

from model_registry import ChronosModel, load_engine


class ChronosTests(unittest.TestCase):
    def test_requires_pin(self):
        with patch.dict(os.environ, {"CHRONOS_REVISION": "main"}), self.assertRaisesRegex(
            ValueError, "CHRONOS_REVISION"
        ):
            load_engine("chronos-3")

    def test_checkpoint_selection(self):
        module = Mock()
        with patch.dict("sys.modules", chronos=module), patch.dict(
            os.environ, {"CHRONOS_REVISION": "a" * 40}, clear=True
        ):
            engine = load_engine("chronos-3")
        module.Chronos3Pipeline.from_pretrained.assert_called_once_with(
            "amazon/chronos-3-tiny", revision="a" * 40, device_map="cpu"
        )
        self.assertEqual(engine.model_name, "chronos-3")

    def test_covariates_and_native_quantile_axes(self):
        pipeline = Mock(quantiles=[0.001, 0.1, 0.5, 0.9, 0.999])
        cube = torch.arange(2 * 5 * 3).reshape(2, 5, 3)
        pipeline.predict.return_value = [cube]
        item = {"targets": [list(range(8)), list(range(8, 16))],
                "past_covariates": [[1.] * 8], "future_covariates": [list(range(11))]}
        prediction = ChronosModel(pipeline).predict(item, 3)
        data, = pipeline.predict.call_args.args[0]
        np.testing.assert_array_equal(data["target"], item["targets"])
        np.testing.assert_array_equal(data["past_covariates"]["past_0"], item["past_covariates"][0])
        np.testing.assert_array_equal(data["past_covariates"]["known_0"], np.arange(8))
        self.assertEqual(set(data["future_covariates"]), {"known_0"})
        np.testing.assert_array_equal(data["future_covariates"]["known_0"], [8, 9, 10])
        self.assertEqual(prediction["quantile_levels"], pipeline.quantiles)
        self.assertEqual(prediction["quantiles"], cube.transpose(1, 2).tolist())
        for index, name in enumerate(("lower_bound", "expected", "upper_bound"), 1):
            self.assertEqual(prediction[name], cube[:, index, :].tolist())

    @unittest.skipUnless(find_spec("chronos"), "install the chronos extra for SDK inference")
    def test_real_pipeline_without_weights_download(self):
        from chronos.chronos3 import Chronos3Config, Chronos3Model, Chronos3Pipeline
        from engine import Engine

        config = Chronos3Config(d_model=32, d_kv=8, d_ff=64, num_heads=4, num_layers=1,
                                chronos_config=dict(context_length=128, input_patch_size=8,
                                                    input_patch_stride=8, output_patch_size=8,
                                                    quantiles=[i / 10 for i in range(1, 10)]))
        pipeline = Chronos3Pipeline(Chronos3Model(config).eval())
        engine = Engine(ChronosModel(pipeline), "a" * 40, "chronos-3")
        body = {"model": "chronos-3", "inputs": [{"targets": [list(range(36))]}], "horizon": 3}
        self.assertEqual(len(engine.run(body, "forecast")["predictions"][0]["expected"][0]), 3)
        self.assertEqual(engine.run(body, "anomalies")["usage"]["model_calls"], 2)
