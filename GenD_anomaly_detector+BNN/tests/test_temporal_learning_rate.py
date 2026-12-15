"""temporal_learning_rate changes ONLY the temporal encoder; the BNN head keeps learning_rate."""
import unittest

import pyro
import torch

from leyva_bnn.config import Config
from leyva_bnn.engine import Engine


class TemporalLearningRateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()

    def config(self, **kw):
        base = dict(target_value=1., assumption_note="Synthetic regression only", temporal_model="tcn",
                    sequence_length=4, temporal_channels=8, temporal_blocks=1, batch_size=2)
        base.update(kw)
        return Config(**base)

    def one_step(self, config):
        engine = Engine(config)
        torch.manual_seed(123)  # same guide/dropout draws in paired runs
        x =torch.nn.functional.normalize(torch.randn(2, 4, 1024, generator=torch.Generator().manual_seed(0)), dim=-1)
        engine.step(x, torch.ones(2), 10, torch.tensor([0, 1]))
        return engine

    def test_default_shares_one_rate(self):
        rates = self.one_step(self.config(learning_rate=1e-3)).learning_rates_by_group()
        self.assertEqual(rates, {"bnn_head": [1e-3], "temporal_encoder": [1e-3]})

    def test_temporal_rate_never_touches_bnn_head(self):
        rates = self.one_step(self.config(learning_rate=1e-3, temporal_learning_rate=1e-5)).learning_rates_by_group()
        self.assertEqual(rates, {"bnn_head": [1e-3], "temporal_encoder": [1e-5]})

    def test_head_update_matches_single_rate_run_given_same_gradients(self):
        # With the same seed and inputs, the first BNN-head SGD step is identical whether or not the
        # temporal encoder uses its own rate (the first step's gradients do not depend on that rate).
        a = self.one_step(self.config(learning_rate=1e-3))
        pyro.clear_param_store()
        b = self.one_step(self.config(learning_rate=1e-3, temporal_learning_rate=1e-5))
        for name in a.detector.head.means:
            self.assertTrue(torch.equal(a.detector.head.means[name], b.detector.head.means[name]), name)
            self.assertTrue(torch.equal(a.detector.head.rhos[name], b.detector.head.rhos[name]), name)

    def test_invalid_uses_rejected(self):
        with self.assertRaises(ValueError):
            Config(target_value=1., assumption_note="x", temporal_learning_rate=1e-4).validate()
        with self.assertRaises(ValueError):
            self.config(temporal_model="mean", temporal_learning_rate=1e-4).validate()
        for bad in (0, -1e-4, float("nan"), True, "1e-4"):
            with self.assertRaises(ValueError):
                self.config(temporal_learning_rate=bad).validate()


if __name__ == "__main__":
    unittest.main()
