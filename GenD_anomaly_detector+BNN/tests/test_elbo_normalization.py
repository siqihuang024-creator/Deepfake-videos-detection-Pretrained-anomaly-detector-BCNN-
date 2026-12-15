"""Loss/gradient equivalence and realistic-size numerical regression."""
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

import pyro
import torch

from leyva_bnn.config import Config
from leyva_bnn.engine import Engine, load_torch


class ElboNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()

    def config(self, **kw):
        return Config(target_value=1., assumption_note="Synthetic regression only", **kw)

    def test_entire_model_and_guide_scale_not_only_likelihood(self):
        engine = Engine(self.config())
        x, y, indices = torch.zeros(2, 1024), torch.ones(2), torch.tensor([2, 7])
        with engine.active():
            guide = pyro.poutine.trace(engine.objective_guide).get_trace(x, y, 10, indices)
            model = pyro.poutine.trace(pyro.poutine.replay(engine.objective_model,trace=guide)).get_trace(x,y,10,indices)
        self.assertAlmostEqual(float(model.nodes["obs"]["scale"]), .5)
        for name in ("fc1_weight", "fc1_bias", "out_weight", "out_bias"):
            self.assertAlmostEqual(float(model.nodes[name]["scale"]), .1)
            self.assertAlmostEqual(float(guide.nodes[name]["scale"]), .1)

    def test_loss_and_sgd_update_match_sum_with_learning_rate_divided_by_n(self):
        n = 20000
        mean = Engine(self.config())
        summed = Engine(self.config(elbo_reduction="sum", learning_rate=.001/n))
        torch.manual_seed(17)
        x = torch.nn.functional.normalize(torch.randn(16, 1024),dim=1)
        y, indices = torch.ones(16), torch.arange(16)
        a = mean.evaluate_loss(x,y,n,indices,seed=84)
        b = summed.evaluate_loss(x,y,n,indices,seed=84)
        self.assertAlmostEqual(a/(b/n), 1., places=5)
        torch.manual_seed(85)
        mean.step(x,y,n,indices)
        torch.manual_seed(85)
        summed.step(x,y,n,indices)
        for name, value in mean.detector.state_dict().items():
            torch.testing.assert_close(value, summed.detector.state_dict()[name], rtol=2e-6, atol=2e-6)
        self.assertEqual(mean.loss_per_observation(2.,16,n),2.)
        self.assertEqual(summed.loss_per_observation(2.*n,16,n),2.)

    def test_large_n_unit_features_batch512_twenty_steps(self):
        path=Path(__file__).resolve().parents[1]/"scripts/stress_bnn.py"
        spec=importlib.util.spec_from_file_location("stress_bnn",str(path))
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        main_config = Config.load(path.parents[1]/"configs/gend_finetuned.json")
        self.assertEqual(main_config.learning_rate, .001)
        self.assertEqual(main_config.elbo_reduction, "per_observation")
        self.assertIsNone(main_config.gradient_clip_norm_per_tensor)
        for n in (512,20000,200000):
            with self.subTest(N=n):
                result=module.run_case(main_config,n,steps=20)
                self.assertEqual(result["status"],"finite",result)
                self.assertEqual(result["completed_steps"],20)
                self.assertTrue(result["finite_predictions"])
                self.assertEqual(result["learning_rates"],[.001])
                self.assertTrue(all(math.isfinite(x) for x in result["loss_per_observation"]))

    def test_legacy_checkpoint_keeps_sum_convention_new_checkpoint_records_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"new.pt"
            Engine(self.config()).save(path)
            loaded,_=Engine.load(path)
            self.assertEqual(loaded.config.elbo_reduction,"per_observation")
            data=load_torch(path)
            self.assertEqual(data["format_version"],2)
            data["format_version"]=1
            data["config"].pop("elbo_reduction")
            legacy=Path(tmp)/"legacy.pt"
            torch.save(data,str(legacy))
            old,_=Engine.load(legacy)
            self.assertEqual(old.config.elbo_reduction,"sum")
            self.assertEqual(old.objective_scale(torch.zeros(2,1024),20000),1.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
