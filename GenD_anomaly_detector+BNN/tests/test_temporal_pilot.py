"""Explicit temporal pilot contracts, bounded input and long synthetic updates."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pyro
import torch

from leyva_bnn.config import Config
from leyva_bnn.engine import Engine, load_torch

ROOT=Path(__file__).resolve().parents[1]


class TemporalPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()

    def test_scaled_layernorm_has_bounded_norm_and_gradient_not_unit_variance_scale(self):
        cfg=Config.load(ROOT/"configs/gend_temporal_mean_ln_pilot.json")
        engine=Engine(cfg)
        torch.manual_seed(7)
        x=torch.randn(3,32,1024,requires_grad=True)
        value=engine.detector.encode(x)
        ordinary=torch.nn.functional.layer_norm(x.mean(1),(1024,),eps=cfg.temporal_norm_eps)
        torch.testing.assert_close(value,ordinary/32)
        self.assertTrue((value.norm(dim=-1)<=1.00001).all())
        self.assertGreater(float(ordinary.norm(dim=-1).min()),30.)
        value[:,0].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()),0.)
        self.assertEqual(list(engine.detector.temporal.output_norm.parameters()),[])

    def test_original_config_and_old_checkpoint_do_not_silently_acquire_normalization(self):
        frame=Config.load(ROOT/"configs/gend_finetuned.json")
        self.assertEqual(frame.learning_rate,.001)
        self.assertEqual(frame.temporal_output_normalization,"none")
        for mode in ("gend_temporal_mean","gend_cnn1d","gend_tcn"):
            old=Config.load(ROOT/"configs"/(mode+".json"))
            self.assertEqual(old.learning_rate,.001)
            self.assertEqual(old.temporal_output_normalization,"none")
        config=Config.load(ROOT/"configs/gend_tcn_ln_pilot.json")
        engine=Engine(config)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"new.pt"
            engine.save(path)
            restored,_=Engine.load(path)
            self.assertEqual(restored.config.temporal_output_normalization,"layer_norm_unit")
            x=torch.zeros(1,32,1024)
            torch.testing.assert_close(engine.predict(x,draws=1)["genuine_score"],
                                       restored.predict(x,draws=1)["genuine_score"],rtol=0,atol=0)
            data=load_torch(path)
            data["config"].pop("temporal_output_normalization")
            data["config"].pop("temporal_norm_eps")
            torch.save(data,str(path))
            legacy,_=Engine.load(path)
            self.assertIsNone(legacy.detector.temporal.output_norm)

    def test_three_pilot_configs_n6000_batch16_two_hundred_steps(self):
        spec=importlib.util.spec_from_file_location("stress_temporal",str(ROOT/"scripts/stress_bnn.py"))
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in ("gend_temporal_mean","gend_cnn1d","gend_tcn"):
            with self.subTest(model=name):
                cfg=Config.load(ROOT/"configs"/(name+"_ln_pilot.json"))
                self.assertEqual(cfg.batch_size,16)
                self.assertEqual(cfg.learning_rate,.0001)
                self.assertEqual(cfg.lr_gamma,1.)
                self.assertIsNone(cfg.gradient_clip_norm_per_tensor)
                report=module.run_case(cfg,6000,steps=200)
                self.assertEqual(report["status"],"finite",report)
                self.assertEqual(report["completed_steps"],200)
                self.assertTrue(report["finite_predictions"])
                self.assertLessEqual(report["final_head_input_norm"]["maximum"],1.00001)


if __name__=="__main__":
    unittest.main(verbosity=2)
