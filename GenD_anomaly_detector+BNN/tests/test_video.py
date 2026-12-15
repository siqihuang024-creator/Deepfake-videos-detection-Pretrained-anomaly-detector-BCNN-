"""Synthetic CPU checks for temporal ordering, learning and video-level decisions."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyro
import torch

from leyva_bnn.config import Config
from leyva_bnn.data import sha256
from leyva_bnn.engine import Engine
from leyva_bnn.metrics import evaluate
from leyva_bnn.temporal_encoder import TemporalEncoder
from leyva_bnn.video_data import VideoObservations
from leyva_bnn.workflows import set_threshold, predict, train, write_json, write_rows


def config(mode="tcn", **extra):
    values = dict(temporal_model=mode, target_value=1.0, assumption_note="SYNTHETIC TEST; y=1 unconfirmed",
                  sequence_length=4, temporal_channels=4, temporal_blocks=2, temporal_dropout=0.0,
                  epochs=1, batch_size=3, prediction_draws=3, learning_rate=1e-8,
                  clip_policy="legacy_nonoverlapping")
    values.update(extra)
    return Config(**values)


class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()

    def test_equal_cnn_tcn_parameters_and_head_initialization_but_different_context(self):
        cnn, tcn, mean = [Engine(config(mode)) for mode in ("cnn1d", "tcn", "mean")]
        a, b = cnn.detector.temporal, tcn.detector.temporal
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
        self.assertEqual(a.dilations, [1, 1])
        self.assertEqual(b.dilations, [1, 2])
        self.assertEqual((a.receptive_field, b.receptive_field), (9, 13))
        for key, value in cnn.detector.head.state_dict().items():
            torch.testing.assert_close(value, tcn.detector.head.state_dict()[key], rtol=0, atol=0)
            torch.testing.assert_close(value, mean.detector.head.state_dict()[key], rtol=0, atol=0)
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)

    def test_mean_is_order_invariant_and_temporal_models_respond_to_order(self):
        x = torch.randn(2, 4, 1024)
        for mode in ("mean", "cnn1d", "tcn"):
            torch.manual_seed(17)
            encoder = TemporalEncoder(config(mode)).eval()
            before, after = encoder(x), encoder(x[:, [2, 0, 3, 1]])
            self.assertEqual(tuple(before.shape), (2, 1024))
            if mode == "mean":
                torch.testing.assert_close(before, x.mean(1))
                torch.testing.assert_close(before, after)
            else:
                self.assertGreater(float((before-after).abs().max()), 1e-5)
            with self.assertRaises(ValueError):
                encoder(x[:, :3])

    def test_temporal_encoder_gets_elbo_gradient_and_is_saved_and_restored(self):
        engine = Engine(config())
        x, y = torch.randn(2, 4, 1024) * .001, torch.ones(2)
        engine.detector.eval()
        with engine.active():
            engine.elbo.loss_and_grads(engine.objective_model, engine.objective_guide, x, y)
        params = dict(engine.detector.temporal.named_parameters())
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in params.values()))
        before = copy.deepcopy(engine.detector.temporal.state_dict())
        engine.detector.zero_grad()
        engine.step(x, y)
        self.assertTrue(any(not torch.equal(v, engine.detector.temporal.state_dict()[k]) for k, v in before.items()))
        result = engine.predict(x, return_draws=True)
        snapshot = copy.deepcopy(engine.detector.state_dict())
        engine.evaluate_loss(x, y)
        for k, v in snapshot.items():
            torch.testing.assert_close(v, engine.detector.state_dict()[k], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tcn.pt"
            engine.save(path)
            loaded, _ = Engine.load(path)
            restored = loaded.predict(x, return_draws=True)
            torch.testing.assert_close(result["draws"], restored["draws"], rtol=0, atol=0)
            parts = torch.cat([loaded.predict(x[i:i+1], return_draws=True)["draws"] for i in range(2)], dim=1)
            torch.testing.assert_close(result["draws"], parts, rtol=1e-4, atol=1e-3)

    def test_clip_membership_order_coverage_and_invalid_timing(self):
        rows = [dict(sample_id=str(i), video_id="v", source_id="s", label="real", split="train",
                     feature_index=i, frame_index=i, timestamp_seconds=i*.1) for i in range(9)]
        features = np.arange(9*1024, dtype=np.float32).reshape(9, 1024)
        dataset = VideoObservations(list(reversed(rows)), config(), features)
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.coverage["used_frames"], 8)
        self.assertEqual(dataset.coverage["dropped_frames"], 1)
        torch.testing.assert_close(dataset[0][0], torch.from_numpy(features[:4]))
        bad = copy.deepcopy(rows)
        bad[1]["timestamp_seconds"] = .11
        self.assertEqual(len(VideoObservations(bad, config(), features)), 2)
        bad[1]["timestamp_seconds"] = -.1
        with self.assertRaisesRegex(ValueError, "Timestamps"):
            VideoObservations(bad, config(), features)
        bad = copy.deepcopy(rows)
        for r in bad:
            r.pop("frame_index")
            r.pop("timestamp_seconds")
        with self.assertRaisesRegex(ValueError, "explicit frame indices"):
            VideoObservations(bad, config(), features)

    def test_shipped_temporal_configs_use_fixed_sgd_without_added_clipping(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("gend_temporal_mean", "gend_cnn1d", "gend_tcn"):
            cfg = Config.load(root/"configs"/(name+".json"))
            self.assertEqual(cfg.learning_rate, .001)
            self.assertIsNone(cfg.gradient_clip_norm_per_tensor)
            self.assertEqual(cfg.lr_gamma, 1.0)
            self.assertEqual(cfg.loss_scaling, "dataset_plate")
            engine = Engine(cfg)
            torch.manual_seed(8)
            x = torch.randn(2, 32, 1024) * .001
            self.assertTrue(np.isfinite(engine.evaluate_loss(x, torch.ones(2))))
            engine.finish_epoch(1)
            self.assertEqual(engine.scheduler_steps, 0)

    def test_three_variants_three_roles_video_scoring_manual_threshold_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            videos = [("tr0", "train", "real", 9), ("tr1", "train", "real", 8),
                      ("val", "validation", "real", 8), ("valfake", "validation", "fake", 8),
                      ("real", "test", "real", 8), ("fake", "test", "fake", 8)]
            rows = []
            for name, split, label, count in videos:
                for t in range(count):
                    rows.append(dict(sample_id=name+str(t), video_id=name, source_id=name, split=split,
                                     label=label, feature_index=len(rows), frame_index=t, timestamp_seconds=t/16))
            manifest, array, metadata = root/"manifest.csv", root/"features.npy", root/"metadata.json"
            write_rows(manifest, rows)
            np.save(str(array), np.random.RandomState(9).normal(0, .001, (len(rows), 1024)).astype(np.float32))
            write_json(metadata, dict(feature_unit="frame", temporal_reduction="none", normalization="none",
                                      dimension=1024, encoder_kind="finetuned_gend", checkpoint_sha256="synthetic",
                                      manifest_sha256=sha256(manifest), features_sha256=sha256(array)))
            fingerprints = []
            for mode in ("mean", "cnn1d", "tcn"):
                out = root/mode
                result = train(config(mode), manifest, out, array, metadata)
                self.assertEqual(result["updates"], 2)  # 4 clips -> batches of 3+1.
                registered = json.loads((out/"registration.json").read_text(encoding="utf-8"))
                fingerprints.append(registered["clip_membership_sha256"])
                self.assertFalse(registered["gend_trainable"])
                self.assertEqual(registered["coverage"]["train"]["dropped_frames"], 1)
                self.assertEqual(registered["validation_fake_frames"], 8)
                self.assertEqual(registered["coverage"]["validation"]["input_frames"], 8)
                with (out/"history.csv").open(encoding="utf-8-sig", newline="") as stream:
                    self.assertEqual(int(next(csv.DictReader(stream))["unique_observations_seen"]), 4)
                predict(out/"best.pt", manifest, root/(mode+"_validation"), "validation", array, metadata)
                decision = root/(mode+"_decision.json")
                rule = set_threshold(root/(mode+"_validation")/"video_scores.csv", decision, threshold=0.0)
                self.assertEqual(rule["score_unit"], "video")
                scored = root/(mode+"_test")
                video_scores = predict(out/"best.pt", manifest, scored, "test", array, metadata)
                self.assertEqual(len(video_scores), 2)
                with (scored/"clip_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                    clips = list(csv.DictReader(stream))
                for r in video_scores:
                    self.assertEqual(r["genuine_score"], min(float(c["genuine_score"]) for c in clips if c["video_id"] == r["video_id"]))
                metrics = evaluate(scored/"video_scores.csv", root/(mode+"_metrics"), decision)
                self.assertEqual(metrics["score_unit"], "video")
                self.assertEqual(metrics["video_observations"], 2)
                with self.assertRaisesRegex(ValueError, "unit mismatch"):
                    evaluate(scored/"clip_scores.csv", root/(mode+"_badmetrics"), decision)
            self.assertEqual(len(set(fingerprints)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
