"""Protocol regression checks: ELBO partitioning, paired draws, native VFR and voting."""
import copy
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyro
import torch
from torch.utils.data import DataLoader, TensorDataset

from leyva_bnn.config import Config
from leyva_bnn.cli import main
from leyva_bnn.data import sha256
from leyva_bnn.engine import Engine
from leyva_bnn.video_data import VideoObservations
from leyva_bnn.voting import aggregate_videos, vote_videos
from leyva_bnn.workflows import set_threshold, write_json, write_rows


def cfg(**extra):
    values = dict(target_value=1., assumption_note="Synthetic regression checks only")
    values.update(extra)
    return Config(**values)


class ProtocolUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()

    def test_validation_elbo_is_invariant_to_unequal_partition_without_updates(self):
        engine = Engine(cfg())
        torch.manual_seed(8)
        x, y = torch.randn(5, 1024)*.001, torch.ones(5)
        dataset = TensorDataset(x, y, torch.arange(5))
        whole = engine.evaluate_loss(x, y, 5, torch.arange(5), seed=82)/5
        before = copy.deepcopy(engine.detector.state_dict())
        for batch in (1, 2, 3, 5):
            value = engine.evaluate_dataset(DataLoader(dataset, batch_size=batch), 5, seed=82)
            self.assertAlmostEqual(value/whole, 1., places=5)
        self.assertEqual(engine.updates, 0)
        for name, value in before.items():
            torch.testing.assert_close(value, engine.detector.state_dict()[name], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "each observation"):
            engine.evaluate_dataset(DataLoader(dataset, batch_size=2, drop_last=True), 5)

    def test_s1_and_b1_b2_formulas_and_paired_draw_prefixes(self):
        engine = Engine(cfg(observation_precision=4.))
        x = torch.zeros(2, 1024)
        one = engine.predict(x, draws=1, seed=71, return_draws=True)
        many = engine.predict(x, draws=10, seed=71, return_draws=True)
        torch.testing.assert_close(one["draws"], many["draws"][:1], rtol=0, atol=0)
        self.assertTrue(torch.equal(one["posterior_variance"], torch.zeros(2)))
        torch.testing.assert_close(one["predictive_log_density"], one["moment_matched_log_density"])
        outputs = many["draws"]
        variance = ((outputs-outputs.mean(0))**2).mean(0)
        log_prob = torch.distributions.Normal(outputs, .5).log_prob(torch.tensor(1.))
        torch.testing.assert_close(many["predictive_log_density"], torch.logsumexp(log_prob, 0)-math.log(10))
        torch.testing.assert_close(many["posterior_variance"], variance)
        torch.testing.assert_close(many["moment_matched_log_density"],
                                  torch.distributions.Normal(outputs.mean(0), (variance+.25).sqrt()).log_prob(torch.tensor(1.)))
        for invalid in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                engine.predict(x, draws=invalid)

    def test_fixed_learning_rate_remains_fixed_after_optimizer_updates(self):
        engine = Engine(cfg())
        for epoch in range(1, 4):
            engine.step(torch.zeros(2, 1024), torch.ones(2))
            engine.finish_epoch(epoch)
        self.assertEqual(engine.learning_rates(), [.001])
        self.assertEqual(engine.scheduler_steps, 0)

    def test_single_window_vfr_consecutive_indices_and_legacy_opt_in(self):
        rows = [dict(sample_id=str(i), source_id="s", video_id="v", split="train", label="real",
                     feature_index=i, frame_index=i, timestamp_seconds=t)
                for i, t in enumerate([0., .03, .1, .14])]
        features = np.zeros((4, 1024), dtype=np.float32)
        config = cfg(temporal_model="mean", sequence_length=4)
        data = VideoObservations(rows, config, features)
        self.assertAlmostEqual(data.records()[0]["first_to_last_seconds"], .14)
        gap = copy.deepcopy(rows)
        gap[-1]["frame_index"] = 4
        with self.assertRaisesRegex(ValueError, "step 1"):
            VideoObservations(gap, config, features)
        with self.assertRaisesRegex(ValueError, "exactly sequence_length"):
            VideoObservations(rows[:3], config, features)

    def make_scores(self, root):
        rows = []
        for video, positives, label in (("tie", 16, "fake"), ("majority", 17, "real")):
            for i in range(32):
                rows.append(dict(sample_id=video+str(i), source_id=video, video_id=video,
                                 label=label, split="validation", score_unit="frame", track_id="0",
                                 frame_index=i, timestamp_seconds=i/25,
                                 genuine_score=1. if i < positives else -1.))
        path = root/"frame_scores.csv"
        write_rows(path, rows)
        write_json(root/"scoring.json", dict(checkpoint_sha256="synthetic", score_kind="mean_output",
                                            prediction_draws=100, draw_seed=101, observation_precision=1.))
        rule = root/"decision.json"
        set_threshold(path, rule, 0.)
        return path, rule, rows

    def test_32_frame_vote_tie_fake_and_threshold_free_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rule, _ = self.make_scores(root)
            vote_videos(path, rule, root/"voted")
            with (root/"voted/video_vote_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["predicted_label"] for r in rows], ["fake", "real"])
            self.assertEqual([int(r["real_votes"]) for r in rows], [16, 17])
            aggregate_videos(path, root/"mean_only")
            self.assertFalse((root/"mean_only/video_vote_scores.csv").exists())
            self.assertEqual((root/"mean_only/video_mean_scores.csv").read_bytes(),
                             (root/"voted/video_mean_scores.csv").read_bytes())

    def test_voting_rejects_missing_duplicate_gap_and_wrong_score_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, rule, rows = self.make_scores(root)
            for mode in ("missing", "duplicate", "gap"):
                bad = copy.deepcopy(rows)
                if mode == "missing":
                    bad.pop()
                else:
                    bad[-1]["frame_index"] = 30 if mode == "duplicate" else 32
                write_rows(path, bad)
                with self.assertRaises(ValueError):
                    vote_videos(path, rule, root/mode)
            write_rows(path, rows)
            binding = json.loads(rule.read_text(encoding="utf-8"))
            binding["prediction_draws"] = 1
            write_json(rule, binding)
            with self.assertRaisesRegex(ValueError, "prediction_draws"):
                vote_videos(path, rule, root/"wrong_provenance")

    def test_cli_checkpoint_prediction_b2_s1_to_video_map(self):
        # A synthetic checkpoint verifies CLI wiring; no claim about real-data fitting.
        from leyva_bnn.metrics import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores_path, _, rows = self.make_scores(root)
            for i, row in enumerate(rows):
                row["feature_index"] = i
            manifest, features, metadata = root/"manifest.csv", root/"features.npy", root/"metadata.json"
            write_rows(manifest, rows)
            np.save(str(features), np.zeros((len(rows), 1024), dtype=np.float32))
            contract = dict(feature_unit="frame", temporal_reduction="none", normalization="none",
                            dimension=1024, encoder_kind="finetuned_gend", checkpoint_sha256="synthetic",
                            manifest_sha256=sha256(manifest), features_sha256=sha256(features))
            write_json(metadata, contract)
            engine = Engine(cfg())
            engine.save(root/"checkpoint.pt", dict(registration=dict(feature_contract=contract)))
            main(["predict", "--checkpoint", str(root/"checkpoint.pt"), "--manifest", str(manifest),
                  "--features", str(features), "--metadata", str(metadata), "--out", str(root/"predicted"),
                  "--draws", "1", "--score-kind", "moment_matched_log_density"])
            info = json.loads((root/"predicted/scoring.json").read_text(encoding="utf-8"))
            self.assertEqual(info["prediction_draws"], 1)
            self.assertEqual(info["score_kind"], "moment_matched_log_density")
            main(["aggregate-videos", "--scores", str(root/"predicted/frame_scores.csv"),
                  "--out", str(root/"aggregated")])
            result = evaluate(root/"aggregated/video_mean_scores.csv", root/"metrics")
            self.assertEqual(result["video_observations"], 2)
            self.assertTrue(math.isfinite(result["mAP"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
