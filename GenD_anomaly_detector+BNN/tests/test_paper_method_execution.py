import json
import gc
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyro
import torch

from leyva_bnn.config import Config
from leyva_bnn.data import sha256
from leyva_bnn.engine import Engine, load_torch
from leyva_bnn.experiment_contract import training_contract
from leyva_bnn.selection import accuracy_from_scores, finalize_manual_selection, select_checkpoint, validation_accuracy
from leyva_bnn.workflows import predict, set_threshold, train, write_json, write_rows
from leyva_bnn.voting import aggregate_videos


class PaperMethodExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()

    def config(self, **kw):
        base = dict(target_value=1., assumption_note="Synthetic method regression only",
                    selection="validation_accuracy", selection_threshold_policy="fixed", selection_threshold=0.)
        base.update(kw)
        return Config(**base)

    def test_paper_dropout_receives_fc1_output_and_legacy_layout_still_exists(self):
        for layout, dimension in (("paper_table1", 512), ("author_stable", 1024)):
            engine = Engine(self.config(layout=layout))
            head = engine.detector.head
            weights = {k: v.detach() for k, v in head.means.items()}
            x = torch.zeros(2, 1024)
            received = []
            def double(value, p, training):
                received.append(tuple(value.shape))
                return value * 2
            with patch("leyva_bnn.models.F.dropout", side_effect=double):
                actual = head(x, weights)
            self.assertEqual(received, [(2, dimension)])
            hidden = torch.nn.functional.linear(x, weights["fc1_weight"], weights["fc1_bias"])
            expected = torch.nn.functional.linear(hidden * 2 if layout == "paper_table1" else hidden,
                        weights["out_weight"], weights["out_bias"]).squeeze(-1)
            torch.testing.assert_close(actual, expected)

    def test_formal_gate_rejects_diagnostic_members_and_numerical_profile(self):
        config = self.config(experiment_mode="formal", selection_threshold_policy="deferred_manual",
                             selection_threshold=None, min_delta=.01).validate(training=True)
        row = dict(sample_id="a", scope="pilot_only_not_formal_manifest")
        with self.assertRaisesRegex(ValueError, "pilot/diagnostic"):
            training_contract(config, [row])
        with self.assertRaisesRegex(ValueError, "scope=formal_v1"):
            training_contract(config, [dict(sample_id="a")])
        row.update(scope="formal_v1", track_id="track", track_status="verified_same_person_same_shot")
        result = training_contract(config, [row])
        self.assertTrue(result["formal_result_eligible"])
        with self.assertRaisesRegex(ValueError, "Formal reference profile"):
            replace(config, learning_rate=1e-4).validate(training=True)
        with self.assertRaisesRegex(ValueError, "Formal reference profile"):
            replace(config, temporal_model="tcn", temporal_output_normalization="layer_norm_unit").validate(training=True)
        diagnostic = training_contract(replace(config, experiment_mode="diagnostic"),
                                       [dict(sample_id="a", scope="pilot_only_not_formal_manifest")])
        self.assertFalse(diagnostic["formal_result_eligible"])

    def test_accuracy_threshold_ties_and_fixed_threshold(self):
        # Equal scores cannot be split according to their labels.
        result = accuracy_from_scores([0., 0., 1., 1.], ["fake", "real", "real", "real"],
                                      "fixed", 0.)
        self.assertEqual(result["validation_accuracy"], .75)
        self.assertEqual(result["selection_threshold"], 0.)
        result = accuracy_from_scores([0., 1., 2., 3.], ["fake", "fake", "real", "real"],
                                      "fixed", 2.)
        self.assertEqual(result["validation_accuracy"], 1.)
        self.assertEqual(result["selection_threshold"], 2.)
        fixed = accuracy_from_scores([0., 1., 2., 3.], ["fake", "fake", "real", "real"], "fixed", 1.)
        self.assertEqual(fixed["validation_accuracy"], .75)
        with self.assertRaises(ValueError):
            accuracy_from_scores([0.], ["real"], "fixed", 0.)

    def test_accuracy_requires_declared_threshold_and_rejects_test_observations(self):
        with self.assertRaisesRegex(ValueError, "threshold policy"):
            self.config(selection_threshold_policy="unconfigured", selection_threshold=None).validate(training=True)
        engine = Engine(self.config())
        with self.assertRaisesRegex(ValueError, "only read validation"):
            validation_accuracy(engine, [], [dict(split="test")])
        _, improved = select_checkpoint(self.config(), .1, {"validation_accuracy": .8}, .8)
        self.assertFalse(improved)
        value, improved = select_checkpoint(self.config(), 100., {"validation_accuracy": .9}, .8)
        self.assertTrue(improved)
        self.assertEqual(value, .9)

    def test_frame_and_clip_best_follow_accuracy_not_lower_elbo_fake_never_updates(self):
        original_step = Engine.step
        def guarded_step(engine, x, target, total_size=None, indices=None):
            self.assertLess(float(x.abs().max()), 1.)  # Fake validation rows contain 99.
            return original_step(engine, x, target, total_size, indices)
        for temporal in ("none", "mean"):
            with self.subTest(temporal=temporal), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                rows = []
                for video, split, label in (("tr0", "train", "real"), ("tr1", "train", "real"),
                                             ("vr", "validation", "real"), ("vf", "validation", "fake")):
                    for frame in range(2):
                        rows.append(dict(sample_id=video + str(frame), source_id=video, video_id=video,
                                         split=split, label=label, frame_index=frame, timestamp_seconds=frame / 25.,
                                         feature_index=len(rows)))
                manifest, array, metadata = root / "manifest.csv", root / "features.npy", root / "metadata.json"
                write_rows(manifest, rows)
                x = np.full((len(rows), 1024), .001, dtype=np.float32)
                x[-2:] = 99.
                np.save(str(array), x)
                write_json(metadata, dict(feature_unit="frame", temporal_reduction="none", normalization="none",
                          dimension=1024, encoder_kind="finetuned_gend", checkpoint_sha256="synthetic",
                          manifest_sha256=sha256(manifest), features_sha256=sha256(array)))
                config = self.config(temporal_model=temporal, sequence_length=2, learning_rate=1e-8,
                                     epochs=3, batch_size=2, prediction_draws=2)
                module = "leyva_bnn.workflows" if temporal == "none" else "leyva_bnn.video_workflows"
                with patch.object(Engine, "evaluate_dataset", side_effect=[3., 2., 1.]), \
                     patch.object(Engine, "step", new=guarded_step), \
                     patch(module + ".validation_accuracy", side_effect=[
                        {"validation_accuracy": .75}, {"validation_accuracy": .5}, {"validation_accuracy": .75}]):
                    result = train(config, manifest, root / "run", array, metadata)
                self.assertEqual(result["best_epoch"], 1)
                self.assertEqual(result["validation_loss"], 3.)
                self.assertEqual(result["validation_accuracy"], .75)
                saved = load_torch(root / "run/best.pt")
                self.assertEqual(saved["metadata"]["selection"], "validation_accuracy")
                self.assertFalse(result["formal_result_eligible"])
                # Mock call histories can retain loaders/memmaps in reference
                # cycles; release them before Windows removes the temp cache.
                gc.collect()

    def test_old_checkpoint_without_layout_does_not_acquire_new_dropout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            Engine(self.config(layout="author_stable")).save(path)
            saved = load_torch(path)
            saved["config"].pop("layout")
            torch.save(saved, str(path))
            restored, _ = Engine.load(path)
            self.assertEqual(restored.config.layout, "author_stable")

    def test_exact_one_percentage_point_improvement_updates_best(self):
        cfg = self.config(min_delta=.01)
        self.assertTrue(select_checkpoint(cfg, 999., {"validation_accuracy": .81}, .8)[1])
        self.assertFalse(select_checkpoint(cfg, 0., {"validation_accuracy": .809}, .8)[1])
        self.assertFalse(select_checkpoint(cfg, 0., {"validation_accuracy": .8}, .8)[1])

    def test_scale_underflow_stops_without_changing_the_distribution(self):
        engine = Engine(self.config())
        with torch.no_grad():
            engine.detector.head.rhos["out_bias"].fill_(-1000.)
        with patch.object(engine.svi, "step", return_value=0.):
            with self.assertRaisesRegex(FloatingPointError, "Nonpositive Gaussian guide scale"):
                engine.step(torch.zeros(2, 1024), torch.ones(2))
        self.assertEqual(float(engine.detector.head.rhos["out_bias"].item()), -1000.)

    def test_formal_scores_require_sidecar_and_threshold_bindings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [dict(sample_id=str(i), source_id="v", video_id="v", split="validation", label="real",
                         experiment_mode="formal", score_unit="frame", frame_index=i,
                         timestamp_seconds=i / 25., genuine_score=1.) for i in range(32)]
            scores = root / "scores.csv"
            write_rows(scores, rows)
            with self.assertRaisesRegex(ValueError, "Formal scoring requires"):
                set_threshold(scores, root / "bad.json", 0.)
            self.assertFalse((root / "bad.json").exists())
            metadata = dict(experiment_mode="formal", checkpoint_sha256="synthetic", score_kind="mean_output",
                            prediction_draws=10, draw_seed=242, observation_precision=1.)
            write_json(root / "scoring.json", metadata)
            set_threshold(scores, root / "decision.json", 0., "Synthetic only")
            (root / "scoring.json").unlink()
            with self.assertRaisesRegex(ValueError, "Formal scoring requires"):
                aggregate_videos(scores, root / "out", root / "decision.json")

    def test_unselected_formal_checkpoint_cannot_score_final_test(self):
        cfg = self.config(experiment_mode="formal", selection_threshold_policy="deferred_manual",
                          selection_threshold=None, min_delta=.01)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.pt"
            Engine(cfg).save(path, {"selection_complete": False})
            with self.assertRaisesRegex(ValueError, "completed manual accuracy"):
                predict(path, "not_read.csv", Path(folder) / "out", split="test")

    def test_deferred_manual_selection_saves_candidates_then_selects_without_refitting(self):
        for temporal in ("none", "mean"):
            with self.subTest(temporal=temporal), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                rows = []
                for video, split, label in (("tr", "train", "real"), ("vr", "validation", "real"),
                                             ("vf", "validation", "fake")):
                    for frame in range(2):
                        rows.append(dict(sample_id=video + str(frame), source_id=video, video_id=video,
                                         split=split, label=label, frame_index=frame, timestamp_seconds=frame / 25.,
                                         feature_index=len(rows)))
                manifest, array, metadata = root / "manifest.csv", root / "features.npy", root / "metadata.json"
                write_rows(manifest, rows)
                np.save(str(array), np.full((len(rows), 1024), .001, dtype=np.float32))
                write_json(metadata, dict(feature_unit="frame", temporal_reduction="none", normalization="none",
                          dimension=1024, encoder_kind="finetuned_gend", checkpoint_sha256="synthetic",
                          manifest_sha256=sha256(manifest), features_sha256=sha256(array)))
                cfg = self.config(temporal_model=temporal, sequence_length=2, learning_rate=1e-8, epochs=3,
                                  batch_size=2, prediction_draws=2, selection_threshold_policy="deferred_manual",
                                  selection_threshold=None, min_delta=.01)
                calls = []
                def synthetic_scores(engine, loader, records):
                    epoch = len(calls) + 1
                    calls.append(epoch)
                    return [dict(row, score_unit=row.get("score_unit", "frame"), experiment_mode="diagnostic",
                                 genuine_score=(1. if epoch == 1 else
                                                (1. if row["label"] == "real" else -1.) * (1 if epoch == 2 else -1)))
                            for row in records]
                with patch("leyva_bnn.selection.validation_score_rows", side_effect=synthetic_scores):
                    result = train(cfg, manifest, root / "run", array, metadata)
                self.assertEqual(result["status"], "awaiting_manual_validation_threshold")
                self.assertFalse((root / "run/best.pt").exists())
                self.assertFalse(result["selection_complete"])
                candidate = load_torch(root / "run/selection_candidates/epoch_0002/checkpoint.pt")
                report = finalize_manual_selection(root / "run", 0., "Human threshold for synthetic regression")
                self.assertEqual(report["best_epoch"], 2)
                self.assertEqual(report["validation_accuracy"], 1.)
                self.assertEqual(report["bnn_updates_during_selection"], 0)
                selected = load_torch(root / "run/best.pt")
                self.assertTrue(selected["metadata"]["selection_complete"])
                for name, value in candidate["detector"].items():
                    torch.testing.assert_close(value, selected["detector"][name], rtol=0, atol=0)
                decision = json.loads((root / "run/selected_validation/decision.json").read_text(encoding="utf-8"))
                self.assertEqual(decision["checkpoint_sha256"], sha256(root / "run/best.pt"))
                with self.assertRaisesRegex(ValueError, "not previously finalized"):
                    finalize_manual_selection(root / "run", .1, "Cannot silently overwrite")
                gc.collect()


if __name__ == "__main__":
    unittest.main()
