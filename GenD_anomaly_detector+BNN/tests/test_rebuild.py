import ast
import copy
import csv
import gc
import json
import math
import tempfile
import types
import unittest
from unittest.mock import patch, Mock
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyro
import torch
from torch import nn

from leyva_bnn.config import Config
from leyva_bnn.data import read_manifest, sha256
from leyva_bnn.engine import Engine
from leyva_bnn.models import FineToCoarse
from leyva_bnn.workflows import set_threshold, predict, train, write_json, write_rows


def small_config(**overrides):
    values = dict(target_value=1.0, assumption_note="SYNTHETIC TEST ONLY: explicit y=1, unit precisions",
                  batch_size=2, epochs=2, prediction_draws=3)
    values.update(overrides)
    return Config(**values)


class RebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def tearDown(self):
        pyro.clear_param_store()
        gc.collect()

    def test_missing_target_and_assumption_rejected(self):
        with self.assertRaisesRegex(ValueError, "target_value"):
            Config().validate(training=True)
        with self.assertRaisesRegex(ValueError, "assumption_note"):
            Config(target_value=1).validate(training=True)
        with self.assertRaises(ValueError):
            small_config(output_dim=128).validate()

    def test_both_paper_encoder_layouts_have_correct_shape(self):
        for layout in ("author_stable", "paper_table1"):
            model = FineToCoarse(layout).eval()
            with torch.no_grad():
                result = model(torch.randn(1, 3, 224, 224))
            self.assertEqual(tuple(result.shape), (1, 15488))

    def test_author_stable_forward_equivalence(self):
        source = Path(r"E:\PhD\BCN_SD\BayesianConvolutionalNetwork\LIB_BCNN_stable.py")
        if not source.exists():
            self.skipTest("Author's local source is not on this machine")
        text = source.read_text(encoding="utf-8-sig")
        # Older local test Python cannot parse the author's unrelated := training loop.
        text = text[text.index("class BCNN(torch.nn.Module)"):text.index("def model(")]
        tree = ast.parse(text)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BCNN")
        namespace = {"torch": torch}
        # Execute only the class definition, never the author's imports/training entry points.
        module = ast.parse("pass")
        module.body = [klass]
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        reference = namespace["BCNN"](15488, 512, 1).eval()
        engine = Engine(small_config(architecture="paper_cnn", input_dim=15488, layout="author_stable"))
        engine.detector.eval()
        for name in ("conv1", "conv2", "conv3"):
            getattr(engine.detector.encoder, name).load_state_dict(getattr(reference, name).state_dict())
        engine.detector.encoder.bn.load_state_dict(reference.bn1.state_dict())
        weights = {"fc1_weight": reference.fc1.weight, "fc1_bias": reference.fc1.bias,
                   "out_weight": reference.out.weight, "out_bias": reference.out.bias}
        image = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            actual = engine.detector.head(engine.detector.encode(image), weights)
            expected = reference(image).squeeze(-1)
        torch.testing.assert_close(actual, expected)

    def test_elbo_equals_trace_log_prob_and_observation_is_used(self):
        engine = Engine(small_config())
        engine.detector.eval()
        x, y = torch.randn(2, 1024) * .001, torch.ones(2)
        actual = engine.evaluate_loss(x, y, seed=55)
        with engine.active(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(55)
            guide_trace = pyro.poutine.trace(engine.detector.guide).get_trace(x, y)
            model_trace = pyro.poutine.trace(pyro.poutine.replay(engine.detector.model, trace=guide_trace)).get_trace(x, y)
            expected = (guide_trace.log_prob_sum() - model_trace.log_prob_sum()) / len(x)
            self.assertTrue(model_trace.nodes["obs"]["is_observed"])
            sites = {k for k, v in guide_trace.nodes.items() if v["type"] == "sample"}
            self.assertEqual(sites, {"fc1_weight", "fc1_bias", "out_weight", "out_bias"})
        self.assertAlmostEqual(actual / float(expected), 1.0, places=5)
        changed_target = engine.evaluate_loss(x, y+100, seed=55)
        changed_input = engine.evaluate_loss(x+1, y, seed=55)
        self.assertNotEqual(actual, changed_target)
        self.assertNotEqual(actual, changed_input)

    def test_sgd_updates_distribution_and_validation_does_not_update(self):
        engine = Engine(small_config())
        before = {k: v.detach().clone() for k, v in engine.detector.head.named_parameters()}
        x, y = torch.randn(2, 1024) * .001, torch.ones(2)
        engine.step(x, y)
        after = dict(engine.detector.head.named_parameters())
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in after.items() if "means" in k))
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in after.items() if "rhos" in k))
        snapshot = copy.deepcopy(engine.detector.state_dict())
        updates = engine.updates
        engine.evaluate_loss(x, y)
        engine.predict(x)
        self.assertEqual(engine.updates, updates)
        for k, v in engine.detector.state_dict().items():
            torch.testing.assert_close(v, snapshot[k], rtol=0, atol=0)
        self.assertAlmostEqual(engine.learning_rates()[0], .001)
        engine.finish_epoch(1)
        self.assertAlmostEqual(engine.learning_rates()[0], .001)
        self.assertEqual(engine.scheduler_steps, 0)

    def test_cnn_receives_data_likelihood_gradient(self):
        engine = Engine(small_config(architecture="paper_cnn", layout="paper_table1", input_dim=15488))
        engine.detector.eval()
        x, y = torch.randn(1, 3, 224, 224), torch.ones(1)
        with engine.active():
            value = engine.elbo.loss_and_grads(engine.objective_model, engine.objective_guide, x, y)
        grad = engine.detector.encoder.conv1.weight.grad
        self.assertTrue(math.isfinite(value))
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0)

    def test_dataset_plate_scales_only_likelihood(self):
        engine = Engine(small_config(loss_scaling="dataset_plate"))
        x, y = torch.randn(2, 1024)*.001, torch.ones(2)
        engine.detector.eval()
        with engine.active():
            trace = pyro.poutine.trace(engine.detector.model).get_trace(x, y, 10, torch.tensor([2, 7]))
        self.assertEqual(float(trace.nodes["obs"]["scale"]), 5)
        self.assertEqual(float(trace.nodes["fc1_weight"]["scale"]), 1)

    def test_checkpoint_roundtrip_and_identical_draws_across_batches(self):
        engine = Engine(small_config())
        x = torch.randn(4, 1024)*.001
        engine.step(x, torch.ones(4))
        whole = engine.predict(x, seed=17)
        parts = [engine.predict(part, seed=17) for part in x.split(2)]
        torch.testing.assert_close(whole["posterior_mean"], torch.cat([p["posterior_mean"] for p in parts]),
                                   rtol=1e-4, atol=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            engine.save(path, {"test": True})
            restored, metadata = Engine.load(path)
            self.assertTrue(metadata["test"])
            torch.testing.assert_close(restored.predict(x, seed=17)["genuine_score"], whole["genuine_score"],
                                       rtol=0, atol=0)
            self.assertEqual(restored.updates, 1)
            torch.manual_seed(44)
            engine.step(x, torch.ones(4))
            torch.manual_seed(44)
            restored.step(x, torch.ones(4))
            torch.testing.assert_close(engine.detector.head.means["fc1_weight"],
                                       restored.detector.head.means["fc1_weight"], rtol=0, atol=0)

    def test_manifest_rejects_fake_fitting_and_source_leakage(self):
        row = dict(sample_id="a", source_id="source", video_id="v", split="train", label="fake")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"manifest.csv"
            write_rows(path, [row])
            with self.assertRaisesRegex(ValueError, "Only real"):
                read_manifest(path)
            row["label"] = "real"
            write_rows(path, [row, dict(row, sample_id="b", video_id="w", split="validation")])
            with self.assertRaisesRegex(ValueError, "crosses"):
                read_manifest(path)

    def test_finetuned_loader_is_strict_frozen_and_never_downloads(self):
        from leyva_bnn.gend import FineTunedGenD

        class FakePE(nn.Module):
            num_features = 1024

            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 1024)
                self.head = nn.Identity()

            def forward(self, x):
                return self.linear(x.mean(dim=(2, 3)))

        reference = FakePE()
        factory = Mock(side_effect=lambda *a, **k: FakePE())
        fake_timm = types.SimpleNamespace(create_model=factory, data=types.SimpleNamespace(
            resolve_model_data_config=lambda model: {},
            create_transform=lambda **kw: (lambda image: torch.ones(3, 224, 224))))
        modules = {"timm": fake_timm, "timm.models": types.ModuleType("timm.models"),
                   "timm.models.eva": types.SimpleNamespace(Eva=FakePE)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", modules):
            path = Path(tmp)/"finetuned.ckpt"
            torch.save({"state_dict": {"feature_extractor.backbone."+k: v for k, v in reference.state_dict().items()}}, str(path))
            encoder = FineTunedGenD(path, sha256(path))
            self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
            encoder.train(True)
            self.assertFalse(encoder.training)
            self.assertEqual(factory.call_args[1]["pretrained"], False)
            self.assertTrue(factory.call_args[1]["dynamic_img_size"])
            x = torch.ones(2, 3, 224, 224)
            torch.testing.assert_close(encoder(x), reference(x))
            self.assertFalse(encoder(x).requires_grad)
            self.assertIn("GenD_anomaly_detector+BNN", encoder.encoder.forward.__func__.__code__.co_filename)
            self.assertIn("third_party", encoder.encoder.forward.__func__.__code__.co_filename)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                FineTunedGenD(path, "wrong")
            from leyva_bnn.pipeline import GenDWithBNN
            bnn = Engine(small_config())
            head = Path(tmp)/"bnn.pt"
            bnn.save(head, {"registration": {"feature_contract": {
                "checkpoint_sha256": sha256(path), "temporal_reduction": "none"}}})
            complete = GenDWithBNN(path, head)
            frames = torch.zeros(2, 3, 3, 4, 4)
            frames[:, 1] = 1
            frames[:, 2] = 2
            result = complete(frames)
            self.assertEqual(tuple(result["features"].shape), (2, 3, 1024))
            self.assertEqual(tuple(result["genuine_score"].shape), (2, 3))
            self.assertEqual(tuple(result["weight_draw_outputs"].shape), (3, 2, 3))
            self.assertFalse(torch.equal(result["features"][:, 0], result["features"][:, 1]))
            temporal = Engine(small_config(temporal_model="tcn", sequence_length=3,
                                          temporal_channels=4, temporal_blocks=1))
            temporal_head = Path(tmp)/"tcn.pt"
            temporal.save(temporal_head, {"registration": {"feature_contract": {
                "checkpoint_sha256": sha256(path), "temporal_reduction": "none"}}})
            video_model = GenDWithBNN(path, temporal_head)
            clip_result = video_model(frames)
            self.assertEqual(tuple(clip_result["features"].shape), (2, 3, 1024))
            self.assertEqual(tuple(clip_result["genuine_score"].shape), (2,))
            self.assertEqual(tuple(clip_result["weight_draw_outputs"].shape), (3, 2))
            self.assertFalse(any(p.requires_grad for p in video_model.gend.parameters()))
            with self.assertRaisesRegex(ValueError, "sequence_length"):
                video_model(frames[:, :2])

    def test_prep_reuses_fixed_units_and_frame_membership(self):
        import importlib.util
        script = Path(__file__).resolve().parents[1]/"scripts"/"prepare_previous_manifest.py"
        spec = importlib.util.spec_from_file_location("prepare_previous", str(script))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            units = [dict(video_key="HDTF/real/a", source_clip="source-a", label=0, head_role="gradient_fit"),
                     dict(video_key="HDTF/real/b", source_clip="source-b", label=0, head_role="early_stop")]
            write_rows(root/"units.csv", units)
            (root/"frames.txt").write_text("/data/faces/HDTF/real/a/frame_0.png\n/data/faces/HDTF/real/b/frame_0.png\n/data/faces/unused/c/frame.png\n", encoding="utf-8")
            mod.prepare(root/"units.csv", root/"frames.txt", root/"prepared")
            rows = read_manifest(root/"prepared"/"manifest.csv")
            self.assertEqual([r["split"] for r in rows], ["train", "validation"])
            self.assertTrue(all(r["label"] == "real" for r in rows))

    def test_end_to_end_three_roles_manual_threshold_and_paper_metrics(self):
        from leyva_bnn.metrics import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roles = ["train"]*3 + ["validation"]*4 + ["test"]*4
            rows = [dict(sample_id=str(i), source_id="s"+str(i), video_id="v"+str(i),
                         split=role, label="fake" if i == 6 or i >= 9 else "real", feature_index=i)
                    for i, role in enumerate(roles)]
            manifest, array, meta = root/"manifest.csv", root/"features.npy", root/"metadata.json"
            write_rows(manifest, rows)
            np.save(str(array), np.random.RandomState(3).normal(0, .001, (len(rows), 1024)).astype(np.float32))
            write_json(meta, dict(feature_unit="frame", normalization="none", dimension=1024,
                                  temporal_reduction="none",
                                  encoder_kind="finetuned_gend", checkpoint_sha256="synthetic-test",
                                  manifest_sha256=sha256(manifest), features_sha256=sha256(array)))
            result = train(small_config(), manifest, root/"run", array, meta)
            self.assertEqual(result["updates"], 4)  # 3 samples -> batches 2+1, repeated twice.
            with (root/"run"/"history.csv").open(encoding="utf-8-sig", newline="") as stream:
                history = list(csv.DictReader(stream))
            self.assertTrue(all(int(r["observations_seen"]) == 3 and int(r["unique_observations_seen"]) == 3
                                for r in history))
            predict(root/"run"/"best.pt", manifest, root/"validation", "validation", array, meta)
            decision = root/"decision.json"
            set_threshold(root/"validation"/"frame_scores.csv", decision, threshold=0.0)
            scores = predict(root/"run"/"best.pt", manifest, root/"test", "test", array, meta)
            self.assertEqual(len(scores), 4)
            self.assertFalse((root/"test"/"video_scores.csv").exists())
            self.assertTrue((root/"test"/"frame_sequences.npz").exists())
            metrics = evaluate(root/"test"/"frame_scores.csv", root/"evaluation", decision)
            self.assertEqual(metrics["score_unit"], "frame")
            self.assertEqual(metrics["real"], 2)
            self.assertEqual(metrics["fake"], 2)
            self.assertEqual(metrics["primary_metric"], "mAP")
            self.assertFalse((root/"evaluation"/"diagnostics.json").exists())
            with self.assertRaises(ValueError):
                set_threshold(root/"test"/"frame_scores.csv", root/"forbidden.json", 0.0)
            with self.assertRaises(FileExistsError):
                train(small_config(), manifest, root/"run", array, meta)

    def test_temporal_layout_preserves_every_frame_and_orders_indices(self):
        from leyva_bnn.temporal import sequence_layout
        rows = [dict(sample_id="late", video_id="v", label="real", frame_index=30,
                     feature_index=0, timestamp_seconds=1.0),
                dict(sample_id="early", video_id="v", label="real", frame_index=0,
                     feature_index=1, timestamp_seconds=0.0),
                dict(sample_id="other", video_id="w", label="fake", frame_index=7,
                     feature_index=2)]
        arrays, summaries = sequence_layout(rows)
        np.testing.assert_array_equal(arrays["offsets"], [0, 2, 3])
        np.testing.assert_array_equal(arrays["row_indices"], [1, 0, 2])
        np.testing.assert_array_equal(arrays["feature_indices"], [1, 0, 2])
        np.testing.assert_array_equal(arrays["frame_indices"], [0, 30, 7])
        self.assertEqual(len(arrays["sample_ids"]), 3)
        self.assertTrue(all(s["temporal_reduction"] == "none" for s in summaries))
        with self.assertRaises(ValueError):
            small_config(feature_unit="video").validate()
        with self.assertRaises(ValueError):
            small_config(temporal_reduction="mean").validate()

    def test_bundled_gend_files_match_original_snapshot(self):
        root = Path(__file__).resolve().parents[1]
        provenance = json.loads((root/"third_party/GenD_PROVENANCE.json").read_text())
        self.assertTrue(provenance["unchanged_copy"])
        self.assertTrue((root/"third_party/GenD/LICENSE").is_file())
        excluded = set(provenance.get("publication_exclusions", {}))
        self.assertTrue(all(p.startswith(("datasets/", "media/")) or p.endswith(".txt.gz") for p in excluded))
        for item in provenance["files"]:
            path = root/"third_party/GenD"/item["path"]
            if item["path"] in excluded and not path.exists():
                continue  # Distribution omits images/unused CLIP vocabulary, never PE source.
            self.assertEqual(sha256(path), item["sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
