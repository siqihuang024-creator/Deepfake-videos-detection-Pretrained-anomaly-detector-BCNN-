import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from leyva_bnn.data import read_manifest
from leyva_bnn.metrics import evaluate, paper_rows
from leyva_bnn.postprocess import degrade_image, validate_degradation
from leyva_bnn.reporting import compare_results, plot_scores
from leyva_bnn.workflows import extract, set_threshold, write_json, write_rows


def score_rows(split="validation"):
    return [dict(sample_id=str(i), video_id=str(i), source_id=str(i), split=split,
                 label="real" if i < 2 else "fake", score_unit="video", dataset="SYNTHETIC",
                 method="" if i < 2 else ("A" if i == 2 else "B"), genuine_score=v)
            for i, v in enumerate([3.0, 2.0, 1.0, -1.0])]


class ReportingTests(unittest.TestCase):
    def test_only_three_roles_fake_validation_allowed_but_fake_training_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"manifest.csv"
            r = score_rows()[2]
            write_rows(p, [r])
            self.assertEqual(read_manifest(p)[0]["label"], "fake")
            for split in ("dev", "calibration", "train"):
                write_rows(p, [dict(r, split=split)])
                with self.assertRaises(ValueError):
                    read_manifest(p)

    def test_manual_validation_threshold_and_threshold_free_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation, test = root/"validation.csv", root/"test.csv"
            write_rows(validation, score_rows())
            write_rows(test, score_rows("test"))
            plotted = plot_scores(validation, root/"plots")
            self.assertFalse(plotted["threshold_selected"])
            for value in (0.0, 100.0):
                rule = root/("threshold_"+str(value)+".json")
                result = set_threshold(validation, rule, value, note="SYNTHETIC TEST ONLY")
                self.assertEqual(result["labels_inspected"], ["fake", "real"])
                stats = evaluate(test, root/("report_"+str(value)), rule)
                self.assertEqual(stats["mAP"], 1.0)
                self.assertNotIn("auroc_fake", stats)
                self.assertTrue((root/("report_"+str(value))/"report.html").exists())
                self.assertFalse((root/("report_"+str(value))/"diagnostics.json").exists())
            with self.assertRaisesRegex(ValueError, "never test"):
                set_threshold(test, root/"forbidden.json", 0.0)
            with self.assertRaises(ValueError):
                set_threshold(validation, root/"nan.json", float("nan"))
            mixed = root/"mixed.csv"
            write_rows(mixed, score_rows()+score_rows("test"))
            with self.assertRaises(ValueError):
                evaluate(mixed, root/"mixed_report")

    def test_generator_rows_reuse_own_dataset_reals_and_missing_reals_rejected(self):
        rows = score_rows("test")
        table = paper_rows(rows, "TCN", .8)
        self.assertEqual(len(table), 2)
        self.assertTrue(all(r["Real"] == 2 and r["Fake"] == 1 and r["mAP"] == 1 for r in table))
        rows[-1]["dataset"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "own real reference"):
            paper_rows(rows)

    def test_threshold_checkpoint_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation_dir, test_dir = root/"validation", root/"test"
            validation_dir.mkdir()
            test_dir.mkdir()
            write_rows(validation_dir/"scores.csv", score_rows())
            write_rows(test_dir/"scores.csv", score_rows("test"))
            write_json(validation_dir/"scoring.json", {"checkpoint_sha256": "A"})
            write_json(test_dir/"scoring.json", {"checkpoint_sha256": "B"})
            set_threshold(validation_dir/"scores.csv", root/"threshold.json", 0.0)
            with self.assertRaisesRegex(ValueError, "different checkpoint"):
                evaluate(test_dir/"scores.csv", root/"bad", root/"threshold.json")

    def test_degradation_families_change_pixels_and_preserve_required_shapes(self):
        image = Image.fromarray(np.random.RandomState(3).randint(0, 256, (32, 32, 3), dtype=np.uint8))
        self.assertEqual(degrade_image(image, "resize", .25).size, (8, 8))
        self.assertEqual(degrade_image(image, "resize", .5).size, (16, 16))
        for kind, severity in (("blur", 1.5), ("jpeg", 20)):
            other = degrade_image(image, kind, severity)
            self.assertEqual(other.size, image.size)
            self.assertFalse(np.array_equal(np.asarray(other), np.asarray(image)))
        for kind, severity in (("none", 1), ("jpeg", 0), ("resize", 2), ("blur", -1)):
            with self.assertRaises(ValueError):
                validate_degradation(kind, severity)

    def test_test_only_degradation_extraction_records_conditions_without_touching_train(self):
        class FakeEncoder(torch.nn.Module):
            def __init__(self, *args):
                super().__init__()
                self.provenance = {"encoder_kind": "finetuned_gend", "checkpoint_sha256": "synthetic"}
            def preprocess(self, image):
                return torch.tensor(np.asarray(image.resize((4, 4))).copy(), dtype=torch.float32).permute(2, 0, 1)
            def forward(self, x, normalization):
                return x.mean(dim=(1, 2, 3))[:, None].repeat(1, 1024)
        with tempfile.TemporaryDirectory() as tmp, patch("leyva_bnn.gend.FineTunedGenD", FakeEncoder):
            root = Path(tmp)
            image = root/"image.png"
            Image.new("RGB", (16, 16), "red").save(str(image))
            rows = [dict(sample_id=s, video_id=s, source_id=s, split=s, label="real", path=str(image))
                    for s in ("train", "validation", "test")]
            manifest = root/"manifest.csv"
            write_rows(manifest, rows)
            with self.assertRaisesRegex(ValueError, "test images only"):
                extract(manifest, "unused", root/"bad", degradation="resize", severity=.5)
            info = extract(manifest, "unused", root/"features", split="test", degradation="resize", severity=.5)
            self.assertEqual(info["samples"], 1)
            output = read_manifest(root/"features"/"manifest.csv")
            self.assertEqual(output[0]["condition"], "resize")
            self.assertEqual(output[0]["split"], "test")
            self.assertEqual(read_manifest(manifest)[0]["split"], "train")

    def test_comparison_uses_measured_map_and_rejects_mixed_units(self):
        from leyva_bnn.metrics import MAP_DEFINITION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = paper_rows(score_rows("test"), "TCN", .8)
            for r in table:
                r.update(Condition="resize", Severity=.5)
            path = root/"metrics.json"
            write_json(path, {"mAP_definition": MAP_DEFINITION, "score_unit": "video", "per_synthesizer": table})
            summary = compare_results([str(path)], root/"comparison")
            self.assertEqual(summary["rows"], 2)
            self.assertTrue((root/"comparison"/"postprocessing_mAP.png").exists())
            second = root/"other.json"
            write_json(second, {"mAP_definition": MAP_DEFINITION, "score_unit": "frame", "per_synthesizer": table})
            with self.assertRaises(ValueError):
                compare_results([str(path), str(second)], root/"bad")


if __name__ == "__main__":
    unittest.main(verbosity=2)
