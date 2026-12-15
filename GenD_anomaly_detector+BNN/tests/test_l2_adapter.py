import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from leyva_bnn.config import Config
from leyva_bnn.data import feature_contract, sha256
from leyva_bnn.engine import Engine
from leyva_bnn.workflows import write_json, write_rows
from scripts.derive_l2_cache import derive

ROOT = Path(__file__).resolve().parents[1]


def fixture(source, zero=False, final_test=False):
    source.mkdir()
    rows = [dict(sample_id=str(i), source_id=str(i), video_id=str(i), feature_index=i,
                 split="train" if i == 0 else "test" if final_test else "validation",
                 label="fake" if i == 2 else "real") for i in range(3)]
    values = np.zeros((3, 1024), dtype=np.float32)
    values[:, :2] = [[3., 4.], [8., -6.], [-5., 12.]]
    if zero:
        values[0] = 0.
    np.save(str(source / "features.npy"), values)
    write_rows(source / "manifest.csv", rows)
    write_json(source / "metadata.json", dict(encoder_kind="finetuned_gend", checkpoint_sha256="synthetic",
               dimension=1024, feature_unit="frame", temporal_reduction="none", normalization="none",
               features_sha256=sha256(source / "features.npy"), manifest_sha256=sha256(source / "manifest.csv")))
    return values


class L2AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_derivation_matches_existing_torch_rule_and_preserves_source_members(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "raw", Path(folder) / "l2"
            raw = fixture(source)
            before = {name: sha256(source / name) for name in ("features.npy", "manifest.csv", "metadata.json")}
            result = derive(source, out)
            self.assertTrue(result["source_unchanged"])
            actual = np.load(str(out / "features.npy"), allow_pickle=False)
            np.testing.assert_array_equal(actual, F.normalize(torch.from_numpy(raw), dim=1).numpy())
            self.assertEqual(sha256(out / "manifest.csv"), before["manifest.csv"])
            self.assertEqual({name: sha256(source / name) for name in before}, before)
            cfg = Config(target_value=1., assumption_note="Synthetic adapter test", feature_normalization="l2",
                         input_adapter_profile="gend_frame_l2_v1")
            checked, _ = feature_contract(out / "features.npy", out / "metadata.json", out / "manifest.csv", cfg)
            del checked
            with self.assertRaises(FileExistsError):
                derive(source, out)

    def test_zero_and_final_test_members_are_not_silently_normalized_or_dropped(self):
        for zero, final_test in ((True, False), (False, True)):
            with tempfile.TemporaryDirectory() as folder:
                source, out = Path(folder) / "raw", Path(folder) / "l2"
                fixture(source, zero, final_test)
                with self.assertRaises(ValueError):
                    derive(source, out)
                self.assertFalse(out.exists())

    def test_registered_contract_rejects_relabelled_raw_vectors(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "raw", Path(folder) / "l2"
            fixture(source)
            derive(source, out)
            bad = np.load(str(out / "features.npy"), allow_pickle=False) * 2
            np.save(str(out / "features.npy"), bad)
            metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            metadata["features_sha256"] = sha256(out / "features.npy")
            write_json(out / "metadata.json", metadata)
            cfg = Config(target_value=1., assumption_note="Synthetic adapter test", feature_normalization="l2",
                         input_adapter_profile="gend_frame_l2_v1")
            with self.assertRaisesRegex(ValueError, "unit-norm"):
                feature_contract(out / "features.npy", out / "metadata.json", out / "manifest.csv", cfg)

    def test_registered_frame_profile_keeps_bnn_hyperparameters_initialization_and_forward(self):
        raw = Config.load(ROOT / "configs/gend_finetuned.json")
        adapted = Config.load(ROOT / "configs/gend_finetuned_l2_registered.json").validate(training=True)
        left, right = raw.to_dict(), adapted.to_dict()
        for key in ("feature_normalization", "input_adapter_profile", "assumption_note"):
            left.pop(key)
            right.pop(key)
        self.assertEqual(left, right)
        a, b = Engine(raw), Engine(adapted)
        for name, value in a.detector.state_dict().items():
            self.assertTrue(torch.equal(value, b.detector.state_dict()[name]))
        x = torch.zeros(2, 1024)
        x[:, 0] = 1.
        torch.testing.assert_close(a.predict(x, draws=2)["genuine_score"],
                                   b.predict(x, draws=2)["genuine_score"], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "only to L2 GenD frames"):
            replace(adapted, temporal_model="tcn").validate()
        with self.assertRaisesRegex(ValueError, "Formal reference profile"):
            replace(raw, feature_normalization="l2").validate(training=True)


if __name__ == "__main__":
    unittest.main()
