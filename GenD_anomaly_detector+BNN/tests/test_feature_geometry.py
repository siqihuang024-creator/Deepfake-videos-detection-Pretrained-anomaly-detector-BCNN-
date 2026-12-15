import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.diagnose_feature_geometry import digest, geometry, load_verified, pair_summary


def fixture(root, split="train", reverse_indices=False):
    (root / "features").mkdir()
    values = np.zeros((64, 1024), dtype=np.float32)
    values[:, 0] = np.arange(1, 65)
    np.save(str(root / "features/features.npy"), values)
    rows = [dict(sample_id=str(i), source_id="source-" + str(i // 32),
                 video_id="video-" + str(i // 32), dataset="fixture", engine="",
                 split=split, label="real", frame_index=i % 32, timestamp_seconds=i % 32 / 25.,
                 feature_index=63 - i if reverse_indices else i) for i in range(64)]
    for relative in ("features/manifest.csv", "pilot_manifest.csv"):
        with (root / relative).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    metadata = dict(normalization="none", feature_unit="frame", dimension=1024, samples=64,
                    checkpoint_sha256="fixture", features_sha256=digest(root / "features/features.npy"),
                    manifest_sha256=digest(root / "features/manifest.csv"),
                    source_manifest_sha256=digest(root / "pilot_manifest.csv"))
    (root / "features/metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    coverage = dict(attempted=2, windows=2, frames=64)
    completion = dict(complete=True, bnn_updates=0, final_test_read=False,
                      cache_metadata=metadata, coverage=coverage)
    (root / "completion.json").write_text(json.dumps(completion), encoding="utf-8")
    (root / "video_ledger.json").write_text(json.dumps(
        [dict(status="diagnostic_window_written") for _ in range(2)]), encoding="utf-8")


class FeatureGeometryTests(unittest.TestCase):
    def test_pair_counts_and_common_energy_are_exact(self):
        x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        ids = ["a", "a", "b", "b"]
        pairs = pair_summary(x, ids)
        self.assertEqual(pairs["all_pairs"]["count"], 6)
        self.assertEqual(pairs["within_video"]["count"], 2)
        self.assertEqual(pairs["within_video"]["mean"], 1.)
        self.assertEqual(pairs["between_video"]["count"], 4)
        self.assertEqual(pairs["between_video"]["mean"], 0.)
        rows = [dict(video_id=v, frame_index=i % 2) for i, v in enumerate(ids)]
        result = geometry(x, rows)
        self.assertAlmostEqual(result["mean_energy_fraction"], .5)
        self.assertAlmostEqual(result["uncentered_second_moment"]["participation_rank"], 2.)

    def test_indices_determine_array_alignment_not_manifest_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root, reverse_indices=True)
            x, rows, info = load_verified(root)
            self.assertEqual(x[0, 0], 64.)
            self.assertEqual(x[-1, 0], 1.)
            self.assertEqual(info["coverage"]["frames"], 64)

    def test_corrupted_array_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            with (root / "features/features.npy").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_verified(root)

    def test_final_test_rows_are_rejected_even_with_matching_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root, split="test")
            with self.assertRaisesRegex(ValueError, "Only real train"):
                load_verified(root)


if __name__ == "__main__":
    unittest.main()
