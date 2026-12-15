"""Check continuity guards before running a real-video diagnostic remotely."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "face_pilot", Path(__file__).resolve().parents[1] / "scripts/pilot_consecutive_faces.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def record(index, **changes):
    row = {"decoded_frame_index": index, "time_seconds": index / 25.,
           "reason": "ok", "box": [0., 0., 100., 100.], "pixel_change": 0.}
    row.update(changes)
    return row


class ConsecutivePilotTests(unittest.TestCase):
    def test_center_and_native_unequal_intervals(self):
        rows = [record(i, time_seconds=(i / 25. + (i % 2) * .001)) for i in range(64)]
        selected, longest = pilot.select_window(rows)
        self.assertEqual(longest, 64)
        self.assertEqual([r["decoded_frame_index"] for r in selected], list(range(16, 48)))

    def test_missing_frame_cannot_be_removed_and_renumbered(self):
        rows = [record(i) for i in range(33) if i != 16]
        selected, longest = pilot.select_window(rows)
        self.assertEqual(selected, [])
        self.assertEqual(longest, 16)

    def test_multiface_invalid_geometry_and_missing_time_break_runs(self):
        for replacement in ({"reason": "face_count_not_one"}, {"reason": "invalid_geometry"},
                            {"time_seconds": None}, {"time_seconds": float("nan")}):
            rows = [record(i) for i in range(33)]
            rows[16].update(replacement)
            self.assertEqual(pilot.select_window(rows)[0], [])

    def test_geometric_jump_pixel_cut_and_reversed_timestamp_break_runs(self):
        for replacement in ({"box": [300., 300., 400., 400.]},
                            {"pixel_change": 1.}, {"time_seconds": .1}):
            rows = [record(i) for i in range(33)]
            rows[16].update(replacement)
            self.assertEqual(pilot.select_window(rows)[0], [])

    def test_equal_length_runs_choose_earlier_and_exact32_works(self):
        rows = [record(i) for i in range(65)]
        rows[32]["reason"] = "corrupt_frame"
        selected, longest = pilot.select_window(rows)
        self.assertEqual(longest, 32)
        self.assertEqual([r["decoded_frame_index"] for r in selected], list(range(32)))

    def test_expanded_selection_preserves_roles_and_is_score_independent(self):
        definitions = [{"identity": str(i), "split": "train" if i < 1224 else "test"}
                       for i in range(1000, 1280)]
        training, validation = pilot.identity_partition(definitions)
        hdtf = [{"dataset": "HDTF", "split": "train", "rel_path": "HDTF/{}.mp4".format(i),
                 "source_clip": str(i)} for i in range(16)]
        real = [{"identity": r["identity"], "video-file": r["identity"] + ".mp4"}
                for r in definitions]
        held = sorted(validation)
        train_id = sorted(training)[0]
        fake = []
        for engine in pilot.ENGINES:
            for index in range(10):
                fake.append({"engine": engine, "video-file": "{}.mp4".format(index), "kind": "synthetic",
                             "identity-source": held[index], "identity-target": held[index + 1]})
            fake.append({"engine": engine, "video-file": "cross_role.mp4", "kind": "synthetic",
                         "identity-source": train_id, "identity-target": held[0]})
            fake.append({"engine": engine, "video-file": "official_test.mp4", "kind": "synthetic",
                         "identity-source": "1279", "identity-target": "1279"})
        selected = pilot.expanded_samples(hdtf, definitions, real, fake)
        self.assertEqual(len(selected), 48)
        self.assertEqual(selected, pilot.expanded_samples(list(reversed(hdtf)), list(reversed(definitions)),
                                                         list(reversed(real)), list(reversed(fake))))
        for row in selected:
            if row["label"] == "fake":
                self.assertEqual(row["role"], "validation")
                self.assertIn(row["identity_source"], validation)
                self.assertIn(row["identity_target"], validation)
            elif row["dataset"] == "DeepSpeak-v2":
                pool = validation if row["role"] == "validation" else training
                self.assertIn(row["identity"], pool)
        self.assertEqual([sum(r.get("engine") == engine for r in selected) for engine in pilot.ENGINES], [4] * 6)
        coverage = pilot.cohort_coverage([dict(r, status="error" if i % 2 else "diagnostic_window_written")
                                        for i, r in enumerate(selected)])
        self.assertEqual(sum(r["attempted"] for r in coverage), 48)
        self.assertEqual(sum(r["errors"] for r in coverage), 24)

    def test_insufficient_validation_fake_pool_does_not_use_cross_role_fallback(self):
        with self.assertRaisesRegex(ValueError, "Insufficient eligible metadata"):
            pilot.ranked_take([{"relative_path": "only-one.mp4"}], 4, "validation-fake")


if __name__ == "__main__":
    unittest.main()
