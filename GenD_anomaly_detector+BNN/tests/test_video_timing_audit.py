"""Scope isolation and timestamp availability checks; no remote video required."""
import importlib.util
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "timing_audit", Path(__file__).resolve().parents[1] / "scripts/audit_video_timing.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class TimingAuditTests(unittest.TestCase):
    def test_scope_keeps_test_and_cross_role_fake_videos_out(self):
        definitions = [{"identity": str(i), "split": "train" if i < 1224 else "test"}
                       for i in range(1000, 1280)]
        ids = sorted(r["identity"] for r in definitions if r["split"] == "train")
        random.Random(42).shuffle(ids)
        val, train = set(ids[:45]), set(ids[45:])
        parents = [{"dataset": "HDTF", "split": role, "source_clip": str(i),
                    "rel_path": "HDTF/{}.mp4".format(i)}
                   for i, role in enumerate(("train", "calibration"))]
        parents.append({"dataset": "DFD", "split": "test", "rel_path": "DFD/test.mp4"})
        old = [{"dataset": "DFDC-Kaggle", "split": "dev", "label": str(i),
                "rel_path": "DFDC-Kaggle/raw/{}.mp4".format(i), "source_clip": "pair"} for i in (0, 1)]
        old.append({"dataset": "DFDC-Kaggle", "split": "test", "label": "1", "rel_path": "reserved.mp4"})
        real = [{"identity": r["identity"], "video-file": r["identity"] + ".mp4"} for r in definitions]
        v1, v2 = sorted(val)[:2]
        t1 = sorted(train)[0]
        fake = [{"identity-source": source, "identity-target": target, "engine": "memo", "video-file": name}
                for source, target, name in [(v1, v2, "valid.mp4"), (t1, v1, "cross.mp4"),
                                             (t1, t1, "train_fake.mp4"), ("1279", "1279", "test_fake.mp4")]]
        rows = audit.build_candidates(parents, old, definitions, real, fake)
        self.assertEqual(len(rows), 229)
        ds = [r for r in rows if r["dataset"] == "DeepSpeak-v2"]
        self.assertEqual(sum(r["role"] == "training_candidate" for r in ds), 179)
        self.assertEqual(sum(r["label"] == "fake" for r in ds), 1)
        self.assertEqual(sum(r["label"] == "real" and r["role"] == "validation" for r in ds), 45)
        self.assertFalse(any("1279" in r["relative_path"] or r["dataset"] == "DFD" for r in rows))

    def test_header_fraction_and_unknown_fps_are_not_sampling_decisions(self):
        value = audit.parse_header({"streams": [{"codec_name": "vp9", "avg_frame_rate": "30000/1001",
                                                "r_frame_rate": "30/1", "time_base": "1/1000"}]})
        self.assertAlmostEqual(value["avg_fps"], 30000 / 1001)
        self.assertAlmostEqual(value["header_estimated_32_frame_span"], 31 * 1001 / 30000)
        self.assertFalse(value["header_estimate_exceeds_1p28s"])
        unknown = audit.parse_header({"streams": [{"avg_frame_rate": "0/0"}]})
        self.assertIsNone(unknown["avg_fps"])
        self.assertIsNone(unknown["header_estimate_exceeds_1p28s"])

    def test_1280ms_cannot_contain_32_unique_frames_at_7_5fps(self):
        times = [i / 7.5 for i in range(37)]
        self.assertEqual(audit.count_within_span(times, 1.28), 10)
        self.assertEqual(audit.count_within_span(times, 2.), 16)
        self.assertEqual(audit.count_within_span(times, 4.2), 32)
        self.assertIsNone(audit.count_within_span([0., .1, .1, .2], 1.28))
        self.assertIsNone(audit.count_within_span([0., None, .2], 1.28))

    def test_62fps_is_a_possible_regular_timestamp_sequence(self):
        times = [i / 62 for i in range(200)]
        self.assertAlmostEqual(times[31] - times[0], .5)
        self.assertEqual(audit.count_within_span(times, 1.28), 80)

    def test_header_probe_failure_remains_in_denominator(self):
        good = dict(dataset="D", role="validation", label="fake", engine="E", status="ok",
                    avg_fps=15., codec_name="h264", avg_frame_rate="15/1", header_estimate_exceeds_1p28s=True)
        bad = dict(dataset="D", role="validation", label="fake", engine="E", status="error")
        group = audit.aggregate([good, bad])[0]
        self.assertEqual((group["videos"], group["ok"], group["errors"]), (2, 1, 1))

    def test_pts_probe_accepts_zero_and_rejects_empty_decode(self):
        args = SimpleNamespace(ffprobe="ffprobe", data_root=Path("/unused"))
        data = {"frames": [{"best_effort_timestamp_time": str(i / 62)} for i in range(64)]}
        response = SimpleNamespace(returncode=0, stdout=json.dumps(data), stderr="")
        with patch.object(audit.subprocess, "run", return_value=response):
            value = audit.check_pts("validation.mp4", args, {})
        self.assertEqual(value["full_ffprobe_frame_count"], 64)
        self.assertEqual(value["missing_timestamps"], 0)
        self.assertEqual(value["nonincreasing_steps"], 0)
        self.assertAlmostEqual(value["step_median"], 1 / 62)
        response.stdout = '{"frames": []}'
        with patch.object(audit.subprocess, "run", return_value=response):
            with self.assertRaisesRegex(ValueError, "No decoded video frames"):
                audit.check_pts("validation.mp4", args, {})


if __name__ == "__main__":
    unittest.main()
