import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from scripts.real_feature_pilot import build_manifest, stats, within
from scripts.build_pilot_bundle import build


def fixture():
    expected=[dict(dataset="HDTF",role="legacy_train_candidate_diagnostic_only",label="real",
                   relative_path="HDTF/raw/videos/a.mp4",source_family="family-a"),
              dict(dataset="DeepSpeak-v2",role="validation",label="real",
                   relative_path="DeepSpeak-v2/extracted/real/a.mp4",identity="283"),
              dict(dataset="DeepSpeak-v2",role="validation",label="fake",
                   relative_path="DeepSpeak-v2/extracted/facefusion/a.mp4",engine="facefusion",
                   kind="face-swap",identity_source="408",identity_target="408")]
    results=[]
    for i,row in enumerate(expected):
        selected=[dict(decoded_frame_index=j,time_seconds=j*.041+(j%2)*.001,
                       crop_file="frame_{:06d}.png".format(j)) for j in range(32)]
        results.append(dict(row,status="diagnostic_window_written",selected=selected,
                            frame_indices=list(range(32)),output_subdirectory=str(i)))
    return expected,dict(complete=True,results=results)


class RealFeaturePilotTests(unittest.TestCase):
    def test_roles_failure_ledger_and_native_vfr_are_preserved(self):
        expected,summary=fixture()
        summary["results"][-1].update(status="no_eligible_window",selected=[],frame_indices=[])
        with tempfile.TemporaryDirectory() as tmp:
            rows,ledger=build_manifest(summary,expected,Path(tmp),verify_files=False)
        self.assertEqual(len(rows),64)
        self.assertEqual(len(ledger),3)
        self.assertEqual(ledger[-1]["frames"],0)
        self.assertEqual({r["split"] for r in rows},{"train","validation"})
        self.assertTrue(all(r["label"]=="real" for r in rows if r["split"]=="train"))
        self.assertEqual(rows[1]["timestamp_seconds"],.042)

    def test_membership_identity_gap_and_path_changes_are_rejected(self):
        expected,summary=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for change in ("identity","gap","crop_path","member"):
                bad=copy.deepcopy(summary)
                if change=="identity":bad["results"][1]["identity"]="222"
                elif change=="gap":bad["results"][0]["selected"][1]["decoded_frame_index"]=50
                elif change=="crop_path":bad["results"][0]["selected"][0]["crop_file"]="../outside.png"
                else:bad["results"].pop()
                with self.assertRaises(ValueError):
                    build_manifest(bad,expected,root,verify_files=False)
            with self.assertRaises(ValueError):within(root,"../outside")

    def test_crop_files_are_checked_and_hashed_before_feature_extraction(self):
        expected,summary=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for result in summary["results"]:
                folder=root/result["output_subdirectory"]
                folder.mkdir()
                for row in result["selected"]:
                    Image.new("RGB",(224,224),(20,30,40)).save(str(folder/row["crop_file"]))
            rows,_=build_manifest(summary,expected,root)
            self.assertEqual(len(rows),96)
            self.assertEqual(len(rows[0]["crop_sha256"]),64)
            Path(rows[0]["path"]).unlink()
            with self.assertRaises(FileNotFoundError):build_manifest(summary,expected,root)

    def test_feature_statistics_use_actual_raw_norms_and_keep_labels_separate(self):
        expected,summary=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            rows,_=build_manifest(summary,expected,Path(tmp),verify_files=False)
        values=np.zeros((len(rows),1024),dtype=np.float32)
        values[:,0]=2.
        groups=stats(values,rows)
        self.assertEqual(len(groups),3)
        self.assertTrue(all(r["norm_median"]==2. for r in groups))
        values[0,0]=np.nan
        with self.assertRaises(ValueError):stats(values,rows)

    def test_bundle_contains_verified_source_only_and_cannot_overwrite(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"code.zip"
            result=build(path)
            self.assertGreater(result["source_files"],10)
            with zipfile.ZipFile(str(path)) as archive:
                names=archive.namelist()
                self.assertIn("scripts/real_feature_pilot.py",names)
                self.assertIn("third_party/GenD/src/encoders/perception_encoder.py",names)
                self.assertFalse(any(Path(n).suffix in (".png",".ckpt",".npy",".npz",".pt") for n in names))
                record=json.loads(archive.read("payload_manifest.json"))
                for name,digest in record["files_sha256"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),digest)
            with self.assertRaises(FileExistsError):build(path)


if __name__=="__main__":
    unittest.main(verbosity=2)
