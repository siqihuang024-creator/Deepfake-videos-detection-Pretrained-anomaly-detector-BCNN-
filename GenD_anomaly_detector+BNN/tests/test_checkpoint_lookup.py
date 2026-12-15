import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT=Path(__file__).resolve().parents[1]/"scripts/locate_gend_checkpoint.py"
spec=importlib.util.spec_from_file_location("checkpoint_lookup",str(SCRIPT))
lookup=importlib.util.module_from_spec(spec)
spec.loader.exec_module(lookup)


class CheckpointLookupTests(unittest.TestCase):
    def test_hash_verification_and_missing_checkpoint_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"work/experiment/runs"
            folder.mkdir(parents=True)
            model=root/"chosen.ckpt"
            model.write_bytes(b"synthetic checkpoint bytes")
            expected=hashlib.sha256(model.read_bytes()).hexdigest()
            selection=folder/"ablation_selection.json"
            selection.write_text(json.dumps(dict(ablation_run="ln_b128_s42",checkpoint=str(model),checkpoint_sha256=expected)),encoding="utf-8")
            result=lookup.locate(root,expected)
            self.assertTrue(result["verified"])
            model.write_bytes(b"changed")
            self.assertEqual(lookup.locate(root,expected)["matches"][0]["status"],"hash_mismatch")
            model.unlink()
            self.assertEqual(lookup.locate(root,expected)["matches"][0]["status"],"recorded_checkpoint_missing")

    def test_unrelated_selection_is_not_used_and_unreadable_json_remains_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"work/experiment"
            folder.mkdir(parents=True)
            p=folder/"ablation_selection.json"
            p.write_text(json.dumps(dict(ablation_run="another_run",checkpoint_sha256="unknown")),encoding="utf-8")
            result=lookup.locate(root)
            self.assertEqual(result["matches"],[])
            self.assertTrue(result["search_complete"])
            p.write_text("invalid JSON",encoding="utf-8")
            self.assertFalse(lookup.locate(root)["search_complete"])


if __name__=="__main__":
    unittest.main(verbosity=2)
