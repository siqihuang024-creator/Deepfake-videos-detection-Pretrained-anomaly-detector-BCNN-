"""Create an independently hashed L2 cache; never overwrite raw GenD features."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leyva_bnn.data import read_manifest, sha256


def derive(source, out, allow_final_test=False):
    source, out = Path(source), Path(out)
    if out.exists():
        raise FileExistsError("Choose a new L2 cache directory; never overwrite raw features")
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8-sig"))
    required = {"normalization": "none", "feature_unit": "frame", "temporal_reduction": "none",
                "dimension": 1024, "encoder_kind": "finetuned_gend"}
    if any(metadata.get(key) != value for key, value in required.items()) or not metadata.get("checkpoint_sha256"):
        raise ValueError("Requires a provenance-checked raw GenD frame cache")
    hashes = {name: sha256(source / name) for name in ("features.npy", "manifest.csv", "metadata.json")}
    if hashes["features.npy"] != metadata.get("features_sha256") or hashes["manifest.csv"] != metadata.get("manifest_sha256"):
        raise ValueError("Raw cache hash mismatch")
    rows = read_manifest(source / "manifest.csv")
    if not allow_final_test and any(row["split"] == "test" for row in rows):
        raise ValueError("Final-test conversion requires explicit --allow-final-test after protocol freeze")
    raw = np.load(str(source / "features.npy"), mmap_mode="r", allow_pickle=False)
    if raw.dtype != np.float32 or raw.shape != (len(rows), 1024):
        raise ValueError("Expected float32 Nx1024 matching the manifest")
    if sorted(int(row["feature_index"]) for row in rows) != list(range(len(rows))):
        raise ValueError("Feature indices must form a bijection; no selection or reordering is performed")
    # Validate before creating output; an invalid vector is never silently dropped.
    raw_norms = np.empty(len(raw), dtype=np.float32)
    for start in range(0, len(raw), 4096):
        block = torch.from_numpy(np.asarray(raw[start:start+4096]).copy())
        norms = block.norm(dim=1)
        if not torch.isfinite(block).all() or not torch.isfinite(norms).all() or not (norms >= 1e-12).all():
            raise ValueError("Nonfinite/zero/tiny raw vector; stop without dropping members")
        raw_norms[start:start+len(block)] = norms.numpy()
    out.mkdir(parents=True, exist_ok=False)
    target = np.lib.format.open_memmap(str(out / "features.npy"), mode="w+", dtype=np.float32, shape=raw.shape)
    for start in range(0, len(raw), 4096):
        block = torch.from_numpy(np.asarray(raw[start:start+4096]).copy())
        target[start:start+len(block)] = F.normalize(block, p=2, dim=1, eps=1e-12).numpy()
    target.flush()
    del target, raw
    shutil.copyfile(str(source / "manifest.csv"), str(out / "manifest.csv"))
    np.save(str(out / "source_norms.npy"), raw_norms)
    adapter = dict(kind="l2_per_frame_v1", eps=1e-12, stage="GenD features before frame BNN",
                   fitted_parameters=False, source_normalization="none",
                   source_features_sha256=hashes["features.npy"], source_manifest_sha256=hashes["manifest.csv"],
                   source_metadata_sha256=hashes["metadata.json"], script_sha256=sha256(__file__),
                   source_norms_sha256=sha256(out / "source_norms.npy"),
                   source_norm_min=float(raw_norms.min()), source_norm_max=float(raw_norms.max()))
    result = dict(metadata, normalization="l2", input_adapter=adapter, samples=len(rows),
                  manifest_sha256=sha256(out / "manifest.csv"), features_sha256=sha256(out / "features.npy"))
    result["adapter_environment"] = {"torch": torch.__version__, "numpy": np.__version__, "device": "cpu"}
    if any(sha256(source / name) != value for name, value in hashes.items()):
        raise ValueError("Source cache changed during conversion")
    (out / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    completion = dict(complete=True, frames=len(rows), normalization="l2", source_unchanged=True,
                      manifest_sha256=result["manifest_sha256"], features_sha256=result["features_sha256"],
                      bnn_changed=False, final_test_read=any(r["split"] == "test" for r in rows))
    (out / "completion.json").write_text(json.dumps(completion, indent=2), encoding="utf-8")
    return completion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-final-test", action="store_true")
    args = parser.parse_args()
    print("CACHE_ADAPTED: " + json.dumps(derive(args.source, args.out, args.allow_final_test)), flush=True)
