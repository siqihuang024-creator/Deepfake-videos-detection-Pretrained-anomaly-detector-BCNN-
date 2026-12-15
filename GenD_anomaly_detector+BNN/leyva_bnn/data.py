"""Three-role frame manifests; labels never implicitly become regression targets."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


SPLITS = {"train", "validation", "test"}


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "video_id", "source_id", "split", "label"}
    if not rows or any(not required.issubset(r) for r in rows):
        raise ValueError("Manifest requires " + ", ".join(sorted(required)))
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample_id")
    source_roles = {}
    video_roles = {}
    for r in rows:
        if any(not r[k].strip() for k in required) or r["split"] not in SPLITS or r["label"] not in ("real", "fake"):
            raise ValueError("Invalid manifest row: " + r["sample_id"])
        if r["split"] == "train" and r["label"] != "real":
            raise ValueError("Only real observations may enter training")
        for registry, key in ((source_roles, r["source_id"]), (video_roles, r["video_id"])):
            registry.setdefault(key, set()).add(r["split"])
    if any(len(v) != 1 for v in source_roles.values()) or any(len(v) != 1 for v in video_roles.values()):
        raise ValueError("A source/video crosses dataset roles")
    return rows


def image_transform(image):
    """Author stable Resize(256), CenterCrop(224), ToTensor, ImageNet RGB normalization."""
    image = image.convert("RGB")
    w, h = image.size
    size = (256, int(256 * h / w)) if w <= h else (int(256 * w / h), 256)
    image = image.resize(size, Image.BILINEAR)
    left, top = int(round((size[0] - 224) / 2)), int(round((size[1] - 224) / 2))
    image = image.crop((left, top, left + 224, top + 224))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255
    return (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor([.229, .224, .225])[:, None, None]


class Observations(Dataset):
    def __init__(self, rows, config, features=None, image_root=None):
        self.rows, self.config = rows, config
        self.features, self.image_root = features, Path(image_root or ".")
        if not rows:
            raise ValueError("The requested split is empty")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.features is None:
            path = Path(row["path"])
            path = path if path.is_absolute() else self.image_root / path
            with Image.open(str(path)) as image:
                x = image_transform(image)
        else:
            k = int(row["feature_index"])
            if not 0 <= k < len(self.features):
                raise ValueError("Feature index out of bounds")
            x = torch.from_numpy(np.asarray(self.features[k], dtype=np.float32).copy())
            if x.shape != (self.config.input_dim,) or not torch.isfinite(x).all():
                raise ValueError("Invalid per-frame feature vector")
        if self.config.target_mode == "constant":
            value = self.config.target_value
        else:
            value = row.get("target")
        if value is None or value == "" or not math.isfinite(float(value)):
            raise ValueError("An explicit finite y_n is required; labels are not regression targets")
        return x, torch.tensor(float(value), dtype=torch.float32), index


def feature_contract(array_path, metadata_path, manifest_path, config):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8-sig"))
    expected = {"feature_unit": config.feature_unit, "normalization": config.feature_normalization,
                "temporal_reduction": "none",
                "dimension": config.input_dim, "manifest_sha256": sha256(manifest_path),
                "features_sha256": sha256(array_path)}
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError("Feature contract/hash mismatch; old SVDD caches are not silently reused")
    if metadata.get("encoder_kind") != "finetuned_gend" or not metadata.get("checkpoint_sha256"):
        raise ValueError("Mainline requires provenance from the previously fine-tuned GenD")
    features = np.load(str(array_path), mmap_mode="r", allow_pickle=False)
    if features.ndim != 2 or features.shape[1] != config.input_dim or features.dtype != np.float32:
        raise ValueError("Expected float32 Nx1024 features")
    if config.input_adapter_profile == "gend_frame_l2_v1":
        adapter = metadata.get("input_adapter", {})
        required = {"kind": "l2_per_frame_v1", "eps": 1e-12, "stage": "GenD features before frame BNN",
                    "fitted_parameters": False, "source_normalization": "none"}
        if any(adapter.get(key) != value for key, value in required.items()) or any(
                not adapter.get(key) for key in ("source_features_sha256", "source_metadata_sha256", "script_sha256")):
            raise ValueError("Registered L2 adapter provenance missing or incompatible")
        for start in range(0, len(features), 4096):
            block = np.asarray(features[start:start+4096], dtype=np.float64)
            norms = np.linalg.norm(block, axis=1)
            if not np.isfinite(block).all() or not np.allclose(norms, 1., rtol=1e-5, atol=1e-6):
                raise ValueError("Registered L2 cache must contain finite unit-norm vectors")
    return features, metadata
