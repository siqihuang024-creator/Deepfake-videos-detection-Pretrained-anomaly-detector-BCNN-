"""Offline loading of the user's fine-tuned PE checkpoint; never downloads official weights."""
import __future__
import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data import sha256
from .engine import load_torch


def upstream_encoder_class():
    """Use the GenD source shipped INSIDE this project, not the old sibling checkout."""
    source = Path(__file__).resolve().parents[1] / "third_party/GenD/src/encoders/perception_encoder.py"
    if not source.is_file():
        raise FileNotFoundError("Bundled GenD source missing: " + str(source))
    spec = importlib.util.spec_from_file_location("_bundled_gend_perception_encoder", str(source))
    module = importlib.util.module_from_spec(spec)
    # Postpone type annotations so core tests can also run on the older local Python.
    exec(compile(source.read_text(encoding="utf-8-sig"), str(source), "exec",
                 flags=__future__.annotations.compiler_flag), module.__dict__)
    return module.PerceptionEncoder, source


def offline_encoder():
    """Keep upstream forward/preprocess; replace ONLY pretrained=True initialization."""
    original, source = upstream_encoder_class()
    import timm

    class OfflinePerceptionEncoder(original):
        def __init__(self):
            nn.Module.__init__(self)
            self.backbone = timm.create_model("vit_pe_core_large_patch14_336", pretrained=False,
                                              dynamic_img_size=True)
            settings = timm.data.resolve_model_data_config(self.backbone)
            settings["input_size"] = (3, 224, 224)
            self._preprocess = timm.data.create_transform(**settings, is_training=False)
            self.backbone.head = nn.Identity()
            self.features_dim = self.backbone.num_features

    return OfflinePerceptionEncoder(), source


class FineTunedGenD(nn.Module):
    def __init__(self, checkpoint, expected_sha256=None):
        super().__init__()
        checkpoint = Path(checkpoint)
        digest = sha256(checkpoint)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Fine-tuned GenD checkpoint hash mismatch")
        saved = load_torch(checkpoint)
        state = saved.get("state_dict", saved)
        selected = {k[len("feature_extractor.backbone."):]: v for k, v in state.items()
                    if k.startswith("feature_extractor.backbone.")}
        if not selected:
            raise ValueError("Expected the fine-tuned Lightning GenD checkpoint, not a BNN/feature cache")
        self.encoder, source = offline_encoder()
        self.backbone.load_state_dict(selected, strict=True)
        if self.backbone.num_features != 1024:
            raise ValueError("Expected GenD-PE-L with 1024-dimensional raw features")
        self.requires_grad_(False)
        self.eval()
        self.preprocess = self.encoder.preprocess
        self.provenance = {"encoder_kind": "finetuned_gend", "checkpoint_sha256": digest,
                           "backbone": "vit_pe_core_large_patch14_336", "preprocess": repr(self.preprocess),
                           "extractor_trainable": False, "pretrained_download": False,
                           "gend_source": "third_party/GenD/src/encoders/perception_encoder.py",
                           "gend_source_sha256": sha256(source), "temporal_reduction": "none"}

    @property
    def backbone(self):
        return self.encoder.backbone

    def train(self, mode=True):
        # User confirmed: fine-tuned weights, but no further GenD optimization in this stage.
        return super().train(False)

    def forward(self, x, normalization="none"):
        if x.ndim != 4:
            raise ValueError("GenD encodes images Bx3xHxW; use the sequence pipeline for BxTx3xHxW")
        with torch.no_grad():
            x = self.encoder(x).float()
            return F.normalize(x, dim=1) if normalization == "l2" else x
