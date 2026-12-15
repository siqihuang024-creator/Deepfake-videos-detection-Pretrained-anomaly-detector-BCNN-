"""Fine-tuned GenD -> optional temporal encoder -> Bayesian head inference."""
import torch
from torch import nn

from .engine import Engine
from .gend import FineTunedGenD


class GenDWithBNN(nn.Module):
    """Input B,T,3,H,W -> features B,T,1024 and frame B,T or clip B scores.

    The encoder remains frozen. MC expectation is over WEIGHTS, never over T.
    Temporal mode is loaded from the trained checkpoint, never inferred at runtime.
    Inputs must use the checkpoint encoder's preprocessing.
    """

    def __init__(self, gend_checkpoint, bnn_checkpoint, device="cpu", expected_gend_sha256=None):
        super().__init__()
        self.device = torch.device(device)
        self.gend = FineTunedGenD(gend_checkpoint, expected_gend_sha256).to(self.device)
        self.engine, metadata = Engine.load(bnn_checkpoint, device)
        self.bnn = self.engine.detector
        if self.engine.config.architecture != "gend_features":
            raise ValueError("Combined pipeline needs a GenD-feature BNN, not the small paper CNN")
        contract = metadata.get("registration", {}).get("feature_contract", {})
        if contract.get("checkpoint_sha256") != self.gend.provenance["checkpoint_sha256"]:
            raise ValueError("BNN was trained using a different GenD checkpoint")
        if contract.get("temporal_reduction") != "none":
            raise ValueError("BNN contract does not preserve individual frames")
        self.normalization = self.engine.config.feature_normalization
        self.eval()

    @torch.no_grad()
    def forward(self, frames, draws=None):
        if frames.ndim != 5 or frames.shape[2] != 3 or min(frames.shape[:2]) < 1:
            raise ValueError("Expected nonempty BxTx3xHxW preprocessed frames")
        batch, time = frames.shape[:2]
        sequence_model = self.engine.config.temporal_model != "none"
        if sequence_model and time != self.engine.config.sequence_length:
            raise ValueError("Temporal model requires exactly sequence_length frames per clip")
        flat = frames.reshape(batch * time, *frames.shape[2:]).to(self.device)
        features = self.gend(flat, self.normalization)
        inputs = features.reshape(batch, time, 1024) if sequence_model else features
        prediction = self.engine.predict(inputs, draws=draws, return_draws=True)
        shape = (batch,) if sequence_model else (batch, time)
        result = {k: v.reshape(*shape) for k, v in prediction.items() if k != "draws"}
        result["features"] = features.cpu().reshape(batch, time, 1024)
        result["weight_draw_outputs"] = prediction["draws"].reshape(-1, *shape)
        return result
