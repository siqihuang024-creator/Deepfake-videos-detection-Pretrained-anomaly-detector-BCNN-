"""Explicit assumptions: a missing observation target is never guessed."""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    architecture: str = "gend_features"
    layout: str = "paper_table1"
    input_dim: int = 1024
    hidden_dim: int = 512
    output_dim: int = 1
    dropout: float = 0.2
    prior_mean: float = 0.0
    prior_precision: float = 1.0
    observation_precision: float = 1.0
    target_mode: str = "constant"
    target_value: object = None
    assumption_note: str = ""
    score_kind: str = "mean_output"
    learning_rate: float = 1e-3
    lr_gamma: float = 1.0
    lr_step_epochs: int = 1
    epochs: int = 50
    batch_size: int = 512
    elbo_particles: int = 1
    prediction_draws: int = 100
    seed: int = 42
    device: str = "cpu"
    loss_scaling: str = "dataset_plate"
    elbo_reduction: str = "per_observation"
    feature_normalization: str = "none"
    input_adapter_profile: str = "raw"
    feature_unit: str = "frame"
    temporal_reduction: str = "none"
    selection: str = "validation_elbo"
    selection_threshold_policy: str = "unconfigured"
    selection_threshold: object = None
    experiment_mode: str = "diagnostic"
    min_delta: float = 0.0
    patience: object = None
    temporal_model: str = "none"
    sequence_length: int = 32
    temporal_channels: int = 128
    temporal_blocks: int = 3
    temporal_kernel_size: int = 3
    temporal_dropout: float = 0.1
    temporal_output_normalization: str = "none"
    temporal_norm_eps: float = 1e-5
    # None: temporal encoder shares learning_rate. A number applies ONLY to the
    # temporal encoder (between GenD and the BNN); the BNN head keeps learning_rate.
    temporal_learning_rate: object = None
    gradient_clip_norm_per_tensor: object = None
    frame_sampling: str = "consecutive"
    clip_policy: str = "single_window"

    def validate(self, training=False):
        if self.architecture not in ("gend_features", "paper_cnn"):
            raise ValueError("architecture must be gend_features or paper_cnn")
        if self.layout not in ("author_stable", "paper_table1"):
            raise ValueError("layout must explicitly select author_stable or paper_table1")
        expected = 15488 if self.architecture == "paper_cnn" else 1024
        if self.input_dim != expected or self.hidden_dim != 512 or self.output_dim != 1:
            raise ValueError("Required head is {} -> 512 -> 1, with biases".format(expected))
        if self.dropout != 0.2:
            raise ValueError("The source-code reconstruction uses dropout=0.2")
        for name in ("prior_precision", "observation_precision", "learning_rate"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name + " must be finite and positive")
        if not math.isfinite(self.prior_mean):
            raise ValueError("prior_mean must be finite")
        for name in ("batch_size", "epochs", "elbo_particles", "prediction_draws", "lr_step_epochs"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(name + " must be a positive integer")
        if not math.isfinite(self.lr_gamma) or not 0 < self.lr_gamma <= 1:
            raise ValueError("Need 0<lr_gamma<=1; 1 means fixed learning rate")
        if self.target_mode not in ("constant", "manifest"):
            raise ValueError("target_mode must be constant or manifest")
        if self.target_value is not None and not math.isfinite(float(self.target_value)):
            raise ValueError("target_value must be finite")
        if training and self.target_mode == "constant" and self.target_value is None:
            raise ValueError("Set target_value explicitly: the paper does not specify y_n")
        if training and not self.assumption_note.strip():
            raise ValueError("Record target/prior/scheduler assumptions in assumption_note")
        if self.loss_scaling not in ("author_batch", "dataset_plate"):
            raise ValueError("Choose author_batch or dataset_plate explicitly")
        if self.elbo_reduction not in ("per_observation", "sum"):
            raise ValueError("elbo_reduction must be per_observation or sum")
        if (self.feature_normalization not in ("none", "l2") or self.feature_unit != "frame"
                or self.temporal_reduction != "none"):
            raise ValueError("Invalid feature contract")
        if self.input_adapter_profile not in ("raw", "gend_frame_l2_v1"):
            raise ValueError("Unknown registered input adapter profile")
        if self.input_adapter_profile == "gend_frame_l2_v1" and (
                self.architecture != "gend_features" or self.feature_normalization != "l2"
                or self.temporal_model != "none"):
            raise ValueError("gend_frame_l2_v1 applies only to L2 GenD frames and the frame BNN")
        if self.selection not in ("validation_elbo", "validation_accuracy"):
            raise ValueError("Choose validation_elbo or validation_accuracy explicitly")
        if self.selection_threshold_policy not in ("unconfigured", "fixed", "deferred_manual"):
            raise ValueError("Unknown checkpoint accuracy threshold policy")
        if self.selection_threshold is not None and (isinstance(self.selection_threshold, bool)
                or not math.isfinite(float(self.selection_threshold))):
            raise ValueError("Checkpoint accuracy threshold must be finite")
        if self.experiment_mode not in ("diagnostic", "formal"):
            raise ValueError("experiment_mode must be diagnostic or formal")
        if training and self.selection == "validation_accuracy":
            if self.selection_threshold_policy == "unconfigured":
                raise ValueError("Configure the validation accuracy threshold policy before training")
            if self.selection_threshold_policy == "fixed" and self.selection_threshold is None:
                raise ValueError("A fixed validation accuracy threshold must be supplied")
            if self.selection_threshold_policy != "fixed" and self.selection_threshold is not None:
                raise ValueError("An explicit threshold belongs only to the fixed threshold policy")
        if self.score_kind not in ("mean_output", "predictive_log_density", "moment_matched_log_density"):
            raise ValueError("Unknown score_kind")
        if self.frame_sampling not in ("consecutive", "uniform"):
            raise ValueError("frame_sampling must be consecutive or uniform")
        if self.clip_policy not in ("single_window", "legacy_nonoverlapping"):
            raise ValueError("Unknown clip_policy")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("patience must be null or a positive integer")
        if self.min_delta < 0 or not math.isfinite(self.min_delta):
            raise ValueError("min_delta must be finite and nonnegative")
        if (self.selection == "validation_accuracy" and self.selection_threshold_policy == "deferred_manual"
                and self.patience is not None):
            raise ValueError("Deferred manual accuracy cannot drive online early stopping before a threshold exists")
        if self.temporal_model not in ("none", "mean", "cnn1d", "tcn"):
            raise ValueError("temporal_model must be none, mean, cnn1d or tcn")
        if self.temporal_model != "none" and self.architecture != "gend_features":
            raise ValueError("Temporal experiments consume ordered GenD frame features")
        if self.temporal_output_normalization not in ("none", "layer_norm_unit"):
            raise ValueError("Unknown temporal output normalization")
        if self.temporal_model == "none" and self.temporal_output_normalization != "none":
            raise ValueError("Temporal normalization does not apply to the frame baseline")
        if not math.isfinite(self.temporal_norm_eps) or self.temporal_norm_eps <= 0:
            raise ValueError("temporal_norm_eps must be finite and positive")
        if self.temporal_learning_rate is not None:
            if self.temporal_model not in ("cnn1d", "tcn"):
                raise ValueError("temporal_learning_rate applies only to cnn1d/tcn encoders with parameters")
            if (isinstance(self.temporal_learning_rate, bool)
                    or not isinstance(self.temporal_learning_rate, (int, float))
                    or not math.isfinite(self.temporal_learning_rate) or self.temporal_learning_rate <= 0):
                raise ValueError("temporal_learning_rate must be a finite positive number or null")
        for name in ("sequence_length", "temporal_channels", "temporal_blocks", "temporal_kernel_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        if self.sequence_length < 2 or self.temporal_kernel_size < 3 or self.temporal_kernel_size % 2 != 1:
            raise ValueError("Need >=2 frames and an odd temporal kernel >=3")
        if not math.isfinite(self.temporal_dropout) or not 0 <= self.temporal_dropout < 1:
            raise ValueError("temporal_dropout must be in [0,1)")
        if self.gradient_clip_norm_per_tensor is not None:
            if not math.isfinite(float(self.gradient_clip_norm_per_tensor)) or self.gradient_clip_norm_per_tensor <= 0:
                raise ValueError("gradient_clip_norm_per_tensor must be null or finite and positive")
        if training and self.experiment_mode == "formal":
            required = {"layout": "paper_table1", "learning_rate": 1e-3, "lr_gamma": 1.0,
                        "loss_scaling": "dataset_plate", "elbo_reduction": "per_observation",
                        "selection": "validation_accuracy",
                        "feature_normalization": "l2" if self.input_adapter_profile == "gend_frame_l2_v1" else "none",
                        "gradient_clip_norm_per_tensor": None, "clip_policy": "single_window",
                        "temporal_output_normalization": "none"}
            required.update(selection_threshold_policy="deferred_manual", min_delta=.01)
            changed = [key for key, value in required.items() if getattr(self, key) != value]
            if changed:
                raise ValueError("Formal reference profile differs in: " + ", ".join(changed)
                                 + "; use an explicitly registered adaptation/diagnostic configuration")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig"))).validate()
