"""Paper table 1 / author stable forward order, with an explicit Gaussian model."""
import math

import pyro
import pyro.distributions as dist
import torch
from torch import nn
from torch.nn import functional as F

from .temporal_encoder import TemporalEncoder


class FineToCoarse(nn.Module):
    """224 RGB -> 22*22*32. Layout disagreements are selectable, never hidden."""

    output_dim = 15488

    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.conv1 = nn.Conv2d(3, 16, 5)
        self.conv2 = nn.Conv2d(16, 24, 5)
        self.conv3 = nn.Conv2d(24, 32, 5)
        self.pool = nn.AvgPool2d(4, stride=2)
        self.bn = nn.BatchNorm2d(32)
        # Paper section 4 specifies Xavier; this is a repair to stable's default init.
        for layer in (self.conv1, self.conv2, self.conv3):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 224, 224):
            raise ValueError("Paper CNN requires Bx3x224x224 RGB tensors")
        for layer in (self.conv1, self.conv2, self.conv3):
            x = layer(x)
            x = self.pool(torch.sigmoid(x)) if self.layout == "author_stable" else torch.sigmoid(self.pool(x))
        return self.bn(x).flatten(1)


class GaussianHead(nn.Module):
    """Four Gaussian sites: two weight matrices AND their biases. No extra activation."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        shapes = {"fc1_weight": (512, config.input_dim), "fc1_bias": (512,),
                  "out_weight": (1, 512), "out_bias": (1,)}
        # Preserve stable.guide's randn means and randn raw scales (softplus below).
        self.means = nn.ParameterDict({k: nn.Parameter(torch.randn(v)) for k, v in shapes.items()})
        self.rhos = nn.ParameterDict({k: nn.Parameter(torch.randn(v)) for k, v in shapes.items()})

    def sample(self, posterior):
        if posterior:
            pyro.module("variational_head", self, update_module_params=True)
        weights = {}
        for name, mean in self.means.items():
            if posterior:
                loc, scale = mean, F.softplus(self.rhos[name])
            else:
                loc = torch.full_like(mean, self.config.prior_mean)
                scale = torch.full_like(mean, 1 / math.sqrt(self.config.prior_precision))
            weights[name] = pyro.sample(name, dist.Normal(loc, scale).to_event(mean.ndim))
        return weights

    def forward(self, x, weights):
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError("Feature matrix does not match configured head dimension")
        if self.config.layout == "author_stable":
            x = F.dropout(x, self.config.dropout, self.training)
        x = F.linear(x, weights["fc1_weight"], weights["fc1_bias"])
        if self.config.layout == "paper_table1":
            x = F.dropout(x, self.config.dropout, self.training)
        return F.linear(x, weights["out_weight"], weights["out_bias"]).squeeze(-1)


class BayesianDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config.validate()
        self.encoder = FineToCoarse(config.layout) if config.architecture == "paper_cnn" else nn.Identity()
        self.head = GaussianHead(config)
        # Initialize the SAME Bayesian head before any optional temporal parameters.
        self.temporal = TemporalEncoder(config) if config.temporal_model != "none" else None

    def encode(self, x):
        features = self.encoder(x)
        return self.temporal(features) if self.temporal is not None else features

    def model(self, x, target, total_size=None, indices=None):
        # Only the small paper CNN is trainable here; GenD features are offline/frozen.
        if self.config.architecture == "paper_cnn":
            pyro.module("encoder", self.encoder, update_module_params=True)
        if self.temporal is not None:
            pyro.module("temporal_encoder", self.temporal, update_module_params=True)
        weights = self.head.sample(posterior=False)
        prediction = self.head(self.encode(x), weights)
        if target is None or target.shape != prediction.shape or not torch.isfinite(target).all():
            raise ValueError("Every observation needs a finite scalar target y_n")
        sigma = prediction.new_tensor(self.config.observation_precision ** -0.5)
        if self.config.loss_scaling == "dataset_plate":
            # Omitting BOTH declares x to be the complete dataset (N=B).
            # Real minibatch workflows always supply full N and actual indices.
            if total_size is None and indices is None:
                total_size, indices = len(x), torch.arange(len(x), device=x.device)
            if total_size is None or indices is None:
                raise ValueError("dataset_plate requires full size and minibatch indices")
            if (int(total_size) != total_size or total_size < len(x) or indices.ndim != 1
                    or len(indices) != len(x) or len(torch.unique(indices)) != len(indices)
                    or torch.any(indices < 0) or torch.any(indices >= total_size)):
                raise ValueError("Invalid full dataset size or minibatch indices")
            plate = pyro.plate("observations", int(total_size), subsample=indices)
        else:
            plate = pyro.plate("observations", len(x))
        with plate:
            pyro.sample("obs", dist.Normal(prediction, sigma), obs=target)
        return prediction

    def guide(self, x, target, total_size=None, indices=None):
        return self.head.sample(posterior=True)
