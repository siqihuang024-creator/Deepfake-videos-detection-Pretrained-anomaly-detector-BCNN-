"""Offline temporal extension: identical CNN/TCN blocks except for dilation.

No averaging precedes temporal convolutions. A shared learned attention readout
produces one clip embedding; the explicit mean baseline has no temporal network.
"""
import torch
from torch import nn


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation),
            nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):
        return torch.relu(x + self.net(x))


class TemporalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mode = config.temporal_model
        self.length = config.sequence_length
        self.dimension = config.input_dim
        self.dilations = ([2 ** i for i in range(config.temporal_blocks)]
                          if self.mode == "tcn" else [1] * config.temporal_blocks)
        self.receptive_field = 1 + 2 * (config.temporal_kernel_size - 1) * sum(self.dilations)
        if self.mode in ("cnn1d", "tcn"):
            channels = config.temporal_channels
            self.input_projection = nn.Conv1d(config.input_dim, channels, 1)
            self.blocks = nn.Sequential(*[
                ResidualTemporalBlock(channels, config.temporal_kernel_size, d, config.temporal_dropout)
                for d in self.dilations])
            self.attention = nn.Conv1d(channels, 1, 1)
            self.output_projection = nn.Linear(channels, config.input_dim)

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.length, self.dimension):
            raise ValueError("Expected B x sequence_length x 1024 ordered GenD features")
        if self.mode == "mean":
            return x.mean(dim=1)
        if self.mode not in ("cnn1d", "tcn"):
            raise ValueError("A temporal model must be selected")
        h = self.blocks(torch.relu(self.input_projection(x.transpose(1, 2))))
        weights = torch.softmax(self.attention(h), dim=-1)
        return self.output_projection((h * weights).sum(dim=-1))
