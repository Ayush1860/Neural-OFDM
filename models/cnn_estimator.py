"""ResNet-style CNN channel estimator: learns a correction on top of the LS estimate."""
import torch
import torch.nn as nn


class CNNEstimator(nn.Module):
    """6 conv layers (3x3). Layers 1-5: 64 ch + BatchNorm + ReLU; layer 6 projects to 2 ch.
    Global residual: H_hat = H_ls + f(input)."""

    def __init__(self, in_ch: int = 3, width: int = 64, n_layers: int = 6):
        super().__init__()
        layers, c = [], in_ch
        for _ in range(n_layers - 1):
            layers += [nn.Conv2d(c, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        layers.append(nn.Conv2d(c, 2, 3, padding=1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):                      # x: (B, 3, F, T) = [H_ls re, H_ls im, SNR]
        return x[:, :2] + self.body(x)
