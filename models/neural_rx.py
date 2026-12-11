"""Neural receiver: received grid -> per-RE bit logits (estimation + equalisation + demapping jointly).

Output convention: logit = log P(b=1)/P(b=0), i.e. LLR (3GPP sign, + -> bit 0) = -logit.
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Pre-activation residual block with two dilated 3x3 convs."""

    def __init__(self, ch: int, dilation: int):
        super().__init__()
        d = dilation
        self.body = nn.Sequential(
            nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, padding=d, dilation=d, bias=False),
            nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, padding=d, dilation=d, bias=False))

    def forward(self, x):
        return x + self.body(x)


class NeuralRX(nn.Module):
    """Input (B, 6, F, T) = [Y re, Y im, pilot mask, pilot re, pilot im, SNR map].
    Output (B, bits_per_sym, F, T) logits, zeroed at pilot REs.
    Dilations (1, 2, 4, 1) give a 37-subcarrier receptive field (~3 sparse-pilot gaps)."""

    def __init__(self, bits_per_sym: int = 2, width: int = 64, dilations=(1, 2, 4, 1)):
        super().__init__()
        self.inp = nn.Conv2d(6, width, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(width, d) for d in dilations])
        self.out = nn.Sequential(nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.Conv2d(width, bits_per_sym, 3, padding=1))

    def forward(self, x):
        logits = self.out(self.blocks(self.inp(x)))
        return logits * (1 - x[:, 2:3])          # mask pilot REs
