"""Attention-based channel estimator (REs grouped into 6x2 patches -> 84 tokens)."""
import torch
import torch.nn as nn

from config import CFG


def pilot_mask(spacing: int) -> torch.Tensor:
    c = CFG.sys
    m = torch.zeros(c.n_sc, c.n_sym)
    m[spacing // 2::spacing][:, list(c.pilot_symbols)] = 1.0
    return m


class EncoderLayer(nn.Module):
    """Pre-norm transformer encoder layer that can keep its attention weights for inspection."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.keep_attn, self.last_attn = False, None

    def forward(self, x):
        h = self.n1(x)
        a, w = self.attn(h, h, h, need_weights=self.keep_attn, average_attn_weights=False)
        if self.keep_attn:
            self.last_attn = w.detach()                      # (B, heads, tokens, tokens)
        x = x + a
        return x + self.ff(self.n2(x))


class TransformerEstimator(nn.Module):
    """Per-RE features [LS re, LS im, pilot flag, SNR] are grouped into pf x pt patches, embedded
    to d_model, given learned 2D (subcarrier-patch, symbol-patch) position embeddings, and passed
    through `layers` encoder layers. Output: per-RE correction added to the LS estimate.
    Input (B, 3, F, T) = [LS re, LS im, SNR] (same as the CNN); the pilot flag is a fixed buffer."""

    def __init__(self, pilot_spacing: int = CFG.sys.dense_spacing, d: int = 64, heads: int = 4,
                 layers: int = 4, ff: int = 128, pf: int = 6, pt: int = 2):
        super().__init__()
        c = CFG.sys
        self.pf, self.pt, self.nf, self.nt = pf, pt, c.n_sc // pf, c.n_sym // pt
        self.register_buffer("pilot", pilot_mask(pilot_spacing)[None, None])
        self.embed = nn.Linear(4 * pf * pt, d)
        self.pos_f = nn.Parameter(torch.randn(self.nf, 1, d) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(1, self.nt, d) * 0.02)
        self.layers = nn.ModuleList([EncoderLayer(d, heads, ff) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * pf * pt)

    def patchify(self, x):                       # (B, C, F, T) -> (B, nf*nt, C*pf*pt)
        B, C = x.shape[:2]
        x = x.reshape(B, C, self.nf, self.pf, self.nt, self.pt).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, self.nf * self.nt, C * self.pf * self.pt)

    def unpatchify(self, t, C):                  # inverse of patchify
        B = t.shape[0]
        t = t.reshape(B, self.nf, self.nt, C, self.pf, self.pt).permute(0, 3, 1, 4, 2, 5)
        return t.reshape(B, C, self.nf * self.pf, self.nt * self.pt)

    def forward(self, x):
        feats = torch.cat([x[:, :2], self.pilot.expand(x.shape[0], -1, -1, -1), x[:, 2:3]], 1)
        h = self.embed(self.patchify(feats)) + (self.pos_f + self.pos_t).reshape(1, self.nf * self.nt, -1)
        for layer in self.layers:
            h = layer(h)
        return x[:, :2] + self.unpatchify(self.head(self.norm(h)), 2)
