"""Unit-power Gray-mapped QPSK / 16-QAM with hard and max-log soft demapping.

LLR convention (3GPP): LLR = log P(b=0|y) / P(b=1|y); positive -> bit 0.
"""
import numpy as np


class Modulator:
    def __init__(self, scheme: str = "qpsk"):
        scheme = scheme.lower()
        if scheme == "qpsk":
            self.bits_per_sym = 2
        elif scheme == "16qam":
            self.bits_per_sym = 4
        else:
            raise ValueError(f"unknown modulation {scheme}")
        self.scheme = scheme
        m = 2 ** self.bits_per_sym
        # labels[i] = bit vector of constellation point i (MSB first)
        self.labels = ((np.arange(m)[:, None] >> np.arange(self.bits_per_sym)[::-1]) & 1).astype(np.int8)
        self.points = self._map_bits(self.labels)

    def _map_bits(self, b: np.ndarray) -> np.ndarray:
        """b: (..., bits_per_sym) in {0,1} -> complex symbols (...)."""
        s = 1 - 2 * b.astype(np.float64)
        if self.scheme == "qpsk":
            return (s[..., 0] + 1j * s[..., 1]) / np.sqrt(2)
        # 3GPP TS 38.211 16-QAM: b0,b2 -> I ; b1,b3 -> Q
        i = s[..., 0] * (2 - s[..., 2])
        q = s[..., 1] * (2 - s[..., 3])
        return (i + 1j * q) / np.sqrt(10)

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """bits: (..., n*bits_per_sym) -> symbols (..., n)."""
        b = bits.reshape(*bits.shape[:-1], -1, self.bits_per_sym)
        return self._map_bits(b)

    def llr(self, y: np.ndarray, noise_var) -> np.ndarray:
        """Max-log LLRs. y: (...) complex, noise_var broadcastable to y.
        Returns (..., bits_per_sym)."""
        d2 = np.abs(y[..., None] - self.points) ** 2           # (..., M)
        out = np.empty(y.shape + (self.bits_per_sym,))
        for k in range(self.bits_per_sym):
            m0 = d2[..., self.labels[:, k] == 0].min(-1)
            m1 = d2[..., self.labels[:, k] == 1].min(-1)
            out[..., k] = (m1 - m0)
        return out / np.asarray(noise_var)[..., None]

    def hard(self, y: np.ndarray) -> np.ndarray:
        """Nearest-point hard decision -> bits (..., bits_per_sym)."""
        idx = np.abs(y[..., None] - self.points).argmin(-1)
        return self.labels[idx]
