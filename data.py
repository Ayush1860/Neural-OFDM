"""Synthetic dataset generation (simulated on the fly from the OFDM link; nothing is loaded from disk)."""
import numpy as np
import torch
from torch.utils.data import TensorDataset

from ofdm.classical import LSEstimator

SNR_NORM = 30.0   # SNR map value = snr_db / SNR_NORM


def c2r(z: np.ndarray) -> np.ndarray:
    """complex (B, F, T) -> real (B, 2, F, T)."""
    return np.stack([z.real, z.imag], 1).astype(np.float32)


def r2c(x: np.ndarray) -> np.ndarray:
    return x[:, 0] + 1j * x[:, 1]


def estimator_inputs(y, snr_db, ls: LSEstimator) -> np.ndarray:
    """[LS-interpolated H (re, im), SNR map] -> (B, 3, n_sc, n_sym)."""
    h_ls = c2r(ls(y))
    snr = np.broadcast_to((np.asarray(snr_db, np.float32) / SNR_NORM)[:, None, None, None],
                          (h_ls.shape[0], 1) + h_ls.shape[2:])
    return np.concatenate([h_ls, snr], 1)


def make_estimation_set(link, n: int, snr_range, seed: int, chunk: int = 1000) -> TensorDataset:
    """n slots with SNR ~ U(snr_range). Returns (inputs, H target as 2 real channels)."""
    rng = np.random.default_rng(seed)
    ls = LSEstimator(link.rg)
    xs, hs = [], []
    for i in range(0, n, chunk):
        b = min(chunk, n - i)
        snr = rng.uniform(*snr_range, size=b)
        s = link.generate(b, snr, rng)
        xs.append(estimator_inputs(s["y"], snr, ls))
        hs.append(c2r(s["H"]))
    return TensorDataset(torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(hs)))
