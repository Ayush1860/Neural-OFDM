"""Classical receivers: LS + 2D linear interpolation, LMMSE, ZF equalisation, max-log demapping."""
import numpy as np

from ofdm.channel import freq_correlation


def _interp_matrix(n_out: int, knots: np.ndarray) -> np.ndarray:
    """Linear interpolation matrix (n_out, len(knots)); constant extrapolation at the edges."""
    W = np.zeros((n_out, len(knots)))
    if len(knots) == 1:
        W[:, 0] = 1.0
        return W
    for i in range(n_out):
        if i <= knots[0]:
            W[i, 0] = 1.0
        elif i >= knots[-1]:
            W[i, -1] = 1.0
        else:
            j = np.searchsorted(knots, i) - 1
            a = (i - knots[j]) / (knots[j + 1] - knots[j])
            W[i, j], W[i, j + 1] = 1 - a, a
    return W


def ls_pilots(y: np.ndarray, rg) -> np.ndarray:
    """LS at pilot REs: (B, n_pilot_sc, n_pilot_sym)."""
    yp = y[:, rg.pilot_sc][:, :, rg.pilot_sym]
    xp = rg.pilot_grid[np.ix_(rg.pilot_sc, rg.pilot_sym)]
    return yp / xp


class LSEstimator:
    """LS at pilots, then linear interpolation in frequency, then in time."""

    def __init__(self, rg):
        self.rg = rg
        self.Wf = _interp_matrix(rg.cfg.n_sc, rg.pilot_sc)
        self.Wt = _interp_matrix(rg.cfg.n_sym, rg.pilot_sym)

    def __call__(self, y, noise_var=None):
        return self.Wf @ ls_pilots(y, self.rg) @ self.Wt.T


class LMMSEEstimator:
    """Pilot-based LMMSE: H = R_hp (R_pp + sigma^2/Es I)^-1 H_ls,p.

    Correlations come from an *assumed* PDP (delays, powers), which may differ from the
    true one (mismatch tests). The channel is block-fading, so time correlation is 1.
    """

    def __init__(self, rg, delays, powers, sc_freqs, n_fft):
        self.rg = rg
        k_all = np.repeat(np.arange(rg.cfg.n_sc), rg.cfg.n_sym)          # flattened (sc, sym) order
        pk, _ = np.nonzero(rg.pilot_mask)            # sc-major order, matches ls_pilots(...).reshape(B, -1)
        self.R_hp = freq_correlation(delays, powers, (k_all[:, None] - pk[None, :]).astype(float), n_fft)
        self.R_pp = freq_correlation(delays, powers, (pk[:, None] - pk[None, :]).astype(float), n_fft)
        self._cache = {}

    def weights(self, noise_var: float) -> np.ndarray:
        key = round(float(noise_var), 12)
        if key not in self._cache:
            A = self.R_pp + noise_var * np.eye(len(self.R_pp))           # Es = 1 for QPSK pilots
            self._cache[key] = np.linalg.solve(A.T, self.R_hp.T).T
        return self._cache[key]

    def __call__(self, y, noise_var):
        B = y.shape[0]
        hp = ls_pilots(y, self.rg).reshape(B, -1)
        out = np.empty((B, self.R_hp.shape[0]), dtype=complex)
        nv = np.broadcast_to(np.asarray(noise_var, float), (B,))
        for v in np.unique(nv):
            idx = nv == v
            out[idx] = hp[idx] @ self.weights(v).T
        return out.reshape(B, self.rg.cfg.n_sc, self.rg.cfg.n_sym)


def zf_equalize(y, H_hat, noise_var):
    """Returns equalised symbols and post-equalisation noise variance per RE."""
    nv = np.asarray(noise_var, float).reshape(-1, 1, 1)
    return y / H_hat, nv / np.maximum(np.abs(H_hat) ** 2, 1e-12)


def detect(y, H_hat, noise_var, rg, mod):
    """ZF + max-log demapping on data REs -> LLRs (B, n_data, bits_per_sym)."""
    x_eq, nv_eq = zf_equalize(y, H_hat, noise_var)
    return mod.llr(x_eq[:, rg.data_mask], nv_eq[:, rg.data_mask])


def mse(H_hat, H):
    return float(np.mean(np.abs(H_hat - H) ** 2))
