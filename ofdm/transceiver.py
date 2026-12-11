"""Full time-domain chain: bits -> QAM -> grid -> IFFT -> CP -> multipath -> AWGN -> -CP -> FFT."""
import numpy as np

from config import ChannelProfile, SystemConfig, TRAIN_PROFILE
from ofdm.channel import awgn, exp_pdp, freq_response, sample_taps
from ofdm.modulation import Modulator
from ofdm.resource_grid import ResourceGrid


def ofdm_modulate(grid: np.ndarray, sc_bins: np.ndarray, n_fft: int, cp: int) -> np.ndarray:
    """grid (B, n_sc, n_sym) -> serial time signal (B, n_sym*(n_fft+cp)). Unitary IFFT."""
    B, _, n_sym = grid.shape
    full = np.zeros((B, n_sym, n_fft), dtype=complex)
    full[:, :, sc_bins] = grid.transpose(0, 2, 1)
    t = np.fft.ifft(full, axis=-1, norm="ortho")
    t = np.concatenate([t[..., -cp:], t], axis=-1)
    return t.reshape(B, -1)


def ofdm_demodulate(x: np.ndarray, sc_bins: np.ndarray, n_fft: int, cp: int, n_sym: int) -> np.ndarray:
    """serial (B, n_sym*(n_fft+cp)) -> grid (B, n_sc, n_sym)."""
    t = x.reshape(x.shape[0], n_sym, n_fft + cp)[..., cp:]
    f = np.fft.fft(t, axis=-1, norm="ortho")
    return f[:, :, sc_bins].transpose(0, 2, 1)


def multipath(x: np.ndarray, taps: np.ndarray, delays: np.ndarray) -> np.ndarray:
    """Linear convolution with sparse taps at integer delays (static over the slot)."""
    y = np.zeros_like(x)
    n = x.shape[1]
    for l, d in enumerate(delays):
        y[:, d:] += taps[:, l:l + 1] * x[:, :n - d]
    return y


class OFDMLink:
    """Generates received slots for a given pilot pattern and channel profile."""

    def __init__(self, cfg: SystemConfig, pilot_spacing: int, profile: ChannelProfile = TRAIN_PROFILE):
        self.cfg = cfg
        self.mod = Modulator(cfg.modulation)
        self.rg = ResourceGrid(cfg, pilot_spacing, self.mod)
        self.sc_freqs = np.arange(cfg.n_sc) - cfg.n_sc // 2      # physical subcarrier index
        self.sc_bins = np.mod(self.sc_freqs, cfg.n_fft)          # FFT bin
        self.set_profile(profile)

    def set_profile(self, profile: ChannelProfile):
        self.profile = profile
        self.delays, self.powers, self.rms = exp_pdp(profile)

    def generate(self, batch: int, snr_db, rng: np.random.Generator, flat: bool = False):
        """snr_db: scalar or (batch,) array, defined as Es/N0 per RE (Es = 1)."""
        c = self.cfg
        snr_db = np.broadcast_to(np.asarray(snr_db, dtype=float), (batch,))
        noise_var = 10 ** (-snr_db / 10)

        bits = rng.integers(0, 2, size=(batch, self.rg.n_data * self.mod.bits_per_sym), dtype=np.int8)
        x_grid = self.rg.build(self.mod.modulate(bits))

        if flat:
            delays, taps = np.zeros(1, int), np.ones((batch, 1), complex)
        else:
            delays, taps = self.delays, sample_taps(rng, self.powers, batch)

        tx = ofdm_modulate(x_grid, self.sc_bins, c.n_fft, c.cp_len)
        # Taps beyond the CP leak the previous symbol into the next one (ISI). A random
        # data symbol from the "previous slot" is prepended so symbol 0 sees ISI too.
        n_prev = c.n_fft + c.cp_len if delays.max() > c.cp_len else 0
        if n_prev:
            prev = self.mod.modulate(rng.integers(0, 2, (batch, c.n_sc * self.mod.bits_per_sym)))
            tx = np.concatenate([ofdm_modulate(prev[:, :, None], self.sc_bins, c.n_fft, c.cp_len), tx], 1)
        rx = multipath(tx, taps, delays)[:, n_prev:]
        rx = rx + awgn(rng, rx.shape, noise_var[:, None])
        y_grid = ofdm_demodulate(rx, self.sc_bins, c.n_fft, c.cp_len, c.n_sym)

        # Genie channel (full tap set). With ISI, Y != H X exactly: the residual is interference.
        H = freq_response(taps, delays, self.sc_freqs, c.n_fft)          # (B, n_sc)
        H = np.repeat(H[:, :, None], c.n_sym, axis=2)                     # block fading
        return dict(bits=bits.reshape(batch, self.rg.n_data, self.mod.bits_per_sym),
                    x=x_grid, y=y_grid, H=H, noise_var=noise_var, snr_db=snr_db)
