"""TDL-style block-Rayleigh channel with an exponential PDP, plus AWGN."""
import numpy as np

from config import ChannelProfile


def rms_delay_spread(delays: np.ndarray, powers: np.ndarray) -> float:
    p = powers / powers.sum()
    mean = (p * delays).sum()
    return float(np.sqrt((p * delays ** 2).sum() - mean ** 2))


def exp_pdp(profile: ChannelProfile):
    """Return (delays [int samples], powers [sum=1], achieved RMS spread).

    Decay constant tau found by bisection so RMS spread == rms_target. RMS grows
    monotonically with tau towards the uniform-PDP limit; if the target exceeds that
    limit (it cannot be reached with a decaying PDP inside max_delay) the uniform PDP
    is used and the achieved value is returned so callers can report it.
    """
    d = np.round(np.linspace(0, profile.max_delay, profile.n_taps)).astype(int)
    if profile.n_taps == 1:
        return d, np.ones(1), 0.0

    def powers(tau):
        p = np.exp(-d / tau)
        return p / p.sum()

    lo, hi = 1e-3, 1e4
    if rms_delay_spread(d, powers(hi)) <= profile.rms_target:
        p = np.ones(len(d)) / len(d)
        return d, p, rms_delay_spread(d, p)
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if rms_delay_spread(d, powers(mid)) < profile.rms_target:
            lo = mid
        else:
            hi = mid
    p = powers(hi)
    return d, p, rms_delay_spread(d, p)


def sample_taps(rng: np.random.Generator, powers: np.ndarray, batch: int) -> np.ndarray:
    """Complex Gaussian taps h_l ~ CN(0, p_l), shape (batch, L). Static over a slot."""
    g = (rng.standard_normal((batch, len(powers))) + 1j * rng.standard_normal((batch, len(powers)))) / np.sqrt(2)
    return g * np.sqrt(powers)


def freq_response(taps: np.ndarray, delays: np.ndarray, sc_freqs: np.ndarray, n_fft: int) -> np.ndarray:
    """H[k] = sum_l h_l exp(-j 2pi k d_l / N). taps (B, L) -> (B, n_sc)."""
    phase = np.exp(-2j * np.pi * np.outer(delays, sc_freqs) / n_fft)  # (L, n_sc)
    return taps @ phase


def freq_correlation(delays: np.ndarray, powers: np.ndarray, dk: np.ndarray, n_fft: int) -> np.ndarray:
    """r(dk) = E[H[k] H*[k-dk]] = sum_l p_l exp(-j 2pi dk d_l / N)."""
    return (powers * np.exp(-2j * np.pi * dk[..., None] * delays / n_fft)).sum(-1)


def awgn(rng: np.random.Generator, shape, noise_var) -> np.ndarray:
    nv = np.asarray(noise_var, dtype=float)
    return np.sqrt(nv / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
