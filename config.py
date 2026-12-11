"""All system, channel and training parameters in one place."""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class ChannelProfile:
    """Exponential power-delay profile on integer-sample tap delays.

    Tap delays are `round(linspace(0, max_delay, n_taps))`; the exponential decay
    constant is solved so the RMS delay spread matches `rms_target` (or the closest
    reachable value, see ofdm.channel.exp_pdp). max_delay <= CP keeps the link ISI-free;
    taps beyond the CP cause inter-symbol interference (ISI), which is simulated.
    """
    name: str
    n_taps: int
    max_delay: int
    rms_target: float


TRAIN_PROFILE = ChannelProfile("train", n_taps=6, max_delay=10, rms_target=3.0)
LONG_PROFILE = ChannelProfile("long", n_taps=10, max_delay=24, rms_target=6.0)   # ~6% energy beyond CP -> ISI
SHORT_PROFILE = ChannelProfile("short", n_taps=3, max_delay=4, rms_target=1.0)
PROFILES = {p.name: p for p in (TRAIN_PROFILE, LONG_PROFILE, SHORT_PROFILE)}


@dataclass
class SystemConfig:
    n_fft: int = 128
    n_sc: int = 72                      # active subcarriers (centred, contiguous)
    n_sym: int = 14                     # OFDM symbols per slot
    cp_len: int = 16
    modulation: str = "qpsk"            # "qpsk" or "16qam"
    pilot_symbols: Tuple[int, ...] = (2, 11)
    dense_spacing: int = 6
    sparse_spacing: int = 12
    snr_train_db: Tuple[float, float] = (0.0, 30.0)
    snr_test_db: Tuple[float, ...] = tuple(range(0, 31, 2))
    pilot_seed: int = 1234              # fixed pilot sequence


@dataclass
class TrainConfig:
    n_train: int = 20_000
    n_val: int = 4_000
    n_test_per_snr: int = 2_000
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    seed: int = 0


@dataclass
class Config:
    sys: SystemConfig = field(default_factory=SystemConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    seed: int = 0


CFG = Config()
