import numpy as np
import pytest

from config import CFG, PROFILES, SystemConfig
from ofdm.classical import LMMSEEstimator, LSEstimator, detect, mse
from ofdm.modulation import Modulator
from ofdm.transceiver import OFDMLink


@pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
def test_modulation_unit_power_and_roundtrip(scheme):
    m = Modulator(scheme)
    assert np.isclose(np.mean(np.abs(m.points) ** 2), 1.0)
    bits = np.random.default_rng(0).integers(0, 2, (1000, m.bits_per_sym))
    s = m.modulate(bits.reshape(1, -1))[0]
    assert np.array_equal(m.hard(s), bits)
    assert np.array_equal((m.llr(s, 0.1) < 0).astype(int), bits)


@pytest.mark.parametrize("scheme", ["qpsk", "16qam"])
def test_gray_mapping(scheme):
    m = Modulator(scheme)
    d = np.abs(m.points[:, None] - m.points[None])
    np.fill_diagonal(d, np.inf)
    for i in range(len(m.points)):
        for j in np.nonzero(np.isclose(d[i], d[i].min()))[0]:
            assert np.sum(m.labels[i] != m.labels[j]) == 1


def test_pilot_patterns():
    link_d, link_s = OFDMLink(CFG.sys, 6), OFDMLink(CFG.sys, 12)
    assert link_d.rg.n_pilots == 24 and link_s.rg.n_pilots == 12


@pytest.mark.parametrize("profile", ["train", "short"])
def test_cp_gives_circular_convolution(profile):
    """Noiseless multipath with delay <= CP: Y = H X exactly (no ISI/ICI)."""
    link = OFDMLink(CFG.sys, 6, PROFILES[profile])
    s = link.generate(8, 300.0, np.random.default_rng(1))
    assert np.allclose(s["y"], s["H"] * s["x"], atol=1e-10)


def test_noiseless_flat_perfect_csi_ber_zero():
    link = OFDMLink(CFG.sys, 6)
    s = link.generate(32, 300.0, np.random.default_rng(2), flat=True)
    llr = detect(s["y"], s["H"], s["noise_var"], link.rg, link.mod)
    assert np.sum((llr < 0) != s["bits"]) == 0


def test_lmmse_beats_ls():
    link = OFDMLink(CFG.sys, 6)
    ls = LSEstimator(link.rg)
    lm = LMMSEEstimator(link.rg, link.delays, link.powers, link.sc_freqs, CFG.sys.n_fft)
    rng = np.random.default_rng(3)
    for snr in (0, 15, 30):
        s = link.generate(200, snr, rng)
        assert mse(lm(s["y"], s["noise_var"]), s["H"]) < mse(ls(s["y"]), s["H"])


def test_ls_exact_at_pilots_noiseless():
    link = OFDMLink(CFG.sys, 6)
    s = link.generate(4, 300.0, np.random.default_rng(4))
    H_ls = LSEstimator(link.rg)(s["y"])
    m = link.rg.pilot_mask
    assert np.allclose(H_ls[:, m], s["H"][:, m], atol=1e-10)


def test_long_profile_isi():
    """Long profile: RMS spread 6 samples, taps beyond CP -> noiseless Y != H X, but mostly so."""
    link = OFDMLink(CFG.sys, 6, PROFILES["long"])
    assert abs(link.rms - 6.0) < 1e-3 and link.delays.max() > CFG.sys.cp_len
    s = link.generate(64, 300.0, np.random.default_rng(5))
    sir = np.mean(np.abs(s["H"] * s["x"]) ** 2) / np.mean(np.abs(s["y"] - s["H"] * s["x"]) ** 2)
    assert 5 < 10 * np.log10(sir) < 40
