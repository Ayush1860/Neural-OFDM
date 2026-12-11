"""Evaluation sweeps. Usage: python evaluate.py --phase 1 [--n-slots N]"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import CFG
from ofdm.classical import LMMSEEstimator, LSEstimator, detect, mse
from ofdm.transceiver import OFDMLink

os.makedirs("results", exist_ok=True)
os.makedirs("plots", exist_ok=True)
COLORS = {"Perfect": "#222222", "LMMSE": "#1f77b4", "LS": "#d62728", "CNN": "#2ca02c", "Transformer": "#9467bd", "NeuralRX": "#ff7f0e"}


def rayleigh_ber_qpsk(snr_db):
    """Theoretical per-bit BER of Gray QPSK over flat Rayleigh with perfect CSI (Es/N0 = snr)."""
    gb = 10 ** (np.asarray(snr_db) / 10) / 2
    return 0.5 * (1 - np.sqrt(gb / (1 + gb)))


def ber(llr, bits):
    return float(np.mean((llr < 0) != bits))


def phase1(n_slots: int, batch: int = 500):
    c = CFG.sys
    rng = np.random.default_rng(CFG.seed)
    link = OFDMLink(c, c.dense_spacing)
    ests = {"LS": LSEstimator(link.rg),
            "LMMSE": LMMSEEstimator(link.rg, link.delays, link.powers, link.sc_freqs, c.n_fft)}
    snrs = list(c.snr_test_db)
    res = {"snr_db": snrs, "n_slots": n_slots, "pdp_rms": link.rms,
           "mse": {k: [] for k in ests}, "ber": {k: [] for k in ["Perfect", *ests]}}

    for snr in snrs:
        se = {k: 0.0 for k in ests}
        err = {k: 0 for k in res["ber"]}
        nb = 0
        for _ in range(n_slots // batch):
            s = link.generate(batch, snr, rng)
            nb += s["bits"].size
            err["Perfect"] += np.sum((detect(s["y"], s["H"], s["noise_var"], link.rg, link.mod) < 0) != s["bits"])
            for k, est in ests.items():
                H_hat = est(s["y"], s["noise_var"])
                se[k] += mse(H_hat, s["H"]) * batch
                err[k] += np.sum((detect(s["y"], H_hat, s["noise_var"], link.rg, link.mod) < 0) != s["bits"])
        for k in ests:
            res["mse"][k].append(se[k] / (n_slots // batch * batch))
        for k in err:
            res["ber"][k].append(err[k] / nb)
        print(f"SNR {snr:2d} dB | MSE LS {10*np.log10(res['mse']['LS'][-1]):6.2f} dB "
              f"LMMSE {10*np.log10(res['mse']['LMMSE'][-1]):6.2f} dB | BER perf {res['ber']['Perfect'][-1]:.2e} "
              f"LMMSE {res['ber']['LMMSE'][-1]:.2e} LS {res['ber']['LS'][-1]:.2e}")

    theory = rayleigh_ber_qpsk(snrs)
    i10 = snrs.index(10)
    rel = abs(res["ber"]["Perfect"][i10] - theory[i10]) / theory[i10]
    res["theory_ber_rayleigh"] = theory.tolist()
    res["checks"] = {
        "perfect_vs_theory_rel_err_at_10dB": rel,
        "perfect_matches_theory_10pct": bool(rel < 0.10),
        "lmmse_mse_below_ls_all_snr": bool(all(a < b for a, b in zip(res["mse"]["LMMSE"], res["mse"]["LS"]))),
    }
    with open("results/p1.json", "w") as f:
        json.dump(res, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(snrs, theory, ":", color="grey", lw=1.5, label="Theory (Rayleigh, perfect CSI)")
    for k, m in zip(["Perfect", "LMMSE", "LS"], ["o", "s", "^"]):
        ax[0].semilogy(snrs, res["ber"][k], marker=m, ms=4, color=COLORS[k], label=k)
    ax[0].set(xlabel="SNR (dB)", ylabel="Uncoded BER", title="BER, QPSK, dense pilots")
    for k, m in zip(["LMMSE", "LS"], ["s", "^"]):
        ax[1].plot(snrs, 10 * np.log10(res["mse"][k]), marker=m, ms=4, color=COLORS[k], label=k)
    ax[1].set(xlabel="SNR (dB)", ylabel="MSE (dB)", title="Channel estimation MSE")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("plots/p1_ber_classical.png", dpi=150)
    print(json.dumps(res["checks"], indent=2))
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=int, required=True)
    p.add_argument("--n-slots", type=int, default=CFG.train.n_test_per_snr)
    a = p.parse_args()
    {1: phase1}[a.phase](a.n_slots)
