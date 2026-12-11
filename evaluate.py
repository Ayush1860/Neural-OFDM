"""Evaluation sweeps. Usage: python evaluate.py --phase {1,2} [--n-slots N]"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CFG
from data import estimator_inputs, r2c
from ofdm.classical import LMMSEEstimator, LSEstimator, detect, mse
from ofdm.transceiver import OFDMLink

os.makedirs("results", exist_ok=True)
os.makedirs("plots", exist_ok=True)
COLORS = {"Perfect": "#222222", "LMMSE": "#1f77b4", "LS": "#d62728", "CNN": "#2ca02c",
          "Transformer": "#9467bd", "NeuralRX": "#ff7f0e"}
MARKERS = {"Perfect": "o", "LMMSE": "s", "LS": "^", "CNN": "D", "Transformer": "v", "NeuralRX": "P"}


def rayleigh_ber_qpsk(snr_db):
    """Theoretical per-bit BER of Gray QPSK over flat Rayleigh with perfect CSI (Es/N0 = snr)."""
    gb = 10 ** (np.asarray(snr_db) / 10) / 2
    return 0.5 * (1 - np.sqrt(gb / (1 + gb)))


# ---- estimators: callable(sample dict) -> H_hat (B, n_sc, n_sym) -------------------------
class Perfect:
    def __call__(self, s):
        return s["H"]


class LS:
    def __init__(self, link):
        self.est = LSEstimator(link.rg)

    def __call__(self, s):
        return self.est(s["y"])


class LMMSE:
    """assumed_link: link whose PDP is assumed for R_hh (defaults to the true one)."""

    def __init__(self, link, assumed_link=None):
        a = assumed_link or link
        self.est = LMMSEEstimator(link.rg, a.delays, a.powers, link.sc_freqs, CFG.sys.n_fft)

    def __call__(self, s):
        return self.est(s["y"], s["noise_var"])


class NNEstimator:
    def __init__(self, net, link, batch: int = 500):
        self.net, self.ls, self.batch = net, LSEstimator(link.rg), batch
        self.device = next(net.parameters()).device

    @torch.no_grad()
    def __call__(self, s):
        x = estimator_inputs(s["y"], s["snr_db"], self.ls)
        out = [self.net(torch.from_numpy(x[i:i + self.batch]).to(self.device)).cpu().numpy()
               for i in range(0, len(x), self.batch)]
        return r2c(np.concatenate(out))


def sweep(link, estimators: dict, snrs, n_slots: int, seed: int, batch: int = 500, verbose=True):
    """MSE and uncoded BER (ZF + max-log) per estimator per SNR. Same slots for every method."""
    rng = np.random.default_rng(seed)
    res = {"snr_db": list(snrs), "n_slots": n_slots,
           "mse": {k: [] for k in estimators}, "ber": {k: [] for k in estimators}}
    for snr in snrs:
        se, err, nb, ns = {k: 0.0 for k in estimators}, {k: 0 for k in estimators}, 0, 0
        for _ in range(n_slots // batch):
            s = link.generate(batch, snr, rng)
            nb += s["bits"].size
            ns += batch
            for k, est in estimators.items():
                H_hat = est(s)
                se[k] += mse(H_hat, s["H"]) * batch
                err[k] += int(np.sum((detect(s["y"], H_hat, s["noise_var"], link.rg, link.mod) < 0) != s["bits"]))
        for k in estimators:
            res["mse"][k].append(se[k] / ns)
            res["ber"][k].append(err[k] / nb)
        if verbose:
            print(f"SNR {snr:2d} dB | " + " ".join(
                f"{k}: {10*np.log10(max(res['mse'][k][-1], 1e-30)):6.2f}dB/{res['ber'][k][-1]:.2e}"
                for k in estimators))
    return res


def plot_curves(res, keys, path, kind, title, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for k in keys:
        y = res[kind][k]
        if kind == "mse":
            if k == "Perfect":
                continue
            ax.plot(res["snr_db"], 10 * np.log10(y), marker=MARKERS.get(k, "o"), ms=4,
                    color=COLORS.get(k), label=k)
        else:
            ax.semilogy(res["snr_db"], y, marker=MARKERS.get(k, "o"), ms=4, color=COLORS.get(k), label=k)
    ax.set(xlabel="SNR (dB)", ylabel="MSE (dB)" if kind == "mse" else "Uncoded BER", title=title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    if own:
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


# ---- phases ---------------------------------------------------------------------------------
def phase1(n_slots: int):
    c = CFG.sys
    link = OFDMLink(c, c.dense_spacing)
    snrs = list(c.snr_test_db)
    res = sweep(link, {"Perfect": Perfect(), "LS": LS(link), "LMMSE": LMMSE(link)}, snrs, n_slots, CFG.seed)
    res["pdp_rms"] = link.rms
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
    plot_curves(res, ["Perfect", "LMMSE", "LS"], None, "ber", "BER, QPSK, dense pilots", ax[0])
    plot_curves(res, ["LMMSE", "LS"], None, "mse", "Channel estimation MSE", ax[1])
    fig.tight_layout()
    fig.savefig("plots/p1_ber_classical.png", dpi=150)
    print(json.dumps(res["checks"], indent=2))
    return res


def phase2(n_slots: int):
    from train import load_model
    c = CFG.sys
    link = OFDMLink(c, c.dense_spacing)
    ests = {"Perfect": Perfect(), "LS": LS(link), "LMMSE": LMMSE(link),
            "CNN": NNEstimator(load_model("cnn", "dense"), link)}
    res = sweep(link, ests, list(c.snr_test_db), n_slots, CFG.seed + 2)
    res["checks"] = {
        "cnn_mse_below_ls_all_snr": bool(all(a < b for a, b in zip(res["mse"]["CNN"], res["mse"]["LS"]))),
        "cnn_mse_below_lmmse_snrs": [s for s, a, b in zip(res["snr_db"], res["mse"]["CNN"], res["mse"]["LMMSE"]) if a < b],
    }
    with open("results/p2.json", "w") as f:
        json.dump(res, f, indent=2)
    keys = ["Perfect", "LMMSE", "CNN", "LS"]
    plot_curves(res, keys, "plots/p2_mse_vs_snr.png", "mse", "Channel estimation MSE (dense pilots)")
    plot_curves(res, keys, "plots/p2_ber_vs_snr.png", "ber", "Uncoded BER, ZF + max-log (dense pilots)")
    print(json.dumps(res["checks"], indent=2))
    return res


BLER_BLOCK_BITS = 100   # uncoded frame-error proxy: a block of K bits fails if any bit is wrong


def phase3(n_slots: int):
    """Pilot reduction: dense (every 6th SC) vs sparse (every 12th SC)."""
    from train import load_model
    c = CFG.sys
    links = {"dense": OFDMLink(c, c.dense_spacing), "sparse": OFDMLink(c, c.sparse_spacing)}
    out = {"snr_db": list(c.snr_test_db), "mse": {}, "ber": {}, "throughput": {}, "overhead": {},
           "bler_block_bits": BLER_BLOCK_BITS}
    for pil, link in links.items():
        ests = {"LS": LS(link), "LMMSE": LMMSE(link), "CNN": NNEstimator(load_model("cnn", pil), link)}
        r = sweep(link, ests, out["snr_db"], n_slots, CFG.seed + 3)
        bps = link.mod.bits_per_sym
        for k in ests:
            name = f"{k}-{pil}"
            out["mse"][name], out["ber"][name] = r["mse"][k], r["ber"][k]
            bler = 1 - (1 - np.array(r["ber"][k])) ** BLER_BLOCK_BITS
            out["throughput"][name] = ((1 - bler) * link.rg.n_data * bps).tolist()   # bits / slot
            out["overhead"][name] = link.rg.overhead

    snrs = out["snr_db"]
    i10, i15 = snrs.index(10), snrs.index(16)   # 15 dB is not on the 2 dB grid; 16 dB used
    table = []
    for name in out["mse"]:
        table.append({"method": name, "pilot_overhead_pct": 100 * out["overhead"][name],
                      "mse_db_10dB": 10 * np.log10(out["mse"][name][i10]),
                      f"ber_{snrs[i15]}dB": out["ber"][name][i15],
                      "throughput_bits_per_slot_20dB": out["throughput"][name][snrs.index(20)]})
    out["table"] = table
    # Where does CNN-sparse match (MSE <=) LS-dense?
    out["cnn_sparse_le_ls_dense_mse_snrs"] = [s for s, a, b in zip(snrs, out["mse"]["CNN-sparse"], out["mse"]["LS-dense"]) if a <= b]
    out["cnn_sparse_le_ls_dense_ber_snrs"] = [s for s, a, b in zip(snrs, out["ber"]["CNN-sparse"], out["ber"]["LS-dense"]) if a <= b]
    out["throughput_gain_pct_cnn_sparse_vs_ls_dense"] = [
        100 * (a / b - 1) for a, b in zip(out["throughput"]["CNN-sparse"], out["throughput"]["LS-dense"])]
    out["throughput_gain_pct_cnn_sparse_vs_cnn_dense"] = [
        100 * (a / b - 1) for a, b in zip(out["throughput"]["CNN-sparse"], out["throughput"]["CNN-dense"])]
    with open("results/p3.json", "w") as f:
        json.dump(out, f, indent=2)

    style = {"LS-dense": ("#d62728", "-"), "LMMSE-dense": ("#1f77b4", "-"), "CNN-dense": ("#2ca02c", "-"),
             "LS-sparse": ("#d62728", "--"), "LMMSE-sparse": ("#1f77b4", "--"), "CNN-sparse": ("#2ca02c", "--")}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (col, ls_) in style.items():
        ax[0].plot(snrs, 10 * np.log10(out["mse"][name]), ls_, color=col, marker=MARKERS[name.split("-")[0]], ms=4, label=name)
        ax[1].semilogy(snrs, out["ber"][name], ls_, color=col, marker=MARKERS[name.split("-")[0]], ms=4, label=name)
    ax[0].set(xlabel="SNR (dB)", ylabel="MSE (dB)", title="Estimation MSE: dense (solid) vs sparse (dashed)")
    ax[1].set(xlabel="SNR (dB)", ylabel="Uncoded BER", title="BER: dense (solid) vs sparse (dashed)")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/p3_pilot_reduction.png", dpi=150)
    for row in table:
        print(row)
    print("CNN-sparse <= LS-dense (MSE) at:", out["cnn_sparse_le_ls_dense_mse_snrs"])
    print("CNN-sparse <= LS-dense (BER) at:", out["cnn_sparse_le_ls_dense_ber_snrs"])
    return out


def phase4(n_slots: int):
    """Mismatch: everything trained/designed for the 'train' PDP, tested on 'long' (ISI) and 'short'."""
    from config import PROFILES
    from train import load_model
    c = CFG.sys
    cnn = load_model("cnn", "dense")
    train_link = OFDMLink(c, c.dense_spacing, PROFILES["train"])
    out = {"snr_db": list(c.snr_test_db), "channels": {}}
    for ch in ("train", "long", "short"):
        link = OFDMLink(c, c.dense_spacing, PROFILES[ch])
        ests = {"Perfect": Perfect(), "LS": LS(link), "LMMSE-mismatch": LMMSE(link, train_link),
                "LMMSE-genie": LMMSE(link), "CNN": NNEstimator(cnn, link)}
        print(f"--- channel: {ch} (RMS {link.rms:.2f}, delays {link.delays.tolist()})")
        r = sweep(link, ests, out["snr_db"], n_slots, CFG.seed + 4)
        r["rms"] = link.rms
        out["channels"][ch] = r

    # Degradation (dB MSE increase vs the same method on the training channel), averaged over SNR,
    # and gap to genie LMMSE on the same channel.
    deg = {}
    for ch in ("long", "short"):
        deg[ch] = {}
        for k in ("LS", "LMMSE-mismatch", "LMMSE-genie", "CNN"):
            m_mis = 10 * np.log10(out["channels"][ch]["mse"][k])
            m_trn = 10 * np.log10(out["channels"]["train"]["mse"]["LMMSE-genie" if k == "LMMSE-mismatch" else k])
            gap = m_mis - 10 * np.log10(out["channels"][ch]["mse"]["LMMSE-genie"])
            deg[ch][k] = {"mse_increase_db_vs_train_channel_mean": float(np.mean(m_mis - m_trn)),
                          "mse_increase_db_vs_train_channel_at_10dB": float((m_mis - m_trn)[out["snr_db"].index(10)]),
                          "mse_increase_db_vs_train_channel_at_20dB": float((m_mis - m_trn)[out["snr_db"].index(20)]),
                          "gap_to_genie_lmmse_db_mean": float(np.mean(gap))}
    out["degradation"] = deg
    with open("results/p4.json", "w") as f:
        json.dump(out, f, indent=2)

    keys = ["LMMSE-genie", "LMMSE-mismatch", "CNN", "LS"]
    style = {"LMMSE-genie": ("#1f77b4", "-"), "LMMSE-mismatch": ("#1f77b4", "--"), "CNN": ("#2ca02c", "-"), "LS": ("#d62728", "-")}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for j, ch in enumerate(("train", "long", "short")):
        r = out["channels"][ch]
        for k in keys:
            col, ls_ = style[k]
            ax[0, j].plot(r["snr_db"], 10 * np.log10(r["mse"][k]), ls_, color=col, marker="o", ms=3, label=k)
        for k in ["Perfect"] + keys:
            col, ls_ = style.get(k, ("#222222", "-"))
            ax[1, j].semilogy(r["snr_db"], r["ber"][k], ls_, color=col, marker="o", ms=3, label=k)
        title = {"train": "Training PDP (matched)", "long": "Long PDP, RMS 6 + ISI", "short": "Short PDP, RMS 1"}[ch]
        ax[0, j].set(title=f"MSE: {title}", xlabel="SNR (dB)", ylabel="MSE (dB)")
        ax[1, j].set(title=f"BER: {title}", xlabel="SNR (dB)", ylabel="Uncoded BER")
    for a in ax.ravel():
        a.grid(alpha=0.3, which="both")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/p4_mismatch.png", dpi=150)
    print(json.dumps(deg, indent=2))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=int, required=True)
    p.add_argument("--n-slots", type=int, default=CFG.train.n_test_per_snr)
    a = p.parse_args()
    {1: phase1, 2: phase2, 3: phase3, 4: phase4}[a.phase](a.n_slots)
