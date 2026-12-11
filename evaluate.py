"""Evaluation sweeps. Usage: python evaluate.py --phase {1,2} [--n-slots N]"""
import argparse
import json
import os

import sys

import matplotlib
if "ipykernel" not in sys.modules:      # headless for scripts, inline plots in notebooks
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
        if path:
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
        ests = {"LS": LS(link), "LMMSE": LMMSE(link), "CNN": NNEstimator(load_model("cnn", pil), link),
                "Transformer": NNEstimator(load_model("transformer", pil), link)}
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
             "Transformer-dense": ("#9467bd", "-"),
             "LS-sparse": ("#d62728", "--"), "LMMSE-sparse": ("#1f77b4", "--"), "CNN-sparse": ("#2ca02c", "--"),
             "Transformer-sparse": ("#9467bd", "--")}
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
    for ref in ("LS-dense", "CNN-dense", "Transformer-dense", "LMMSE-dense"):
        out[f"tf_sparse_le_{ref}_mse_snrs"] = [s for s, a, b in zip(snrs, out["mse"]["Transformer-sparse"], out["mse"][ref]) if a <= b]
        out[f"tf_sparse_le_{ref}_ber_snrs"] = [s for s, a, b in zip(snrs, out["ber"]["Transformer-sparse"], out["ber"][ref]) if a <= b]
        out[f"throughput_gain_pct_tf_sparse_vs_{ref}"] = [
            100 * (a / b - 1) for a, b in zip(out["throughput"]["Transformer-sparse"], out["throughput"][ref])]
        print(f"Transformer-sparse <= {ref}: MSE at {out[f'tf_sparse_le_{ref}_mse_snrs']}, BER at {out[f'tf_sparse_le_{ref}_ber_snrs']}")
    with open("results/p3.json", "w") as f:
        json.dump(out, f, indent=2)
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


# ---- Phase 5: detectors return LLRs (3GPP sign) of shape (B, n_data, bps) --------------------
class ChainDetector:
    """Classical chain: channel estimate -> ZF -> max-log demapper."""

    def __init__(self, est, link):
        self.est, self.link = est, link

    def __call__(self, s):
        return detect(s["y"], self.est(s), s["noise_var"], self.link.rg, self.link.mod)


class NeuralRXDetector:
    def __init__(self, net, link, batch: int = 500):
        from data import rx_inputs
        self.net, self.link, self.batch, self.rx_inputs = net, link, batch, rx_inputs
        self.device = next(net.parameters()).device

    @torch.no_grad()
    def __call__(self, s):
        x = self.rx_inputs(s["y"], s["snr_db"], self.link.rg)
        lg = np.concatenate([self.net(torch.from_numpy(x[i:i + self.batch]).to(self.device)).float().cpu().numpy()
                             for i in range(0, len(x), self.batch)])
        return -lg[:, :, self.link.rg.data_mask].transpose(0, 2, 1)      # LLR = -logit


CAL_EDGES = np.linspace(0, 0.5, 26)   # bins of predicted bit-error probability


def ber_sweep(link, detectors: dict, snrs, n_slots: int, seed: int, batch: int = 500):
    """BER per detector per SNR, plus pooled calibration statistics (predicted vs empirical error)."""
    rng = np.random.default_rng(seed)
    res = {"snr_db": list(snrs), "n_slots": n_slots, "ber": {k: [] for k in detectors}}
    nb_ = len(CAL_EDGES) - 1
    cal = {k: {"n": np.zeros(nb_), "p_sum": np.zeros(nb_), "err": np.zeros(nb_)} for k in detectors}
    for snr in snrs:
        err, nb = {k: 0 for k in detectors}, 0
        for _ in range(n_slots // batch):
            s = link.generate(batch, snr, rng)
            nb += s["bits"].size
            for k, det in detectors.items():
                llr = det(s)
                e = (llr < 0) != s["bits"]
                err[k] += int(e.sum())
                p = 1 / (1 + np.exp(np.minimum(np.abs(llr), 50)))       # predicted P(bit error)
                idx = np.clip(np.digitize(p.ravel(), CAL_EDGES) - 1, 0, nb_ - 1)
                cal[k]["n"] += np.bincount(idx, minlength=nb_)
                cal[k]["p_sum"] += np.bincount(idx, weights=p.ravel(), minlength=nb_)
                cal[k]["err"] += np.bincount(idx, weights=e.ravel().astype(float), minlength=nb_)
        for k in detectors:
            res["ber"][k].append(err[k] / nb)
        print(f"SNR {snr:2d} dB | " + " ".join(f"{k}: {res['ber'][k][-1]:.2e}" for k in detectors), flush=True)
    res["calibration"] = {}
    for k, c in cal.items():
        ok = c["n"] > 0
        mp, er = c["p_sum"][ok] / c["n"][ok], c["err"][ok] / c["n"][ok]
        res["calibration"][k] = {"mean_pred": mp.tolist(), "emp_err": er.tolist(), "count": c["n"][ok].tolist(),
                                 "ece": float(np.sum(c["n"][ok] * np.abs(mp - er)) / c["n"].sum())}
    return res


def snr_at_ber(snrs, ber, target):
    """SNR (dB) where the BER curve crosses `target` (log-linear interpolation); None if never reached."""
    lb = np.log10(np.maximum(ber, 1e-12))
    for i in range(1, len(snrs)):
        if lb[i - 1] >= np.log10(target) > lb[i]:
            t = (np.log10(target) - lb[i - 1]) / (lb[i] - lb[i - 1])
            return float(snrs[i - 1] + t * (snrs[i] - snrs[i - 1]))
    return None


def phase5(n_slots: int):
    from config import PROFILES
    from train import load_model
    c = CFG.sys
    rx, cnn = load_model("neuralrx", "dense"), load_model("cnn", "dense")
    train_link = OFDMLink(c, c.dense_spacing, PROFILES["train"])
    snrs = list(c.snr_test_db)
    out = {"channels": {}}
    for ch in ("train", "long", "short"):
        link = OFDMLink(c, c.dense_spacing, PROFILES[ch])
        dets = {"Perfect": ChainDetector(Perfect(), link), "LS": ChainDetector(LS(link), link),
                "LMMSE-genie": ChainDetector(LMMSE(link), link)}
        if ch != "train":
            dets["LMMSE-mismatch"] = ChainDetector(LMMSE(link, train_link), link)
        dets["CNN"] = ChainDetector(NNEstimator(cnn, link), link)
        dets["NeuralRX"] = NeuralRXDetector(rx, link)
        print(f"--- channel: {ch}")
        r = ber_sweep(link, dets, snrs, n_slots, CFG.seed + 5)
        ref = "LMMSE-genie" if ch == "train" else "LMMSE-mismatch"
        r["snr_at_ber"] = {k: {str(t): snr_at_ber(snrs, r["ber"][k], t) for t in (1e-1, 1e-2)} for k in dets}
        r["neuralrx_ber_ratio_vs_" + ref] = {str(s_): r["ber"]["NeuralRX"][snrs.index(s_)] / r["ber"][ref][snrs.index(s_)]
                                              for s_ in (10, 20, 30)}
        out["channels"][ch] = r
    with open("results/p5.json", "w") as f:
        json.dump(out, f, indent=2)

    style = {"Perfect": ("#222222", "-"), "LS": ("#d62728", "-"), "LMMSE-genie": ("#1f77b4", "-"),
             "LMMSE-mismatch": ("#1f77b4", "--"), "CNN": ("#2ca02c", "-"), "NeuralRX": ("#ff7f0e", "-")}
    label = {"LMMSE-genie": "LMMSE"}
    # BER, matched channel
    r = out["channels"]["train"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k in ("Perfect", "LMMSE-genie", "CNN", "NeuralRX", "LS"):
        ax.semilogy(snrs, r["ber"][k], style[k][1], color=style[k][0], marker="o", ms=3,
                    label=label.get(k, k) + (" (ZF + max-log)" if k in ("LS", "LMMSE-genie", "CNN") else ""))
    ax.set(xlabel="SNR (dB)", ylabel="Uncoded BER", title="Neural receiver vs classical chains (training PDP)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/p5_neural_rx_ber.png", dpi=150)
    plt.close(fig)
    # Calibration: reliability diagram, matched channel, pooled over 0-30 dB
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot([0, 0.5], [0, 0.5], ":", color="grey", label="Perfectly calibrated")
    for k in ("LS", "LMMSE-genie", "CNN", "NeuralRX"):
        cal = r["calibration"][k]
        ax[0].plot(cal["mean_pred"], cal["emp_err"], style[k][1], color=style[k][0], marker="o", ms=3,
                   label=f"{label.get(k, k)} (ECE {cal['ece']:.4f})")
        ax[1].semilogy(cal["mean_pred"], cal["count"], style[k][1], color=style[k][0], marker="o", ms=3, label=label.get(k, k))
    ax[0].set(xlabel="Predicted bit-error probability  1/(1+e^|LLR|)", ylabel="Empirical bit-error rate",
              title="LLR reliability diagram (training PDP, 0–30 dB pooled)")
    ax[1].set(xlabel="Predicted bit-error probability", ylabel="Number of bits", title="Bits per bin")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/p5_llr_calibration.png", dpi=150)
    plt.close(fig)
    # Mismatch BER
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for j, ch in enumerate(("long", "short")):
        r = out["channels"][ch]
        for k in ("Perfect", "LMMSE-genie", "LMMSE-mismatch", "CNN", "NeuralRX", "LS"):
            ax[j].semilogy(snrs, r["ber"][k], style[k][1], color=style[k][0], marker="o", ms=3, label=k)
        ax[j].set(xlabel="SNR (dB)", ylabel="Uncoded BER",
                  title={"long": "Long PDP, RMS 6 + ISI", "short": "Short PDP, RMS 1"}[ch])
        ax[j].grid(alpha=0.3, which="both")
        ax[j].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/p5_mismatch.png", dpi=150)
    plt.close(fig)
    for ch, r in out["channels"].items():
        print(ch, json.dumps(r["snr_at_ber"]), {k: round(v["ece"], 4) for k, v in r["calibration"].items()})
        print("  ratio", {k: v for k, v in r.items() if k.startswith("neuralrx_ber_ratio")})
    return out


def phase6(n_slots: int):
    """CNN vs Transformer: MSE, parameters, FLOPs, CPU latency; attention to pilot tokens."""
    from analysis.profile import count_flops, n_params, torch_latency_ms
    from train import load_model
    c = CFG.sys
    link = OFDMLink(c, c.dense_spacing)
    nets = {"CNN": load_model("cnn", "dense"), "Transformer": load_model("transformer", "dense")}
    ests = {"LS": LS(link), "LMMSE": LMMSE(link), **{k: NNEstimator(v, link) for k, v in nets.items()}}
    res = sweep(link, ests, list(c.snr_test_db), n_slots, CFG.seed + 6)
    x1 = torch.randn(1, 3, c.n_sc, c.n_sym)
    i10 = res["snr_db"].index(10)
    table = {}
    for k, net in nets.items():
        cpu = net.cpu()
        table[k] = {"params": n_params(cpu), "flops": count_flops(cpu, x1),
                    "cpu_latency_ms_batch1": torch_latency_ms(cpu, x1),
                    "mse_db_10dB": float(10 * np.log10(res["mse"][k][i10])),
                    "mse_db_20dB": float(10 * np.log10(res["mse"][k][res["snr_db"].index(20)])),
                    "mse_db_30dB": float(10 * np.log10(res["mse"][k][-1]))}
        print(k, table[k])
    res["table"] = table

    # Attention: share of attention on tokens whose patch holds a pilot, per layer (200 slots, 10 dB).
    tf = nets["Transformer"].cpu()
    for l in tf.layers:
        l.keep_attn = True
    s = link.generate(200, 10.0, np.random.default_rng(66))
    with torch.no_grad():
        tf(torch.from_numpy(estimator_inputs(s["y"], s["snr_db"], LSEstimator(link.rg))))
    pil = tf.patchify(tf.pilot).reshape(tf.nf * tf.nt, -1).amax(1).numpy() > 0      # (tokens,)
    q = 6 * tf.nt + 3                       # query token: subcarriers 36-41, symbols 6-7 (no pilot)
    att = [l.last_attn.mean((0, 1)).numpy() for l in tf.layers]                      # (tokens, tokens)
    res["attention"] = {"pilot_tokens": int(pil.sum()), "uniform_share": float(pil.mean()),
                        "pilot_share_all_queries_per_layer": [float(a[:, pil].sum(1).mean()) for a in att],
                        "pilot_share_query_token_per_layer": [float(a[q, pil].sum()) for a in att],
                        "query_token": [6, 3]}
    for l in tf.layers:
        l.keep_attn = False
    print(res["attention"])
    with open("results/p6.json", "w") as f:
        json.dump(res, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.1]})
    plot_curves(res, ["LMMSE", "CNN", "Transformer", "LS"], None, "mse", "Channel estimation MSE (dense pilots)", ax[0])
    ax[1].axis("off")
    rows = [["Parameters", *[f"{table[k]['params']/1e3:.0f} k" for k in nets]],
            ["FLOPs / slot", *[f"{table[k]['flops']/1e6:.1f} M" for k in nets]],
            ["CPU latency (batch 1, PyTorch)", *[f"{table[k]['cpu_latency_ms_batch1']:.2f} ms" for k in nets]],
            ["MSE at 10 dB", *[f"{table[k]['mse_db_10dB']:.2f} dB" for k in nets]],
            ["MSE at 20 dB", *[f"{table[k]['mse_db_20dB']:.2f} dB" for k in nets]],
            ["MSE at 30 dB", *[f"{table[k]['mse_db_30dB']:.2f} dB" for k in nets]]]
    tb = ax[1].table(cellText=rows, colLabels=["", *nets], loc="center", cellLoc="center")
    tb.scale(1, 1.8)
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    fig.tight_layout()
    fig.savefig("plots/p6_cnn_vs_transformer.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, len(att), figsize=(3.3 * len(att), 4.6))
    for i, a in enumerate(att):
        m = a[q].reshape(tf.nf, tf.nt)
        ax[i].imshow(m, origin="lower", aspect="auto", cmap="viridis",
                     extent=(-0.5, c.n_sym - 0.5, -0.5, c.n_sc - 0.5))
        for tok in np.nonzero(pil)[0]:
            fi, ti = divmod(tok, tf.nt)
            ax[i].add_patch(plt.Rectangle((ti * tf.pt - 0.5, fi * tf.pf - 0.5), tf.pt, tf.pf, fill=False, ec="white", lw=0.6))
        ax[i].add_patch(plt.Rectangle((3 * tf.pt - 0.5, 6 * tf.pf - 0.5), tf.pt, tf.pf, fill=False, ec="red", lw=1.5))
        ax[i].set(title=f"Layer {i+1}: {100*res['attention']['pilot_share_query_token_per_layer'][i]:.0f}% on pilot tokens",
                  xlabel="OFDM symbol", ylabel="Subcarrier" if i == 0 else None)
    fig.suptitle("Attention from one data token (red) to all tokens; white = tokens holding pilots "
                 f"(uniform share {100*pil.mean():.0f}%). 10 dB, 200 slots, head-averaged", fontsize=10)
    fig.tight_layout()
    fig.savefig("plots/p6_attention.png", dpi=150)
    plt.close(fig)
    return res


FEWSHOT_N = (100, 500, 2000)


def phase9(n_slots: int, epochs: int = 5):
    """Few-shot adaptation: fine-tune the CNN (pre-trained on the training PDP) on N slots of a
    mismatched PDP for 5 epochs. One fixed set of N slots, last epoch kept, Adam 1e-3 + cosine."""
    from config import PROFILES
    from train import ckpt_path, load_model, train
    c = CFG.sys
    train_link = OFDMLink(c, c.dense_spacing, PROFILES["train"])
    out = {"n_samples": [0, *FEWSHOT_N], "epochs": epochs, "targets": {}}
    for tgt in ("long", "short"):
        paths = {n: train("cnn", "dense", epochs, profile=tgt, n_train=n, init=ckpt_path("cnn", "dense"),
                          tag=f"cnn_fewshot_{tgt}_{n}", fixed_data=True) for n in FEWSHOT_N}
        link = OFDMLink(c, c.dense_spacing, PROFILES[tgt])
        ests = {"LS": LS(link), "LMMSE-mismatch": LMMSE(link, train_link), "LMMSE-genie": LMMSE(link),
                "CNN-0": NNEstimator(load_model("cnn", "dense"), link),
                **{f"CNN-{n}": NNEstimator(load_model("cnn", "dense", p_), link) for n, p_ in paths.items()}}
        print(f"--- target: {tgt}")
        r = sweep(link, ests, list(c.snr_test_db), n_slots, CFG.seed + 9)
        db = {k: 10 * np.log10(np.array(v)) for k, v in r["mse"].items()}
        r["summary"] = {k: {"mean_db": float(v.mean()), "db_10dB": float(v[r["snr_db"].index(10)]),
                            "db_20dB": float(v[r["snr_db"].index(20)])} for k, v in db.items()}
        g0 = r["summary"]["CNN-0"]["mean_db"] - r["summary"]["LMMSE-genie"]["mean_db"]
        r["gap_to_genie_closed_pct"] = {n: 100 * (r["summary"]["CNN-0"]["mean_db"] - r["summary"][f"CNN-{n}"]["mean_db"]) / g0
                                        for n in FEWSHOT_N}
        out["targets"][tgt] = r
        print(tgt, json.dumps(r["summary"]), r["gap_to_genie_closed_pct"])
    with open("results/p9.json", "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    xs = np.array(out["n_samples"])
    xpos = np.arange(len(xs))
    for j, tgt in enumerate(("long", "short")):
        sm = out["targets"][tgt]["summary"]
        for key, col, lab in (("mean_db", "#2ca02c", "mean over 0–30 dB"), ("db_10dB", "#17becf", "at 10 dB"),
                              ("db_20dB", "#8c564b", "at 20 dB")):
            ax[j].plot(xpos, [sm[f"CNN-{n}"][key] for n in xs], "-o", color=col, label=f"CNN fine-tuned, {lab}")
        for k, ls_ in (("LMMSE-genie", "-"), ("LMMSE-mismatch", "--")):
            ax[j].axhline(sm[k]["mean_db"], color="#1f77b4", ls=ls_, lw=1, label=f"{k}, mean")
        ax[j].set_xticks(xpos, [str(n) for n in xs])
        ax[j].set(xlabel="Fine-tuning slots from the new channel (5 epochs)", ylabel="MSE (dB)",
                  title={"long": "Target: long PDP (RMS 6 + ISI)", "short": "Target: short PDP (RMS 1)"}[tgt])
        ax[j].grid(alpha=0.3)
        ax[j].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig("plots/p9_fewshot.png", dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=int, required=True)
    p.add_argument("--n-slots", type=int, default=CFG.train.n_test_per_snr)
    a = p.parse_args()
    {1: phase1, 2: phase2, 3: phase3, 4: phase4, 5: phase5, 6: phase6, 9: phase9}[a.phase](a.n_slots)
