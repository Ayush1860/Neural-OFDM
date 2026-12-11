"""Gradient saliency: |d output(RE*) / d input grid|, averaged over slots.

Usage: python -m analysis.saliency   (needs checkpoints/cnn_dense.pt and neuralrx_dense.pt)
Hypothesis tested: the models use a wider context at low SNR, as LMMSE does.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CFG
from data import estimator_inputs, rx_inputs
from ofdm.classical import LSEstimator
from ofdm.transceiver import OFDMLink

TARGET = (36, 6)          # (subcarrier, symbol): a data RE in the middle of the grid
SNRS = (0, 10, 25)
NEAR = 3                  # "local" = within +-3 subcarriers of the target


def saliency_map(net, x: torch.Tensor, in_ch, out_ch) -> np.ndarray:
    """Mean over the batch of sum_{in_ch} |grad| of sum_{out_ch} |d out[out_ch, target]/d x|."""
    f, t = TARGET
    total = 0
    for oc in out_ch:
        xi = x.clone().requires_grad_(True)
        net(xi)[:, oc, f, t].sum().backward()
        total = total + xi.grad[:, in_ch].abs().sum(1)
    return total.mean(0).cpu().numpy()                          # (F, T)


def context_stats(s: np.ndarray) -> dict:
    f, t = TARGET
    w = s / s.sum()
    df = np.arange(s.shape[0])[:, None] - f
    dt = np.arange(s.shape[1])[None, :] - t
    return {"rms_freq_spread_sc": float(np.sqrt((w * df ** 2).sum())),
            "rms_time_spread_sym": float(np.sqrt((w * dt ** 2).sum())),
            "mass_beyond_3sc": float(w[np.abs(df[:, 0]) > NEAR].sum()),
            "mass_at_target_re": float(w[f, t])}


def run(n: int = 256, seed: int = 7):
    from train import DEVICE, load_model
    c = CFG.sys
    link = OFDMLink(c, c.dense_spacing)
    ls = LSEstimator(link.rg)
    nets = {"CNN": load_model("cnn", "dense"), "NeuralRX": load_model("neuralrx", "dense")}
    rng = np.random.default_rng(seed)
    maps, stats = {}, {}
    for snr in SNRS:
        s = link.generate(n, float(snr), rng)
        xin = {"CNN": torch.from_numpy(estimator_inputs(s["y"], s["snr_db"], ls)),
               "NeuralRX": torch.from_numpy(rx_inputs(s["y"], s["snr_db"], link.rg))}
        for k, net in nets.items():
            # CNN: d(H_hat re/im) / d(LS re/im);  NeuralRX: d(bit logits) / d(Y re/im)
            m = saliency_map(net, xin[k].to(DEVICE), [0, 1], [0, 1])
            maps[(k, snr)] = m
            stats.setdefault(k, {})[str(snr)] = context_stats(m)
            print(k, snr, "dB", {a: round(b, 3) for a, b in stats[k][str(snr)].items()})

    # Verdict: "confirmed" only if the frequency spread shrinks monotonically with SNR AND by >10 %
    # from the lowest to the highest SNR; otherwise "refuted".
    verdict = {}
    for k in nets:
        sp = [stats[k][str(s)]["rms_freq_spread_sc"] for s in SNRS]
        verdict[k] = "confirmed" if (sp[0] > sp[1] > sp[2] and (sp[0] - sp[2]) / sp[2] > 0.10) else "refuted"
    out = {"target_re": TARGET, "n_slots": n, "stats": stats, "verdict": verdict}
    with open("results/p7.json", "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(2, 3, figsize=(12, 8.5), gridspec_kw={"hspace": 0.45})
    for i, k in enumerate(nets):
        for j, snr in enumerate(SNRS):
            m = maps[(k, snr)]
            im = ax[i, j].imshow(m / m.max(), aspect="auto", origin="lower", cmap="magma",
                                 norm=matplotlib.colors.PowerNorm(0.4, vmin=0, vmax=1))
            pf, pt = np.nonzero(link.rg.pilot_mask)
            ax[i, j].scatter(pt, pf, s=14, facecolors="none", edgecolors="cyan", lw=0.6, marker="s", label="pilot RE")
            ax[i, j].scatter([TARGET[1]], [TARGET[0]], s=40, facecolors="none", edgecolors="lime", label="output RE")
            st = stats[k][str(snr)]
            ax[i, j].set_title(f"{k}, {snr} dB\nfreq spread {st['rms_freq_spread_sc']:.1f} SC, "
                               f"{100*st['mass_beyond_3sc']:.0f}% beyond ±3 SC", fontsize=9)
            ax[i, j].set(xlabel="OFDM symbol", ylabel="Subcarrier")
        fig.colorbar(im, ax=ax[i].tolist(), shrink=0.8, label="|gradient| (normalised, gamma 0.4)")
    ax[0, 0].legend(fontsize=7, loc="upper right")
    fig.savefig("plots/p7_saliency.png", dpi=150, bbox_inches="tight")
    print(json.dumps(verdict))
    return out


if __name__ == "__main__":
    run()
