"""Generic trainer. Usage: python train.py --model cnn --pilots dense [--epochs 30] [--profile train]

A fresh training set (n_train slots, SNR ~ U[0, 30] dB) is simulated every epoch from a
seeded RNG; the validation set is fixed.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import CFG, PROFILES
from data import bits_grid, make_estimation_set, rx_inputs
from models.cnn_estimator import CNNEstimator
from models.neural_rx import NeuralRX
from models.transformer_est import TransformerEstimator
from ofdm.transceiver import OFDMLink

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS = {"cnn": CNNEstimator, "neuralrx": NeuralRX, "transformer": TransformerEstimator}


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def nmse_loss(pred, target):
    err = (pred - target).pow(2).sum(dim=(1, 2, 3))
    return (err / target.pow(2).sum(dim=(1, 2, 3))).mean()


def spacing(pilots: str) -> int:
    return {"dense": CFG.sys.dense_spacing, "sparse": CFG.sys.sparse_spacing}[pilots]


def ckpt_path(model: str, pilots: str) -> str:
    return f"checkpoints/{model}_{pilots}.pt"


def build(model: str, pilots: str):
    """The Transformer's pilot-flag feature depends on the pilot pattern; the CNNs do not need it."""
    return MODELS[model](pilot_spacing=spacing(pilots)) if model == "transformer" else MODELS[model]()


def load_model(model: str, pilots: str, path: str = None):
    net = build(model, pilots)   # QPSK default (bits_per_sym=2 for the neural receiver)
    net.load_state_dict(torch.load(path or ckpt_path(model, pilots), map_location="cpu"))
    return net.to(DEVICE).eval()


@torch.no_grad()
def evaluate_loss(net, loader):
    net.eval()
    tot, n = 0.0, 0
    for x, h in loader:
        x, h = x.to(DEVICE), h.to(DEVICE)
        tot += nmse_loss(net(x), h).item() * len(x)
        n += len(x)
    return tot / n


def train(model: str, pilots: str, epochs: int, profile: str = "train", n_train: int = None,
          init: str = None, lr: float = None, tag: str = None, fixed_data: bool = False):
    """fixed_data=True (few-shot): one fixed set of n_train slots is reused every epoch and the
    last epoch is kept (no checkpoint selection on the target-domain validation set)."""
    tc = CFG.train
    seed_all(tc.seed)
    n_train = n_train or tc.n_train
    link = OFDMLink(CFG.sys, spacing(pilots), PROFILES[profile])
    val = DataLoader(make_estimation_set(link, tc.n_val, CFG.sys.snr_train_db, seed=10_000),
                     batch_size=512)

    net = build(model, pilots).to(DEVICE)
    if init:
        net.load_state_dict(torch.load(init, map_location=DEVICE))
    opt = torch.optim.Adam(net.parameters(), lr=lr or tc.lr)
    steps = epochs * int(np.ceil(n_train / tc.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    hist, best, t0 = [], float("inf"), time.time()
    os.makedirs("checkpoints", exist_ok=True)
    out = ckpt_path(model, pilots) if tag is None else f"checkpoints/{tag}.pt"
    fixed = make_estimation_set(link, n_train, CFG.sys.snr_train_db, seed=tc.seed * 1000 + 777) if fixed_data else None
    for ep in range(epochs):
        ds = fixed if fixed is not None else make_estimation_set(link, n_train, CFG.sys.snr_train_db, seed=tc.seed * 1000 + ep)
        loader = DataLoader(ds, batch_size=tc.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(ep))
        net.train()
        tr = 0.0
        for x, h in loader:
            x, h = x.to(DEVICE), h.to(DEVICE)
            loss = nmse_loss(net(x), h)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tr += loss.item() * len(x)
        v = evaluate_loss(net, val)
        hist.append({"epoch": ep + 1, "train_nmse": tr / n_train, "val_nmse": v})
        if fixed_data or v < best:
            best = min(best, v)
            torch.save(net.state_dict(), out)
        print(f"ep {ep+1:2d}/{epochs} train NMSE {10*np.log10(tr/n_train):6.2f} dB | "
              f"val {10*np.log10(v):6.2f} dB | {time.time()-t0:5.0f}s")

    os.makedirs("results", exist_ok=True)
    name = tag or f"{model}_{pilots}"
    with open(f"results/train_{name}.json", "w") as f:
        json.dump({"model": model, "pilots": pilots, "profile": profile, "device": str(DEVICE),
                   "params": sum(p.numel() for p in net.parameters()), "epochs": epochs,
                   "train_time_s": time.time() - t0, "best_val_nmse": best, "history": hist}, f, indent=2)
    return out


def rx_batch(link, b, rng, snr=None):
    snr = rng.uniform(*CFG.sys.snr_train_db, size=b) if snr is None else snr
    s = link.generate(b, snr, rng)
    return torch.from_numpy(rx_inputs(s["y"], s["snr_db"], link.rg)), torch.from_numpy(bits_grid(s["bits"], link.rg))


def masked_bce(logits, target, data_mask):
    l = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (l * data_mask).sum() / (data_mask.sum() * logits.shape[0] * logits.shape[1])


def train_rx(pilots: str, epochs: int, profile: str = "train"):
    """Neural receiver: BCE-with-logits on data REs; a fresh batch is simulated every step."""
    tc = CFG.train
    seed_all(tc.seed)
    link = OFDMLink(CFG.sys, spacing(pilots), PROFILES[profile])
    mask = torch.from_numpy(link.rg.data_mask.astype(np.float32)).to(DEVICE)
    xv, bv = rx_batch(link, tc.n_val, np.random.default_rng(10_000))
    net = NeuralRX(link.mod.bits_per_sym).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=tc.lr)
    steps_ep = int(np.ceil(tc.n_train / tc.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_ep)
    rng = np.random.default_rng(tc.seed)
    os.makedirs("checkpoints", exist_ok=True)
    out, hist, best, t0 = ckpt_path("neuralrx", pilots), [], float("inf"), time.time()
    for ep in range(epochs):
        net.train()
        tr = 0.0
        for _ in range(steps_ep):
            x, b = rx_batch(link, tc.batch_size, rng)
            x, b = x.to(DEVICE), b.to(DEVICE)
            loss = masked_bce(net(x), b, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tr += loss.item()
        net.eval()
        vl, ve = 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(xv), 500):
                x, b = xv[i:i + 500].to(DEVICE), bv[i:i + 500].to(DEVICE)
                lg = net(x)
                vl += masked_bce(lg, b, mask).item() * len(x)
                ve += (((lg > 0).float() != b).float() * mask).sum().item()
        vl /= len(xv)
        vber = ve / (len(xv) * link.rg.n_data * link.mod.bits_per_sym)
        hist.append({"epoch": ep + 1, "train_bce": tr / steps_ep, "val_bce": vl, "val_ber": vber})
        if vl < best:
            best = vl
            torch.save(net.state_dict(), out)
        print(f"ep {ep+1:2d}/{epochs} train BCE {tr/steps_ep:.4f} | val BCE {vl:.4f} BER {vber:.4e} | {time.time()-t0:5.0f}s", flush=True)
    with open(f"results/train_neuralrx_{pilots}.json", "w") as f:
        json.dump({"model": "neuralrx", "pilots": pilots, "profile": profile, "device": str(DEVICE),
                   "params": sum(p.numel() for p in net.parameters()), "epochs": epochs,
                   "train_time_s": time.time() - t0, "best_val_bce": best, "history": hist}, f, indent=2)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnn", choices=list(MODELS))
    p.add_argument("--pilots", default="dense", choices=["dense", "sparse"])
    p.add_argument("--epochs", type=int, default=CFG.train.epochs)
    p.add_argument("--profile", default="train", choices=list(PROFILES))
    a = p.parse_args()
    print(f"device: {DEVICE}")
    if a.model == "neuralrx":
        train_rx(a.pilots, a.epochs, a.profile)
    else:
        train(a.model, a.pilots, a.epochs, a.profile)
