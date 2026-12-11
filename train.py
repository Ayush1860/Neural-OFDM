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
from torch.utils.data import DataLoader

from config import CFG, PROFILES
from data import make_estimation_set
from models.cnn_estimator import CNNEstimator
from ofdm.transceiver import OFDMLink

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS = {"cnn": CNNEstimator}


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


def load_model(model: str, pilots: str):
    net = MODELS[model]()
    net.load_state_dict(torch.load(ckpt_path(model, pilots), map_location="cpu"))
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
          init: str = None, lr: float = None, tag: str = None):
    tc = CFG.train
    seed_all(tc.seed)
    n_train = n_train or tc.n_train
    link = OFDMLink(CFG.sys, spacing(pilots), PROFILES[profile])
    val = DataLoader(make_estimation_set(link, tc.n_val, CFG.sys.snr_train_db, seed=10_000),
                     batch_size=512)

    net = MODELS[model]().to(DEVICE)
    if init:
        net.load_state_dict(torch.load(init, map_location=DEVICE))
    opt = torch.optim.Adam(net.parameters(), lr=lr or tc.lr)
    steps = epochs * int(np.ceil(n_train / tc.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    hist, best, t0 = [], float("inf"), time.time()
    os.makedirs("checkpoints", exist_ok=True)
    out = ckpt_path(model, pilots) if tag is None else f"checkpoints/{tag}.pt"
    for ep in range(epochs):
        ds = make_estimation_set(link, n_train, CFG.sys.snr_train_db, seed=tc.seed * 1000 + ep)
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
        if v < best:
            best = v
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnn", choices=list(MODELS))
    p.add_argument("--pilots", default="dense", choices=["dense", "sparse"])
    p.add_argument("--epochs", type=int, default=CFG.train.epochs)
    p.add_argument("--profile", default="train", choices=list(PROFILES))
    a = p.parse_args()
    print(f"device: {DEVICE}")
    train(a.model, a.pilots, a.epochs, a.profile)
