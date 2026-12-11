"""Parameter count, FLOPs and CPU latency of PyTorch models."""
import copy
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def count_flops(model, x) -> int:
    """FLOPs for one forward pass (matmul/conv/attention; 1 MAC = 2 FLOPs).
    Counted on a train-mode copy: in eval mode nn.MultiheadAttention takes a fused fast path
    that the FLOP counter does not see. (Train vs eval does not change the arithmetic.)"""
    m = copy.deepcopy(model).cpu().train()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x.cpu())
    return int(fc.get_total_flops())


def torch_latency_ms(model, x, n: int = 200, warmup: int = 20) -> float:
    """Median wall-clock latency (ms) of one forward pass on CPU."""
    model = model.eval().cpu()
    x = x.cpu()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e3)
