"""ONNX export, static INT8 quantisation (QDQ, per-channel) and CPU latency benchmark.

Usage: python -m analysis.quantize   (needs the dense checkpoints of cnn, transformer, neuralrx)
Latency: batch 1, CPU, onnxruntime with 1 intra-op thread. Each variant is timed in 5 rounds,
alternating FP32/INT8, of 200 runs (after 20 warm-up runs); we report the median of the 5 round
medians and the min-max range across rounds (laptop timings vary by tens of percent between runs).
"""
import json
import os
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from analysis.profile import count_flops, n_params
from config import CFG
from data import estimator_inputs, r2c, rx_inputs
from ofdm.classical import LMMSEEstimator, LSEstimator, detect, mse
from ofdm.transceiver import OFDMLink

OUT = "checkpoints/onnx"
N_RUNS, N_WARM, N_ROUNDS = 200, 20, 5
SNR_EVAL = 10.0


def median_ms(fn, n=N_RUNS, warm=N_WARM) -> float:
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e3)


class Reader(CalibrationDataReader):
    def __init__(self, xs):
        self.it = iter([{"x": x[None]} for x in xs])

    def get_next(self):
        return next(self.it, None)


def export_and_quantize(name, net, calib: np.ndarray):
    os.makedirs(OUT, exist_ok=True)
    fp32, pre, int8 = f"{OUT}/{name}_fp32.onnx", f"{OUT}/{name}_pre.onnx", f"{OUT}/{name}_int8.onnx"
    net = net.cpu().eval()
    torch.onnx.export(net, torch.from_numpy(calib[:1]), fp32, input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, opset_version=17)
    quant_pre_process(fp32, pre, skip_symbolic_shape=True)   # symbolic inference cannot handle the patch reshape
    quantize_static(pre, int8, Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    return fp32, int8


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def timed_rounds(fns: dict) -> dict:
    """fns: tag -> callable. Round-robin timing; returns tag -> (median of round medians, min, max)."""
    meds = {k: [] for k in fns}
    for _ in range(N_ROUNDS):
        for k, fn in fns.items():
            meds[k].append(median_ms(fn))
    return {k: (float(np.median(v)), float(min(v)), float(max(v))) for k, v in meds.items()}


def run_batched(sess, x, b=250):
    return np.concatenate([sess.run(None, {"x": x[i:i + b]})[0] for i in range(0, len(x), b)])


def main(n_eval: int = 1000):
    from train import load_model
    c = CFG.sys
    link = OFDMLink(c, c.dense_spacing)
    ls = LSEstimator(link.rg)
    lm = LMMSEEstimator(link.rg, link.delays, link.powers, link.sc_freqs, c.n_fft)
    rng = np.random.default_rng(88)

    # calibration data: 128 slots, SNR ~ U[0, 30]
    snr_c = rng.uniform(0, 30, 128)
    sc = link.generate(128, snr_c, rng)
    calib = {"est": estimator_inputs(sc["y"], snr_c, ls), "rx": rx_inputs(sc["y"], snr_c, link.rg)}
    # evaluation data at 10 dB
    s = link.generate(n_eval, SNR_EVAL, rng)
    x_est, x_rx = estimator_inputs(s["y"], s["snr_db"], ls), rx_inputs(s["y"], s["snr_db"], link.rg)

    rows = {}
    # --- classical baselines (NumPy, one slot) --------------------------------------------------
    y1, nv1 = s["y"][:1], s["noise_var"][:1]
    n_p, n_re = link.rg.n_pilots, c.n_sc * c.n_sym
    rows["LS"] = {"params": 0, "flops": int(8 * c.n_sc * link.rg.pilot_sc.size * 2 + 8 * c.n_sc * 2 * c.n_sym),
                  "fp32_ms": median_ms(lambda: ls(y1)), "int8_ms": None,
                  "mse_db_10dB": 10 * np.log10(mse(ls(s["y"]), s["H"]))}
    lm(y1, nv1)                                                         # fill the weight cache
    rows["LMMSE (cached W)"] = {"params": 0, "flops": int(8 * n_re * n_p),
                                "fp32_ms": median_ms(lambda: lm(y1, nv1)), "int8_ms": None,
                                "mse_db_10dB": 10 * np.log10(mse(lm(s["y"], s["noise_var"]), s["H"]))}

    def lm_recompute():
        lm._cache.clear()
        lm(y1, nv1)
    # complex LU of R_pp (8/3 n^3) + 2 triangular solves for n_re right-hand sides (8 n^2 each) + apply
    rows["LMMSE (W per slot)"] = {"params": 0, "flops": int(8 / 3 * n_p ** 3 + 8 * n_p ** 2 * n_re + 8 * n_re * n_p),
                                  "fp32_ms": median_ms(lm_recompute), "int8_ms": None,
                                  "mse_db_10dB": rows["LMMSE (cached W)"]["mse_db_10dB"]}
    detect_ms = median_ms(lambda: detect(y1, s["H"][:1], nv1, link.rg, link.mod))

    # --- neural models: ONNX FP32 vs INT8 -------------------------------------------------------
    def ber(llr):
        return float(np.mean((llr < 0) != s["bits"]))

    lm_H = lm(s["y"], s["noise_var"])
    rows["LMMSE (cached W)"]["ber_10dB"] = rows["LMMSE (W per slot)"]["ber_10dB"] = ber(detect(s["y"], lm_H, s["noise_var"], link.rg, link.mod))
    rows["LS"]["ber_10dB"] = ber(detect(s["y"], ls(s["y"]), s["noise_var"], link.rg, link.mod))

    for name, key, x, kind in (("CNN", "cnn", x_est, "est"), ("Transformer", "transformer", x_est, "est"),
                               ("NeuralRX", "neuralrx", x_rx, "rx")):
        net = load_model(key, "dense").cpu()
        fp32, int8 = export_and_quantize(key, net, calib[kind])
        variants = [("fp32", fp32), ("int8", int8)]
        if key == "transformer":    # standard Transformer recipe: dynamic (weight-only) INT8 for MatMul/Gemm
            dyn = f"{OUT}/{key}_int8dyn.onnx"
            quantize_dynamic(fp32, dyn, weight_type=QuantType.QInt8)
            variants.append(("int8dyn", dyn))
        r = {"params": n_params(net), "flops": count_flops(net, torch.from_numpy(x[:1])),
             **{f"onnx_{t}_mb": os.path.getsize(p_) / 1e6 for t, p_ in variants}}
        sessions = {tag: session(path) for tag, path in variants}
        x1 = x[:1]
        lat = timed_rounds({tag: (lambda se=se: se.run(None, {"x": x1})) for tag, se in sessions.items()})
        for tag, (m, lo, hi) in lat.items():
            r[f"{tag}_ms"], r[f"{tag}_ms_range"] = m, [lo, hi]
        for tag, sess in sessions.items():
            out = run_batched(sess, x)
            if kind == "est":
                H_hat = r2c(out)
                r[f"mse_db_10dB_{tag}"] = float(10 * np.log10(mse(H_hat, s["H"])))
                r[f"ber_10dB_{tag}"] = ber(detect(s["y"], H_hat, s["noise_var"], link.rg, link.mod))
            else:
                r[f"ber_10dB_{tag}"] = ber(-out[:, :, link.rg.data_mask].transpose(0, 2, 1))
        for t, _ in variants[1:]:
            if kind == "est":
                r[f"mse_drop_db_{t}"] = r[f"mse_db_10dB_{t}"] - r["mse_db_10dB_fp32"]
            r[f"ber_ratio_{t}_over_fp32"] = r[f"ber_10dB_{t}"] / r["ber_10dB_fp32"]
            r[f"speedup_{t}"] = r["fp32_ms"] / r[f"{t}_ms"]
        rows[name] = r
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    out = {"cpu": platform.processor(), "threads": os.cpu_count(), "ort_version": ort.__version__,
           "snr_db": SNR_EVAL, "n_eval_slots": n_eval, "zf_maxlog_detect_ms": detect_ms, "rows": rows}
    with open("results/p8.json", "w") as f:
        json.dump(out, f, indent=2)
    for k, v in rows.items():
        if k in ("LS", "LMMSE (cached W)", "LMMSE (W per slot)"):
            print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})

    # --- Pareto plot ----------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    pts_mse = [("LS", rows["LS"]["fp32_ms"], rows["LS"]["mse_db_10dB"], "#d62728"),
               ("LMMSE (cached W)", rows["LMMSE (cached W)"]["fp32_ms"], rows["LMMSE (cached W)"]["mse_db_10dB"], "#1f77b4"),
               ("LMMSE (W per slot)", rows["LMMSE (W per slot)"]["fp32_ms"], rows["LMMSE (W per slot)"]["mse_db_10dB"], "#1f77b4")]
    for n, col in (("CNN", "#2ca02c"), ("Transformer", "#9467bd")):
        pts_mse += [(f"{n} FP32", rows[n]["fp32_ms"], rows[n]["mse_db_10dB_fp32"], col),
                    (f"{n} INT8", rows[n]["int8_ms"], rows[n]["mse_db_10dB_int8"], col)]
    pts_mse.append(("Transformer INT8 (dynamic)", rows["Transformer"]["int8dyn_ms"],
                    rows["Transformer"]["mse_db_10dB_int8dyn"], "#9467bd"))
    for n, x_, y_, col in pts_mse:
        ax[0].scatter(x_, y_, color=col, marker="s" if "INT8" in n else "o", s=40)
        ax[0].annotate(n, (x_, y_), textcoords="offset points", xytext=(5, -11) if "INT8" in n else (5, 4), fontsize=8)
    ax[0].set(xscale="log", xlabel="Latency per slot (ms, CPU, batch 1)", ylabel="MSE at 10 dB (dB)",
              title="Channel estimators: accuracy vs latency")
    pts_ber = [("LS chain", rows["LS"]["fp32_ms"] + detect_ms, rows["LS"]["ber_10dB"], "#d62728"),
               ("LMMSE chain (cached W)", rows["LMMSE (cached W)"]["fp32_ms"] + detect_ms, rows["LMMSE (cached W)"]["ber_10dB"], "#1f77b4"),
               ("CNN chain FP32", rows["CNN"]["fp32_ms"] + detect_ms, rows["CNN"]["ber_10dB_fp32"], "#2ca02c"),
               ("CNN chain INT8", rows["CNN"]["int8_ms"] + detect_ms, rows["CNN"]["ber_10dB_int8"], "#2ca02c"),
               ("Neural RX FP32", rows["NeuralRX"]["fp32_ms"], rows["NeuralRX"]["ber_10dB_fp32"], "#ff7f0e"),
               ("Neural RX INT8", rows["NeuralRX"]["int8_ms"], rows["NeuralRX"]["ber_10dB_int8"], "#ff7f0e")]
    for n, x_, y_, col in pts_ber:
        ax[1].scatter(x_, y_, color=col, marker="s" if "INT8" in n else "o", s=40)
        ax[1].annotate(n, (x_, y_), textcoords="offset points", xytext=(5, -11) if "INT8" in n else (5, 4), fontsize=8)
    ax[1].set(xscale="log", yscale="log", xlabel="Latency per slot (ms, CPU, batch 1)", ylabel="Uncoded BER at 10 dB",
              title="Full receivers: BER vs latency")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.suptitle("Lower-left is better.  Circles: FP32, squares: INT8 (ONNX Runtime static QDQ, "
                 "or dynamic weight-only where marked)", fontsize=9)
    fig.tight_layout()
    fig.savefig("plots/p8_accuracy_vs_latency.png", dpi=150)
    return out


if __name__ == "__main__":
    main()
