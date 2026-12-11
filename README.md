# Neural OFDM Receiver

Deep-learning channel estimation for OFDM, benchmarked against LS and LMMSE, with pilot-reduction
and channel-mismatch studies. Motivation: the 3GPP Rel-18/19 AI/ML-for-air-interface work
(5G-Advanced/6G) asks whether learned receiver blocks beat model-based ones, and when they fail.

**Status:** Phases 1–5 complete (OFDM link, classical baselines, CNN estimator, pilot reduction,
mismatch robustness, neural receiver with direct LLR output). Phases 6–10 (Transformer,
saliency, INT8/ONNX, few-shot adaptation, demo notebook) are planned. Every number below comes from
`results/*.json`, produced by the commands in [How to run](#how-to-run).

## System model

| Parameter | Value |
|---|---|
| FFT / active subcarriers | 128 / 72 (contiguous, centred) |
| OFDM symbols per slot / CP | 14 / 16 samples |
| Modulation | Gray QPSK (16-QAM supported), unit power |
| Dense pilots | every 6th subcarrier, symbols 2 and 11 (2.38 % overhead) |
| Sparse pilots | every 12th subcarrier, symbols 2 and 11 (1.19 % overhead) |
| Training channel | 6 taps at 0–10 samples, exponential PDP, RMS delay spread 3.0 samples |
| Mismatch "long" | 10 taps at 0–24 samples, RMS 6.0 samples; 3 taps exceed the CP, so ~6 % of the energy causes ISI (noiseless SIR 23.9 dB) |
| Mismatch "short" | 3 taps at 0–4 samples, RMS 1.0 sample |
| Fading | Block Rayleigh (static over a slot, no Doppler) |
| SNR | Es/N0 per RE; train U[0, 30] dB, test 0:2:30 dB, 2,000 slots per point |

The chain is simulated in the time domain: bits → QAM → resource grid → IFFT → CP → tapped-delay-line
channel → AWGN → CP removal → FFT. A symbol from the previous slot is prepended, so ISI also hits
symbol 0 when taps exceed the CP.

## Methods

- **LS:** pilot LS, then linear interpolation in frequency and then in time (constant extrapolation at the edges).
- **LMMSE:** `H = R_hp (R_pp + σ² I)^-1 H_ls,p`, with correlations computed from an *assumed* PDP.
  "Genie" assumes the true PDP; "mismatch" assumes the training PDP.
- **CNN:** six 3×3 conv layers (64 channels, BatchNorm, ReLU) with a global residual (`Ĥ = H_ls + f(·)`).
  Input `(B, 3, 72, 14)` = [LS re, LS im, SNR map]; 151k parameters; NMSE loss, Adam 1e-3 with cosine
  decay, 30 epochs, batch 128. A fresh 20k-slot training set is simulated every epoch.
  Training takes about 12 min on a GTX 1650.
- **Detection:** ZF equalisation followed by a max-log LLR demapper that uses the post-equalisation noise variance per RE.

## Results

### Phase 1: classical baselines ([plot](plots/p1_ber_classical.png))
- Perfect-CSI BER at 10 dB is 0.0444 versus 0.0436 from theory (2.0 % error), which validates the link.
- LMMSE beats LS at every SNR, by 5.2 dB at 0 dB and 23.3 dB at 30 dB.
- LS MSE stops improving at about −12.5 dB: linear interpolation can't track a 3-sample delay spread
  with a pilot every 6 subcarriers, so LS BER floors at about 2.3e-2.

![p1](plots/p1_ber_classical.png)

### Phase 2: CNN estimator, dense pilots ([MSE](plots/p2_mse_vs_snr.png), [BER](plots/p2_ber_vs_snr.png))

| SNR | LS MSE | CNN MSE | LMMSE (genie) MSE | LS BER | CNN BER | LMMSE BER | Perfect BER |
|---|---|---|---|---|---|---|---|
| 0 dB | −2.2 dB | −6.1 dB | −7.4 dB | 2.92e-1 | 2.60e-1 | 2.47e-1 | 2.12e-1 |
| 10 dB | −9.7 dB | −13.8 dB | −16.2 dB | 8.65e-2 | 6.16e-2 | 5.45e-2 | 4.43e-2 |
| 20 dB | −12.3 dB | −21.5 dB | −26.0 dB | 2.91e-2 | 7.73e-3 | 5.67e-3 | 4.57e-3 |
| 30 dB | −12.6 dB | −24.7 dB | −36.0 dB | 2.34e-2 | 2.01e-3 | 6.10e-4 | 4.89e-4 |

- The CNN beats LS at every SNR (by 3.9–12.2 dB of MSE) and removes the LS error floor.
- LMMSE with the true statistics stays best everywhere. The CNN closes 75 % (0 dB), 63 % (10 dB) and 67 % (20 dB) of the LS→LMMSE gap
  (in dB), but only 52 % at 30 dB, where it saturates near −25 dB.

<p><img src="plots/p2_mse_vs_snr.png" width="49%"> <img src="plots/p2_ber_vs_snr.png" width="49%"></p>

### Phase 3: pilot reduction ([plot](plots/p3_pilot_reduction.png))

| Method | Pilot overhead | MSE at 10 dB | BER at 16 dB* | Throughput at 20 dB** (bits/slot) |
|---|---|---|---|---|
| LS-dense | 2.38 % | −9.6 dB | 4.02e-2 | 94 |
| LMMSE-dense | 2.38 % | −16.2 dB | 1.51e-2 | 1044 |
| CNN-dense | 2.38 % | −13.8 dB | 1.82e-2 | 831 |
| LS-sparse | 1.19 % | −4.0 dB | 1.52e-1 | ≈0 |
| LMMSE-sparse | 1.19 % | −11.9 dB | 2.24e-2 | 861 |
| CNN-sparse | 1.19 % | −8.2 dB | 6.71e-2 | 7 |

\* 15 dB is not on the 2 dB test grid, so 16 dB is shown.
\** Effective throughput = `(1 − BLER_proxy) × data_REs × 2`, where `BLER_proxy = 1 − (1 − BER)^100`
(an uncoded 100-bit block). Uncoded BER makes this proxy harsh; treat it as a relative ranking only.

**Finding (negative):** CNN-sparse does **not** match LS-dense. It matches LS-dense MSE only at
0–4 dB and LS-dense BER only at 0 dB, and its throughput is lower at every SNR from 4 dB up.
Halving the pilots frees only 1.2 % of the REs, so the best possible throughput gain is about +1.2 %.
LMMSE-sparse *does* beat LS-dense (−11.9 vs −9.6 dB at 10 dB), so the sparse pilots carry enough
information; this CNN fails to use it. The likely cause is the receptive field: six 3×3 layers see
13 subcarriers, about one pilot gap at 12-subcarrier spacing, whereas LMMSE combines all pilots.
Dilated convolutions (planned for the neural receiver) are the natural fix.

![p3](plots/p3_pilot_reduction.png)

### Phase 4: mismatch robustness ([plot](plots/p4_mismatch.png))

Every estimator was trained or designed for the training PDP (RMS 3 samples). Mean MSE gap to genie LMMSE on the same channel, across 0–30 dB:

| Method | Long PDP (RMS 6 + ISI) | Short PDP (RMS 1) |
|---|---|---|
| LS | 9.0 dB | 7.9 dB |
| LMMSE, mismatched R_hh | 8.7 dB | 2.9 dB |
| CNN (trained on the training PDP) | **6.3 dB** | 6.8 dB |

| Long PDP | MSE 10 dB | MSE 20 dB | BER 10 dB | BER 20 dB | BER 30 dB |
|---|---|---|---|---|---|
| LS | −4.4 dB | −5.0 dB | 1.75e-1 | 1.36e-1 | 1.30e-1 |
| LMMSE-mismatch | −4.5 dB | −4.7 dB | 1.76e-1 | 1.46e-1 | 1.43e-1 |
| CNN | −6.9 dB | −7.7 dB | 1.23e-1 | 7.78e-2 | 7.24e-2 |
| LMMSE-genie | −11.0 dB | −15.8 dB | 7.75e-2 | 1.94e-2 | 8.38e-3 |
| Perfect CSI | — | — | 4.56e-2 | 6.91e-3 | 2.43e-3 |

**Finding:** the result is mixed. The CNN partly generalises, and it partly memorised the training PDP.
- **Longer delay spread with ISI:** the CNN beats mismatched LMMSE at every SNR, with 3.0 dB lower MSE
  and 47 % lower BER at 20 dB. Mismatched LMMSE assumes a narrower delay profile than the real one, so
  its frequency filter is too narrow; it ends up no better than LS. The CNN degrades more gracefully,
  but it stays 6.3 dB behind genie LMMSE.
- **Shorter delay spread:** the CNN loses to mismatched LMMSE at every SNR (gap 6.8 dB vs 2.9 dB) and is
  slightly worse than LS at 30 dB (−26.4 vs −27.1 dB). An LMMSE filter that assumes too *long* a delay
  spread is still a valid, slightly wider smoother, so it degrades little. The CNN does not exploit the
  easier channel; its MSE barely changes from the training channel (−0.6 dB on average), so it
  learned a filter tuned to the training PDP rather than adapting to the channel.

![p4](plots/p4_mismatch.png)

### Phase 5: neural receiver with direct LLR output ([BER](plots/p5_neural_rx_ber.png), [calibration](plots/p5_llr_calibration.png), [mismatch](plots/p5_mismatch.png))

A dilated ResNet (4 pre-activation residual blocks, 64 channels, dilations 1/2/4/1, 37-subcarrier
receptive field, 301k parameters) maps `[Y re, Y im, pilot mask, pilot re, pilot im, SNR]` straight
to per-RE bit logits (LLR = −logit), masked at pilot REs. Loss: BCE-with-logits on data REs. Each training
batch is freshly simulated (20k slots per epoch, 30 epochs, 13 min on a GTX 1650).

| Channel | Metric | LS chain | LMMSE chain (genie) | LMMSE chain (mismatch) | CNN chain | **Neural RX** |
|---|---|---|---|---|---|---|
| Training PDP | SNR for BER 1e-2 | not reached | 17.7 dB | — | 18.9 dB | 18.3 dB |
| Training PDP | LLR calibration error (ECE) | 0.0387 | 0.0070 | — | 0.0100 | **0.0009** |
| Long PDP (RMS 6 + ISI) | BER at 20 dB | 1.35e-1 | 1.87e-2 | 1.46e-1 | 7.75e-2 | 7.84e-2 |
| Long PDP | SNR for BER 1e-1 | not reached | 8.1 dB | not reached | 12.8 dB | 13.2 dB |
| Long PDP | ECE | 0.127 | 0.021 | 0.121 | 0.068 | 0.056 |
| Short PDP (RMS 1) | SNR for BER 1e-2 | 19.0 dB | 17.5 dB | 17.9 dB | 18.6 dB | 18.4 dB |

**Findings:**
- **Matched channel:** the neural receiver beats the CNN-estimator chain at every SNR (0.6 dB at BER 1e-2)
  but stays 0.6 dB behind genie LMMSE at 1e-2, and its BER is 3.2× LMMSE's at 30 dB (it saturates, like the CNN).
- **LLR calibration:** the neural receiver's LLRs are about 8× better calibrated than the LMMSE + ZF + max-log
  chain (ECE 0.0009 vs 0.0070). Max-log with ZF noise scaling is overconfident; the BCE-trained receiver
  learns well-calibrated soft outputs, which is what an LDPC decoder needs.
- **Mismatch, long PDP + ISI:** BER is 0.71×, 0.54× and 0.50× that of the mismatched LMMSE chain at 10, 20 and 30 dB.
  Mismatched LMMSE never reaches BER 0.1; the neural receiver reaches it at 13.2 dB. It performs about the same as the CNN chain here, and is still well
  behind genie LMMSE.
- **Mismatch, short PDP:** the neural receiver loses to mismatched LMMSE (0.4 dB at 1e-2, 1.8× BER at 30 dB),
  but beats the CNN chain. The same one-sided robustness as in Phase 4.

<p><img src="plots/p5_neural_rx_ber.png" width="42%"> <img src="plots/p5_llr_calibration.png" width="57%"></p>

![p5 mismatch](plots/p5_mismatch.png)

## Key findings
1. LMMSE with genie statistics is the best estimator throughout. The CNN closes 52–75 % of the
   LS→LMMSE gap (in dB) on the matched channel, with no knowledge of the channel statistics.
2. Under a harder, unseen channel (twice the delay spread plus ISI), the CNN beats LMMSE with
   mismatched statistics: 3 dB lower MSE and about half the BER.
3. Under an easier, unseen channel, the CNN does not adapt and mismatched LMMSE wins. Its robustness is one-sided.
4. The neural receiver (direct LLRs) beats the CNN chain and produces about 8× better-calibrated LLRs
   than LMMSE + max-log, but does not beat genie LMMSE on BER.
5. Pilot reduction with this CNN failed. A small receptive field is the likely cause, and the overhead saving
   (1.2 % of REs) is small in this numerology anyway.

## Limitations
Block fading (no Doppler), SISO, uncoded BER with a crude BLER proxy (no LDPC), integer-sample
tap delays, a single training PDP, and no hyperparameter search.

## How to run
```bash
pip install -r requirements.txt
python -m pytest -q                                   # link sanity tests
python evaluate.py --phase 1                          # classical baselines
python train.py --model cnn --pilots dense --epochs 30
python train.py --model cnn --pilots sparse --epochs 30
python train.py --model neuralrx --pilots dense --epochs 30
python evaluate.py --phase 2 && python evaluate.py --phase 3 && python evaluate.py --phase 4 && python evaluate.py --phase 5
```
All parameters are in `config.py`. Seeds are fixed (`CFG.seed`, `TrainConfig.seed`, and per-epoch data seeds),
the device is detected automatically (CUDA or CPU), results go to `results/*.json` and plots to `plots/*.png`.

## Repository layout
```
config.py            system, channel and training parameters
ofdm/                modulation, resource grid, channel, transceiver, classical estimators
models/              CNN estimator, neural receiver
data.py, train.py    dataset simulation and training
evaluate.py          MSE/BER sweeps for each phase
tests/test_ofdm.py   sanity tests (CP/ISI, Gray mapping, BER = 0, LMMSE < LS)
```

## Future work
Neural receiver with sparse pilots, Transformer estimator, saliency
analysis, INT8/ONNX latency, few-shot adaptation, Sionna CDL/TDL with LDPC BLER, MIMO, Doppler,
and CsiNet-style CSI feedback.
