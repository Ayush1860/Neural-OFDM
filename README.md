# Neural OFDM Receiver

Deep-learning channel estimation for OFDM, benchmarked against LS and LMMSE, with pilot-reduction
and channel-mismatch studies. Motivation: the 3GPP Rel-18/19 AI/ML-for-air-interface work
(5G-Advanced/6G) asks whether learned receiver blocks beat model-based ones, and when they fail.

**Status:** all ten phases are complete: OFDM link and classical baselines, CNN estimator, pilot reduction,
mismatch robustness, neural receiver with direct LLR output, Transformer estimator, saliency,
ONNX/INT8 deployment benchmark, few-shot adaptation, and a [demo notebook](notebooks/demo.ipynb).
Every number below comes from `results/*.json`, produced by the commands in [How to run](#how-to-run).
Negative results are reported as they came out.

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
| Transformer-dense | 2.38 % | −16.0 dB | 1.53e-2 | 1023 |
| LS-sparse | 1.19 % | −4.0 dB | 1.52e-1 | ≈0 |
| LMMSE-sparse | 1.19 % | −11.9 dB | 2.24e-2 | 861 |
| CNN-sparse | 1.19 % | −8.2 dB | 6.71e-2 | 7 |
| **Transformer-sparse** | 1.19 % | **−11.8 dB** | **2.29e-2** | **822** |

\* 15 dB is not on the 2 dB test grid, so 16 dB is shown.
\** Effective throughput = `(1 − BLER_proxy) × data_REs × 2`, where `BLER_proxy = 1 − (1 − BER)^100`
(an uncoded 100-bit block). Uncoded BER makes this proxy harsh; treat it as a relative ranking only.

**Findings:**
- **The CNN fails at sparse pilots.** CNN-sparse matches LS-dense MSE only at 0–4 dB and LS-dense BER only at 0 dB,
  and its throughput is lower at every SNR from 4 dB up. Yet LMMSE-sparse beats LS-dense (−11.9 vs −9.6 dB at 10 dB),
  so the sparse pilots carry enough information; the CNN fails to use it. The likely cause is the receptive
  field: six 3×3 layers see 13 subcarriers, about one pilot gap at 12-subcarrier spacing.
- **The Transformer succeeds at sparse pilots** (a follow-up run testing that receptive-field explanation).
  With 50 % fewer pilots it beats LS-dense at **every SNR from 0 to 30 dB**, with 1.5–14.3 dB lower MSE
  (2.1 dB at 10 dB) and 0.07–0.94× the BER (0.29× at 20 dB). It is within 0.1–0.3 dB of LMMSE-sparse up to 16 dB
  (3.9 dB behind at 30 dB) without knowing the channel statistics, and beats the dense-pilot CNN from 24 dB up.
  Attention covers all 72 subcarriers, so every pilot is reachable; this supports the receptive-field explanation.
- **Halving the pilots does not raise throughput for the same estimator in this setup.** Transformer-sparse
  loses 2.4–5.0 dB of MSE against Transformer-dense, and its proxy throughput is 6–20 % lower from 20 to 30 dB. Freeing pilots gives
  at most +1.2 % more data REs here (24 → 12 pilots out of 1,008 REs), too little to offset the estimation loss.
  The large "gains" over LS-dense (+244 % to +900 % from 8 dB up) come from a better estimator, not from the freed
  REs, so they are not a fair pilot-reduction number.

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

### Phase 6: Transformer estimator ([comparison](plots/p6_cnn_vs_transformer.png), [attention](plots/p6_attention.png))

REs are grouped into 6×2 patches (84 tokens). Each patch holds the per-RE features [LS re, LS im, pilot flag, SNR]
and gets a learned 2D position embedding (subcarrier patch + symbol patch). The model has 4 pre-norm encoder
layers (d_model 64, 4 heads, FF 128) and a per-RE correction head added to LS. Loss, optimiser, data and
30 epochs are the same as for the CNN (7 min on a GTX 1650).

| | CNN | **Transformer** | LMMSE (genie) |
|---|---|---|---|
| Parameters | 151 k | 140 k | — |
| FLOPs per slot | 303 M | **30 M** | 0.19 M (cached W) |
| CPU latency, PyTorch, batch 1 | 2.93 ms | 2.37 ms | 0.14 ms |
| MSE at 0 / 10 / 20 / 30 dB | −6.0 / −13.8 / −21.5 / −24.7 dB | **−7.2 / −16.0 / −25.3 / −31.9 dB** | −7.3 / −16.2 / −26.0 / −36.0 dB |
| BER at 10 / 20 / 30 dB | 6.11e-2 / 8.30e-3 / 2.16e-3 | 5.41e-2 / 6.22e-3 / 7.50e-4 | 5.38e-2 / 6.03e-3 / 6.00e-4 |

**Findings:**
- The Transformer beats the CNN at every SNR (by 1.2 dB at 0 dB, 2.2 dB at 10 dB, 3.8 dB at 20 dB and 7.2 dB at 30 dB),
  with 10× fewer FLOPs and slightly fewer parameters. It is within 0.2 dB of genie LMMSE at 0–10 dB and 0.7 dB at
  20 dB, without knowing the channel statistics. Genie LMMSE still wins at every SNR, by 4.2 dB at 30 dB.
- **Attention:** the first layer is local in frequency (±1 patch) and focuses on the patch holding the pilot
  symbol: 38 % of the query token's attention lands on pilot tokens, against a 29 % uniform share. Layers 2–4 are
  flat along time but spread across the whole band in frequency. That matches block fading (the channel is constant
  over the slot, so only frequency needs combining) and amounts to global frequency smoothing, which is what LMMSE does.
  Averaged over all query tokens, attention to pilot tokens is only slightly above uniform
  (33 % in layer 1, about 29 % after). The model does **not** simply attend to pilots: every token already
  carries the interpolated LS estimate.
- A plausible reason for the gap over the CNN is the receptive field. The CNN sees 13 subcarriers, while attention
  covers all 72 from the first layer.

<p><img src="plots/p6_cnn_vs_transformer.png" width="100%"></p>

![p6 attention](plots/p6_attention.png)

### Phase 7: explainability, gradient saliency ([plot](plots/p7_saliency.png))

|∂ output(RE 36, symbol 6) / ∂ input| was averaged over 256 slots per SNR. For the CNN the input is the
LS grid; for the neural receiver it is the received grid Y. "Freq spread" is the saliency-weighted RMS distance in
subcarriers from the output RE.

| Model | Freq spread at 0 / 10 / 25 dB | Saliency beyond ±3 subcarriers at 0 / 10 / 25 dB |
|---|---|---|
| CNN | 2.7 / 2.8 / 2.7 SC | 21 % / 22 % / 20 % |
| Neural RX | 5.3 / 4.6 / 4.3 SC | 40 % / 31 % / 27 % |

**Finding:** the hypothesis that the model uses a wider context at low SNR, as LMMSE does, is **confirmed for the
neural receiver** and **refuted for the CNN**. The neural receiver's frequency context shrinks monotonically with
SNR (by 22 % from 0 to 25 dB), and its share of saliency far from the target falls from 40 % to 27 %. Its saliency
concentrates on the nearest pilot REs, visible as bright spots on symbols 2 and 11. The CNN applies essentially the same
filter at every SNR (spread 2.7–2.8 subcarriers, within its ±6-subcarrier receptive field). It appears to make little use
of the SNR input, which fits its high-SNR saturation in Phase 2: an SNR-adaptive filter should narrow as noise drops.

![p7](plots/p7_saliency.png)

### Phase 8: deployment-aware benchmark ([plot](plots/p8_accuracy_vs_latency.png))

Models were exported to ONNX (opset 17) and quantised to INT8 with ONNX Runtime static QDQ quantisation
(per-channel weights, 128 calibration slots). For the Transformer, dynamic weight-only INT8 was also run,
the standard recipe for attention models. Latency is batch 1 on CPU (Intel Core, ONNX Runtime 1.29,
**1 intra-op thread**), reported as the median of 5 alternating rounds of 200 runs. Accuracy is at 10 dB on 1,000 slots.

| Method | Params | FLOPs / slot | FP32 latency | INT8 latency | MSE at 10 dB (FP32 → INT8) | BER at 10 dB (FP32 → INT8) |
|---|---|---|---|---|---|---|
| LS | — | 0.03 M | 0.02 ms | — | −9.57 dB | 8.93e-2 |
| LMMSE, cached W | — | 0.19 M | 0.14 ms | — | −16.14 dB | 5.62e-2 |
| LMMSE, W recomputed per slot | — | 4.9 M | 1.14 ms | — | −16.14 dB | 5.62e-2 |
| CNN | 151 k | 303 M | 2.89 ms | **1.84 ms (1.57×)** | −13.76 → −13.73 dB | 6.34e-2 → 6.35e-2 |
| Transformer, static INT8 | 140 k | 30 M | 1.30 ms | 2.81 ms (0.46×) | −15.95 → **−10.01 dB** | 5.65e-2 → 7.60e-2 |
| Transformer, dynamic INT8 | 140 k | 30 M | 1.30 ms | 1.26 ms (1.03×) | −15.95 → −15.83 dB | 5.65e-2 → 5.67e-2 |
| Neural RX (incl. equalisation and demapping) | 301 k | 604 M | 5.87 ms | **4.20 ms (1.40×)** | — | 5.81e-2 → 5.84e-2 |

ZF + max-log detection adds 0.12 ms per slot to every classical and CNN chain. LMMSE FLOPs count complex
arithmetic as 8 real FLOPs per complex MAC; the per-slot variant includes the 24×24 solve for all 1,008 REs.

**Findings:**
- **INT8 is essentially free in accuracy for the convolutional models:** CNN +0.03 dB MSE, neural receiver BER
  ×1.005. It gives 1.57× and 1.40× speed-ups; the round-to-round latency ranges of FP32 and INT8 do not overlap.
- **Static INT8 breaks the Transformer:** 5.9 dB MSE loss and 2.2× slower, because quantise/dequantise
  around LayerNorm, softmax and the attention matmuls adds overhead and error. Dynamic weight-only INT8 keeps accuracy
  (−0.12 dB) but gives no measurable speed-up at this size.
- **Complexity:** LMMSE with cached weights needs 1,600× fewer FLOPs than the CNN and 155× fewer than the
  Transformer, for better MSE (when its statistics are right). Even recomputing W every slot costs 4.9 MFLOPs, 6× less
  than the Transformer.
- **Latency budget:** a 15 kHz-SCS slot lasts 1 ms. On one laptop CPU core, only LS and LMMSE fit. The Transformer
  (1.3 ms) comes closest; the CNN (1.8 ms INT8) and neural receiver (4.2 ms INT8) need an accelerator or batching
  across slots. Measured latencies varied by up to about 2× between runs before pinning to one thread.

![p8](plots/p8_accuracy_vs_latency.png)

### Phase 9: few-shot adaptation ([plot](plots/p9_fewshot.png))

The CNN pre-trained on the training PDP was fine-tuned on N slots from each mismatched PDP: one fixed set
reused for 5 epochs, Adam 1e-3 with cosine decay, batch 128, last epoch kept (no checkpoint selection on target data).
MSE was averaged over 0–30 dB (1,000 slots per SNR).

| Target | N = 0 | N = 100 | N = 500 | N = 2000 | LMMSE-mismatch | LMMSE-genie |
|---|---|---|---|---|---|---|
| Long PDP (RMS 6 + ISI) | −6.86 dB | −7.39 dB | −7.87 dB | −8.18 dB | −4.42 dB | −13.11 dB |
| Short PDP (RMS 1) | −17.50 dB | **−14.75 dB** | −17.96 dB | −19.07 dB | −21.42 dB | −24.31 dB |

Share of the gap between the pretrained CNN and genie LMMSE closed by fine-tuning: long 8 % / 16 % / 21 %, short
−40 % / 7 % / 23 % (N = 100 / 500 / 2000).

**Findings:**
- Recovery is real but modest: 2,000 slots (80 gradient steps) recover 1.3 dB (long) and 1.6 dB (short), about 21–23 %
  of the gap to genie LMMSE. On the short channel the CNN still trails LMMSE with mismatched statistics by 2.4 dB.
- **100 slots made the short-channel model worse** (−2.7 dB): 5 Adam steps at lr 1e-3 on a single batch of
  100 overshoot, and BatchNorm statistics re-estimated on that batch probably add to it. A smaller learning rate or
  frozen BatchNorm would likely fix this, but was not tried.
- On the long channel the curve is still rising at N = 2000, so more data or steps would help. The CNN's 13-subcarrier
  receptive field may cap how far it can adapt to a channel twice as frequency-selective.

![p9](plots/p9_fewshot.png)

## Key findings
1. **Genie LMMSE remains the best estimator throughout.** On the matched channel, the Transformer closes nearly
   all of the LS→LMMSE gap at 0–20 dB (within 0.2–0.7 dB) with 10× fewer FLOPs than the CNN; the CNN closes 52–75 %.
2. **Robustness is one-sided.** Under a harder, unseen channel (twice the delay spread plus ISI), the CNN and neural
   receiver halve BER versus LMMSE with mismatched statistics. Under an easier one, mismatched LMMSE wins.
3. **The neural receiver produces about 8× better-calibrated LLRs** than LMMSE + ZF + max-log (ECE 0.0009 vs 0.0070), and
   its saliency widens at low SNR, as LMMSE's would. It still does not beat genie LMMSE on BER.
4. **Receptive field matters.** The CNN (13 subcarriers) fails at sparse pilots, saturates at high SNR, uses the same
   context at every SNR, and adapts slowly. The global-attention Transformer saturates far less (−31.9 vs −24.7 dB
   at 30 dB), though it is still 4.2 dB behind genie LMMSE there.
5. **Deployment:** INT8 is close to lossless for the CNNs (1.4–1.6× faster). Static INT8 breaks the Transformer.
   On one CPU core, only LS and LMMSE fit a 1 ms slot.
6. **Pilot reduction:** with 50 % fewer pilots, the Transformer beats full-pilot LS at every SNR (2.1 dB lower MSE
   at 10 dB) and is near LMMSE-sparse; the CNN fails. Throughput does not rise against the same estimator with
   dense pilots, because the freed overhead (1.2 % of REs) is too small in this numerology.

## Limitations
Block fading (no Doppler), SISO, uncoded BER with a crude BLER proxy (no LDPC), integer-sample tap delays,
a single training PDP, no hyperparameter search, one training seed per model (no error bars), and latency
measured on a single laptop CPU.

## How to run
```bash
pip install -r requirements.txt
python -m pytest -q                                   # link sanity tests
python evaluate.py --phase 1                          # classical baselines
python train.py --model cnn --pilots dense --epochs 30
python train.py --model cnn --pilots sparse --epochs 30
python train.py --model neuralrx --pilots dense --epochs 30
python train.py --model transformer --pilots dense --epochs 30
python train.py --model transformer --pilots sparse --epochs 30
python evaluate.py --phase 2 && python evaluate.py --phase 3 && python evaluate.py --phase 4
python evaluate.py --phase 5 && python evaluate.py --phase 6
python -m analysis.saliency                           # phase 7
python -m analysis.quantize                           # phase 8 (ONNX + INT8 + latency)
python evaluate.py --phase 9 --n-slots 1000           # few-shot fine-tuning + evaluation
```
All parameters are in `config.py`. Seeds are fixed (`CFG.seed`, `TrainConfig.seed`, and per-epoch data seeds),
the device is detected automatically (CUDA or CPU), results go to `results/*.json` and plots to `plots/*.png`.
Each full training run takes 7–13 min on a GTX 1650. The [demo notebook](notebooks/demo.ipynb) runs a small
configuration end to end in about 1.5 min on a laptop CPU.

## Repository layout
```
config.py            system, channel and training parameters
ofdm/                modulation, resource grid, channel, transceiver, classical estimators
models/              CNN estimator, Transformer estimator, neural receiver
data.py, train.py    dataset simulation and training
evaluate.py          MSE/BER sweeps for each phase
analysis/            saliency (phase 7), ONNX/INT8 benchmark (phase 8), FLOPs/latency helpers
notebooks/demo.ipynb end-to-end walkthrough
tests/test_ofdm.py   sanity tests (CP/ISI, Gray mapping, BER = 0, LMMSE < LS)
```

## Future work
Pilot reduction in a higher-overhead numerology (DMRS-heavy or MIMO, where freed REs matter), SNR-adaptive
fine-tuning (smaller learning rate, frozen BatchNorm), Sionna CDL/TDL channels with LDPC BLER, MIMO, Doppler, and
CsiNet-style CSI feedback.
