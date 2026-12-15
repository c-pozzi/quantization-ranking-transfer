# Findings

Running record of what the results mean. Numbers come from
`results/summary.csv` (regenerate with `python analysis/collect_results.py`);
status and to-dos are tracked separately.

Model: Llama-3.2-1B. Formats: RTN INT8 (per-channel, W8A16), AWQ W4 (group 128,
W4A16), FP8 block (128×128 weight blocks, dynamic per-group FP8 activations),
BF16 reference, RTN W4 (group 128) as the AWQ control.

## Headline findings (as of 2026-11-02)

1. **On the GPU, the 8-bit formats are near-lossless and AWQ W4 is the fastest.**
   RTN INT8 and FP8 stay within 0.6% of BF16 perplexity; AWQ W4 loses 18%
   perplexity and 3.5 ARC-Easy points but halves single-request latency.
2. **The GPU accuracy ranking does not transfer to PCM.** RTN INT8 beats AWQ W4
   digitally (12.50 vs 15.01 token ppl), but under PCM drift AWQ W4 degrades far
   less: 26.5 vs 47.3 after 1 day, 46.7 vs 229 after 1 year.
3. **Under the charge-domain proxy, the ADC decides.** At 8 and 10 ADC bits the
   GPU ranking holds; at 6 bits it flips in favor of AWQ W4.
4. **The 8-bit formats behave like BF16 under analog noise.** RTN INT8 tracks
   BF16 within seed noise in every analog setup; FP8 block does the same and is
   slightly worse at a 6-bit ADC (35.1 vs 33.8). Only AWQ W4 is robust.
5. **Cause of AWQ's robustness is not established, but it is not the weight
   distribution.** All formats use the conductance range alike and have nearly
   the same weight-domain PCM error (AWQ W4 only 2.5% lower). The leading
   candidate is AWQ's channel scaling acting on activation-weighted error; the
   RTN W4 control in Track B decides it (not yet run).

## Track A: GPU (L4, vLLM 0.31)

| | Wiki word ppl ↓ | ARC-Easy ↑ | Weights GiB | TPOT bs1 ms | TPOT bs32 ms | TTFT bs1 ms | Output tok/s (256 req) |
|---|---|---|---|---|---|---|---|
| BF16 | 12.89 | 66.5% | 2.32 | 10.32 | 13.96 | 15.7 | 3118 |
| RTN INT8 | 12.92 | 66.5% | 1.41 | 6.62 | 9.85 | 11.6 | 3004 |
| AWQ W4 | 15.19 | 63.0% | 0.98 | 4.82 | 8.17 | 10.9 | 3160 |
| FP8 block | 12.97 | 66.4% | 1.43 | 6.64 | 9.91 | 11.9 | 2985 |
| RTN W4 (control) | 16.22 | 61.4% | 0.98 | 4.78 | 8.13 | 11.0 | 3224 |

Source: `results/gpu/<ckpt>/`, commit `3ec49ca`.

- **Decode is memory-bound at batch 1**: halving weight bytes (BF16 → INT8)
  cuts TPOT 36%; quartering them (W4) cuts it 53%.
- **At 256 concurrent requests the GPU is compute-bound**: weight-only formats
  must dequantize before the multiply, so INT8 and FP8 lose 3–4% throughput vs
  BF16; W4 roughly breaks even.
- **AWQ works**: vs plain RTN W4 it recovers ~30% of the perplexity gap
  (16.22 → 15.19) and +1.6 ARC-Easy points. The remaining 4-bit loss is
  intrinsic to a 1B model.

Caveats:
- FP8 block ran through `MarlinFP8ScaledMMLinearKernel` (weight-only):
  block-scaled FP8 GEMMs need Hopper, so activations were not quantized on the
  L4. The FP8 row measures FP8 weights, not W8A8 compute.
- Single run per format for systems metrics; no repeat-run variance yet.

## Track B: simulator mapping validation

Source: `results/aihwkit/mapping_validation.json` (6 real layers, stand-in
quantizers, 1 noise seed), commit `3ec49ca`.

- **The mapping is mechanically exact**: ideal tiles store each format's weights
  exactly and match digital outputs (per layer ~3e-7; full model identical ppl).
- **Tile scaling is per output row**, so AWQ's group scales and FP8's block
  scales are not represented: a W4/FP8 group uses a median 71% of its row's
  conductance range (10th percentile 54%).
- **PCM programming noise is far larger than any format's grid step**: it moves
  83% of INT8 weights and 74% of FP8 weights to a different grid level, but only
  4% of W4 weights. Output error is ~5% for every format.
- **ADC error dominates at ≤8 bits**: an 8-bit ADC adds ~3% output error, more
  than INT8 (0.6%) or FP8 (1.4%) quantization error.

## Track B: perplexity under analog execution

WikiText-2 token perplexity on 32 windows × 512 tokens (16,384 tokens), mean ±
std over 3 noise seeds. PCM = AIHWKit `PCMLikeNoiseModel` with global drift
compensation, 7-bit DAC / 9-bit ADC. CD = charge-domain proxy (no drift, static
weight error at 0.1 × PCM programming noise, 8-bit DAC).

| | Digital | Ideal | PCM 1 s | PCM 1 day | PCM 1 year | CD 10-bit | CD 8-bit | CD 6-bit |
|---|---|---|---|---|---|---|---|---|
| BF16 | 12.48 | 12.48 | 21.98 ± 0.15 | 47.0 ± 2.4 | 230 ± 32 | 12.59 ± 0.02 | 13.60 ± 0.03 | 33.8 ± 0.6 |
| RTN INT8 | 12.50 | 12.50 | 22.01 ± 0.10 | 47.3 ± 2.3 | 229 ± 29 | 12.61 ± 0.03 | 13.54 ± 0.05 | 33.8 ± 0.5 |
| AWQ W4 | 15.01 | 15.01 | **21.35 ± 0.03** | **26.5 ± 0.3** | **46.7 ± 2.3** | 15.14 ± 0.02 | 15.53 ± 0.04 | **26.1 ± 0.3** |
| FP8 block | 12.56 | 12.56 | 22.34 ± 0.13 | 48.3 ± 2.7 | 241 ± 34 | 12.66 ± 0.03 | 13.72 ± 0.03 | 35.1 ± 0.7 |

Bold = better than RTN INT8 in that setup. Source: `results/aihwkit/<ckpt>/analog.json`;
BF16 from commit `14931ba`, quantized checkpoints from `8964db6` (no provenance
block in these files; later runs record it).

Interpretation:
- **The GPU ranking (INT8 ≈ FP8 > AWQ) reverses under drift, and the order
  between the two 8-bit formats carries no information.** That's the core
  "doesn't transfer" finding, and it's solid: the gaps are far larger than the
  seed noise.
- **Ideal = digital for every format**, so all degradation is from the modeled
  device and periphery, not from the conversion.
- **PCM drift is the dominant error**, and it grows with time even with global
  drift compensation: each device drifts with its own exponent ν, and one
  per-layer factor cannot undo the spread. The seed spread grows with drift too.
- **AWQ W4 is both more robust and more predictable under PCM** (seed std 0.3 vs
  2.3 at 1 day).
- **The charge-domain proxy is benign down to 8 ADC bits** (BF16 +0.9% at 10
  bits, +9% at 8 bits) and breaks at 6 bits (2.7×).

Degradation relative to each format's own digital perplexity:

| | PCM 1 s | PCM 1 day | PCM 1 year |
|---|---|---|---|
| BF16 | 1.76× | 3.77× | 18.4× |
| RTN INT8 | 1.76× | 3.78× | 18.3× |
| FP8 block | 1.78× | 3.85× | 19.2× |
| AWQ W4 | 1.42× | 1.77× | 3.11× |

- **The 8-bit formats are erased by programming.** PCM programming noise moves
  83% of INT8 weights to another grid level, so on the device INT8 and FP8 are
  BF16 plus noise; their identical degradation follows.
- **AWQ W4 differs in kind, not degree**: it degrades less already at 1 s
  (before drift matters much), the gap widens with time, and its seed spread is
  ~8× smaller.
- **In absolute terms every format is degraded** (+40–80% ppl at 1 s; the best
  1-day result, 26.5, is ~2× GPU BF16). The flip is a ranking among degraded
  options for post-training formats, not a claim that PCM is usable without
  hardware-aware training or recalibration.
- **Open puzzle**: the mapping validation (stand-in quantizers, 6 layers) found
  ~5% output error for every format under programming noise, yet AWQ is
  already better at 1 s. Either the real AWQ checkpoint differs from the
  stand-in, or the advantage comes from error accumulation across layers.

Hypotheses for AWQ's robustness (to test):
- **(a) 4-bit grid.** The W4 weight distribution (more mass at the group
  extremes, many exact zeros) could interact differently with conductance-
  dependent programming noise and drift. Test: RTN W4 in Track B. If RTN W4 is
  as robust as AWQ W4, it is the grid.
- **(b) AWQ channel scaling.** AWQ scales salient input channels up, which
  changes each row's abs-max and so which weights sit at high conductance. In
  AIHWKit's PCM model the drift exponent decreases with target conductance, so
  weights mapped higher drift less. Test: RTN W4 vs AWQ W4, and the
  per-row conductance histograms of both.
- **Conductance use (tested 2026-12-15, not supported).** Each tile row's
  abs-max is mapped to g_max, so a weight's conductance is g_rel = |w| / row-max,
  and every PCMLikeNoiseModel error source is worst at small g_rel. The idea was
  that AWQ raises the typical g_rel. `conductance_stats.py` on the real
  checkpoints (source: `results/aihwkit/<ckpt>/conductance.json`):

  | | mean g_rel | median | zeros | weight err prog | 1 s | 1 day | 1 year |
  |---|---|---|---|---|---|---|---|
  | BF16 | 0.234 | 0.195 | 0.00 | 0.094 | 0.124 | 0.159 | 0.202 |
  | RTN INT8 | 0.234 | 0.195 | 0.01 | 0.094 | 0.124 | 0.159 | 0.202 |
  | FP8 block | 0.233 | 0.195 | 0.00 | 0.094 | 0.124 | 0.159 | 0.202 |
  | AWQ W4 | 0.235 | 0.205 | 0.16 | 0.091 | 0.121 | 0.155 | 0.198 |
  | RTN W4 | 0.238 | 0.210 | 0.16 | 0.091 | 0.121 | 0.155 | 0.198 |

  (Weight err = relative Frobenius error of the weights after AIHWKit's PCM
  noise model with per-tile global drift compensation, no DAC/ADC, 3 seeds,
  std ≤ 1e-4.) All formats use the conductance range the same way, and AWQ W4's
  weight error is only 2.5% below BF16's, while its perplexity degradation at
  1 day is 1.8× vs 3.8×. **The weight distribution does not explain the
  robustness.** AWQ W4 and RTN W4 are indistinguishable at weight level, so
  this test cannot separate (a) from (b) either.
- **Revised hypothesis: activation-weighted error.** What matters is the
  output error ||ΔW x||, not ||ΔW||. AWQ scales salient input channels up in
  the weights (and down in the activations), so device noise on those columns
  is relatively smaller and is multiplied by smaller activations. That is the
  mechanism AWQ uses against rounding error, and it would act on analog noise
  the same way. Prediction: RTN W4 under PCM degrades like BF16, not like
  AWQ W4. Tests: RTN W4 in Track B (decisive, ~45 min), and per-layer output
  error ||ΔW X|| / ||W X|| on calibration activations.
- **Which error source?** Ablations in `eval_analog.py` (`pcm_prog`,
  `pcm_drift_1d`, `pcm_drift_1y`, `pcm_io`) turn on one PCM error source at a
  time.

## Threats to validity

- **Per-row tile scaling** (AIHWKit) ignores group/block scales; a real chip
  could map W4 groups differently. Any ranking change must be reported with this
  assumption.
- **Charge-domain noise level is a placeholder** (0.1 × PCM programming noise),
  not yet grounded in the Verma papers.
- **Activation quantization is not modeled** in Track B (AIHWKit's DAC replaces
  it), so FP8's A8 is absent there.
- **No retraining or hardware-aware calibration**, by design; results describe
  post-training formats only.
- **3 seeds, 16k tokens**: enough to separate the large effects above; small
  differences (e.g. PCM 1 s, 21.35 vs 22.01) need more tokens/seeds.

## Open questions

- Is AWQ's robustness due to the 4-bit grid or to AWQ scaling? (RTN W4 control;
  weight statistics alone cannot tell, see above)
- Does the ranking flip persist with hardware-aware mapping of group scales?
- Does Track C (EnCharge hardware) look like the charge-domain proxy at 8+ bits
  (GPU ranking holds) or like the 6-bit case?

## Log

- **2026-10-30**: Track A complete for all formats; AWQ verified against RTN W4;
  mapping validation done; Track B smoke test (digital = ideal exact).
- **2026-11-02**: Literature map drafted. PCM programming moved to the GPU
  (1,244 s → 89 s per setup). Fixed quantized-checkpoint loading (weights stayed
  on CPU). Track B done for BF16, RTN INT8, AWQ W4: ranking flips under PCM and
  at a 6-bit ADC. FP8 behaves like INT8/BF16. RTN W4 skipped for time; it is
  the control that explains AWQ's robustness, so it runs next session.
- **2026-12-15**: Interpretation of the PCM results (relative degradation,
  conductance-use mechanism). Added `conductance_stats.py` (g_rel histograms,
  weight-domain PCM error) and single-source PCM ablation configs. Ran the
  conductance stats on all 5 checkpoints: the weight distribution and the
  weight-domain PCM error are nearly identical across formats, so they do not
  explain AWQ's robustness; revised hypothesis is activation-weighted error.
