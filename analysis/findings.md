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
5. **Cause of AWQ's robustness is not established.** It could be the 4-bit grid
   or AWQ's channel scaling; the RTN W4 control separates the two (not yet run
   in Track B).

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
- **Ideal = digital for every format**, so all degradation is from the modeled
  device and periphery, not from the conversion.
- **PCM drift is the dominant error**, and it grows with time even with global
  drift compensation: each device drifts with its own exponent ν, and one
  per-layer factor cannot undo the spread. The seed spread grows with drift too.
- **AWQ W4 is both more robust and more predictable under PCM** (seed std 0.3 vs
  2.3 at 1 day).
- **The charge-domain proxy is benign down to 8 ADC bits** (BF16 +0.9% at 10
  bits, +9% at 8 bits) and breaks at 6 bits (2.7×).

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

- Is AWQ's robustness due to the 4-bit grid or to AWQ scaling? (RTN W4 control)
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
