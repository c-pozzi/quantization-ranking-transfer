# Findings

Running record of what the results mean. Numbers come from
`results/summary.csv` (regenerate with `python analysis/collect_results.py`);
status and to-dos are tracked separately.

Model: Llama-3.2-1B. Formats: RTN INT8 (per-channel, W8A16), AWQ W4 (group 128,
W4A16), FP8 block (128×128 weight blocks, dynamic per-group FP8 activations),
BF16 reference, RTN W4 (group 128) as the AWQ control.

## The story (as of 2026-12-18)

**In one sentence:** the ranking of quantization formats measured on a GPU says
nothing about which format survives analog hardware, and what decides that
robustness is not the bit width but how the format treats activations.

1. **The surprise.** On the GPU, INT8 is nearly free and AWQ W4 loses
   accuracy. Under PCM it is the other way round: AWQ W4 is the most robust,
   INT8 and FP8 degrade exactly like BF16, and after a year of drift the gap is
   46.7 vs 229 perplexity.
2. **The false lead.** The natural guess is "fewer bits is more robust". But
   RTN W4, the same 4-bit grid without AWQ's scaling, is the *least* robust
   format (27× its digital perplexity after a year, vs 3× for AWQ). And AWQ
   does not receive less noise: weight error and per-layer output error under
   the PCM model are the same for every format within ~5%.
3. **The explanation.** The damage is set in the first blocks: the hidden-state
   error jumps in block 1 (0-indexed), where Llama forms its massive activations
   (the residual norm grows ~14×), then stays flat, and the analog noise there
   carries through to the output. Inside block 1 it is one layer: down_proj,
   which writes the massive activations. AWQ's per-channel scaling of
   down_proj, designed to protect salient channels from rounding, also
   protects that layer from device noise, and it does so on its own: BF16
   with only AWQ's down_proj scales folded in (no 4-bit rounding) is as
   robust as AWQ W4. Nobody designed it for that.
4. **The practical consequence.** If the hardware has drift or ADCs with few
   effective bits, which is what published charge-domain silicon shows (about
   5–7.5 effective bits), formats must be evaluated on that hardware, and
   activation-aware scaling is the lever. With ≥ 8 effective ADC bits, the GPU
   ranking holds again.

**Hook:** a quantization method designed for GPUs turned out to be,
unintentionally, the best defense against analog noise, and not for the reason
one would expect.

**Evidence status:** step 3 is confirmed by the one-block-at-a-time test
(only block 1 analog: BF16 1.61×, RTN W4 1.94×, AWQ W4 1.05×, 3 seeds; every
other block 1.01–1.06×), by the one-sublayer test (down_proj alone: BF16
1.53×, RTN W4 1.80×, AWQ W4 1.03×; the other sublayers ≤ 1.01×) and by the
scaling-only test (BF16 + AWQ's down_proj scales: 1.04×). Step
4's boundary comes from the silicon-grounded charge-domain sweep: between 6 and
7 effective bits, with published chips at about 6.5.

## Headline findings (as of 2026-12-18)

1. **On the GPU, the 8-bit formats are near-lossless and AWQ W4 is the fastest.**
   RTN INT8 and FP8 stay within 0.6% of BF16 perplexity; AWQ W4 loses 18%
   perplexity and 3.5 ARC-Easy points but halves single-request latency.
2. **The GPU accuracy ranking does not transfer to PCM.** RTN INT8 beats AWQ W4
   digitally (12.50 vs 15.01 token ppl), but under PCM drift AWQ W4 degrades far
   less: 26.5 vs 47.3 after 1 day, 46.7 vs 229 after 1 year.
3. **It is AWQ's scaling, not the 4-bit grid.** RTN W4 (same grid, no AWQ
   scaling) is the least robust format: 92.8 after 1 day, 435 after 1 year.
4. **It is not the per-layer error either.** Weight-domain error, conductance
   use and activation-weighted per-layer output error are the same for every
   format within ~5% (RTN W4 is even the lowest).
5. **One block decides.** Hidden-state divergence jumps in block 1 (where
   massive activations form) and stays flat after. With only one block analog,
   block 1 alone costs BF16 1.61× and RTN W4 1.94× perplexity but AWQ W4 only
   1.05× (3 seeds); every other block costs 1.01–1.06× for every format. AWQ's
   whole advantage sits in that block, and within it in down_proj.
6. **Under the charge-domain proxy, the ADC decides.** At 8 and 10 ADC bits the
   GPU ranking holds; at 6 bits it flips in favor of AWQ W4 (RTN W4 worst).
   With silicon-grounded noise the boundary is between 6 and 7 effective bits,
   and published chips sit at about 6.5, i.e. at the boundary. The per-weight
   error level barely matters.
7. **The 8-bit formats behave like BF16 under analog noise** in every setup.
8. **AWQ's down_proj scaling alone is the protection.** BF16 with AWQ's
   block-1 down_proj scales folded in and nothing quantized costs 1.04× (AWQ
   W4: 1.05×; plain BF16: 1.61×). The scaling is a dose-response: s =
   (mean|x|)^α is best near α = 0.5, and AWQ's own scales correspond to
   α ≈ 0.49. Scaling gate/up instead does nothing.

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
  must dequantize before the multiply. With repeats, INT8 and FP8 are level
  with BF16 and W4 is ~7% faster (single runs had suggested INT8/FP8 3–4%
  slower; that gap is within run-to-run variation).
- **AWQ works**: vs plain RTN W4 it recovers ~30% of the perplexity gap
  (16.22 → 15.19) and +1.6 ARC-Easy points. The remaining 4-bit loss is
  intrinsic to a 1B model.

Caveats:
- FP8 block ran through `MarlinFP8ScaledMMLinearKernel` (weight-only):
  block-scaled FP8 GEMMs need Hopper, so activations were not quantized on the
  L4. The FP8 row measures FP8 weights, not W8A8 compute.
- Repeats (prefix caching off, 3 launches × 5 runs, mean ± std; source
  `results/gpu/<ckpt>/systems_r*.json`, commit `4417098`):

  | | Output tok/s (256 req) | TPOT bs1 ms | TPOT bs32 ms | TTFT bs1 ms (true prefill) |
  |---|---|---|---|---|
  | BF16 | 2937 ± 32 | 10.36 ± 0.02 | 14.17 ± 0.06 | 27.3 ± 2.0 |
  | RTN INT8 | 2948 ± 14 | 6.66 ± 0.01 | 9.99 ± 0.03 | 27.7 ± 0.5 |
  | AWQ W4 | 3144 ± 18 | 4.83 ± 0.01 | 8.24 ± 0.01 | 24.1 ± 0.6 |
  | FP8 block | 2935 ± 14 | 6.69 ± 0.01 | 10.03 ± 0.01 | 27.8 ± 0.6 |
  | RTN W4 | 3143 ± 17 | 4.85 ± 0.01 | 8.27 ± 0.02 | 24.4 ± 0.7 |

  TPOT matches the single runs. Throughput with the cache off is ~6% below the
  single runs for BF16; within this setting INT8 and FP8 are level with BF16
  (not 3–4% slower, as the single runs suggested), and W4 is ~7% faster. True
  TTFT is 24–28 ms (the cached values in the table above were 11–16 ms); W4
  is ~12% faster.
- **TTFT in this table is not a true prefill time.** vLLM 0.31 enables prefix
  caching by default, and the latency runs reused prompts already seen in the
  throughput run, so TTFT was measured with a cached 512-token prefix. Throughput
  (first-time prompts) and TPOT are unaffected. Fixed in `bench_systems.py`
  (prefix caching off, commit `dbb4ce9`); the first repeat attempt (commit
  `92b4185`) also hit the cache (~2× tok/s on runs 2–5) and was discarded.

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
| RTN W4 | 16.24 | 16.24 | 37.6 ± 1.8 | 92.8 ± 5.3 | 435 ± 35 | 16.41 ± 0.05 | 17.37 ± 0.04 | 56.2 ± 0.5 |

Bold = better than RTN INT8 in that setup. Source: `results/aihwkit/<ckpt>/analog.json`;
BF16 from commit `14931ba`, RTN INT8 / AWQ W4 / FP8 from `8964db6` (no
provenance block in these files), RTN W4 from `74ce75a` (with provenance).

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
| RTN W4 | 2.32× | 5.72× | 26.8× |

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

### Why is AWQ W4 robust? What was tested (2026-12-15)

Each test removes one explanation; sources are `results/aihwkit/<ckpt>/`.

1. **The 4-bit grid? No.** RTN W4 has the same grid and group size and is the
   least robust format (table above). The difference between RTN W4 and AWQ
   W4 is AWQ's scaling.
2. **Conductance use? No.** Each tile row's abs-max maps to g_max, so
   g_rel = |w| / row-max, and every PCMLikeNoiseModel error source is worst at
   small g_rel. `conductance_stats.py` (`conductance.json`): all formats use
   the range alike, and the weight-domain PCM error (relative Frobenius, per-
   tile global drift compensation, no DAC/ADC, 3 seeds, std ≤ 1e-4) is nearly
   identical:

   | | mean g_rel | median | zeros | weight err prog | 1 s | 1 day | 1 year |
   |---|---|---|---|---|---|---|---|
   | BF16 | 0.234 | 0.195 | 0.00 | 0.094 | 0.124 | 0.159 | 0.202 |
   | RTN INT8 | 0.234 | 0.195 | 0.01 | 0.094 | 0.124 | 0.159 | 0.202 |
   | FP8 block | 0.233 | 0.195 | 0.00 | 0.094 | 0.124 | 0.159 | 0.202 |
   | AWQ W4 | 0.235 | 0.205 | 0.16 | 0.091 | 0.121 | 0.155 | 0.198 |
   | RTN W4 | 0.238 | 0.210 | 0.16 | 0.091 | 0.121 | 0.155 | 0.198 |

3. **Smaller per-layer output error on real activations? No.**
   `output_error.py` (`output_error.json`): ||ΔW X|| / ||W X|| per layer, with
   X captured from the clean model on 2,048 WikiText-2 train tokens, same PCM
   noise, 2 seeds, aggregated over layers (energy-weighted):

   | | weight err 1 day | output err prog | 1 s | 1 day | 1 year |
   |---|---|---|---|---|---|
   | BF16 / INT8 / FP8 | 0.159 | 0.043 | 0.056 | 0.071 | 0.090 |
   | AWQ W4 | 0.155 | 0.048 | 0.063 | 0.081 | 0.103 |
   | RTN W4 | 0.155 | 0.041 | 0.054 | 0.069 | 0.087 |

   The ranking does not match perplexity (RTN W4 lowest, AWQ W4 highest); per
   projection type the formats are within ~5–7%. AWQ's higher aggregate comes
   from shifting which layers carry the output energy. The effect is
   network-level, not per layer.
4. **Where in the network? The first blocks.** `depth_analysis.py --mode
   depth` (`depth.json`): whole model analog at PCM 1 day, relative error of
   the hidden states vs the digital model after each block (0-indexed; the last
   point is after the final norm), 2 seeds, 16k test tokens:

   | | after block 0 | block 1 | blocks 2–11 | block 14 | block 15 + norm | ppl |
   |---|---|---|---|---|---|---|
   | BF16 / INT8 / FP8 | 0.23 | 0.42 | 0.42 → 0.44 | 0.50 | 0.74 | ~47 |
   | AWQ W4 | 0.22 | 0.37 | 0.37 → 0.38 | 0.41 | 0.53 | 26.5 |
   | RTN W4 | 0.23 | 0.41 | 0.41 → 0.45 | 0.55 | 0.81 | 90 |

   The digital residual norm grows ~14× in block 1 (0.3k → 4.3k; massive
   activations), so from there the residual is dominated by a few huge
   dimensions and the relative error is "set" in block 1. AWQ cuts that early
   error and keeps the advantage; RTN W4 matches BF16 early and diverges
   fastest in the last blocks (rounding and device noise compounding).
5. **Which block? Block 1, and only block 1.** `depth_analysis.py --mode
   blocks` (`depth.json`): one decoder block analog at a time (all 7 of its
   linears, PCM 1 day), the rest digital, 1 seed. Perplexity relative to each
   format's digital perplexity:

   | | block 0 | **block 1** | blocks 2–14 | block 15 | all blocks analog |
   |---|---|---|---|---|---|
   | BF16 | 1.05× | **1.70×** | 1.01–1.03× | 1.05× | 3.77× |
   | AWQ W4 | 1.04× | **1.05×** | 1.02–1.04× | 1.03× | 1.77× |
   | RTN W4 | 1.06× | **2.06×** | 1.02–1.04× | 1.04× | 5.72× |

   (BF16, AWQ W4 and RTN W4 only; INT8 and FP8 track BF16 in every other
   test.) Block 1 is where the digital residual norm grows ~14× (massive
   activations), and it is the only block whose analog noise matters on its
   own. AWQ's scaling makes that block insensitive (1.05×); RTN W4, with the
   same grid, makes it worse than BF16. This confirms the depth reading. Why
   AWQ protects block 1 specifically (its scaling of the MLP that produces the
   massive activations is the natural candidate) is not yet tested.
6. **Which error source?** Ablations in `eval_analog.py` (`pcm_prog`,
   `pcm_drift_1d`, `pcm_drift_1y`, `pcm_io`) turn on one PCM error source at a
   time (not run; dropped for time).

### Block 1 mechanism: which layer, and is it the scaling? (2026-12-18)

`block1_mechanism.py` (results in `results/aihwkit/<format>/block1.json`).
Only block 1 analog, PCM 1 day, rest digital, WikiText-2 test (32 × 512
tokens), 3 seeds. Ratios are perplexity over the same model's digital
perplexity (BF16 12.478, AWQ W4 15.014, RTN W4 16.237).

1. **Which sublayer?** One group of block 1's linears analog at a time:

   | | q/k/v | o_proj | gate+up | **down_proj** | whole block |
   |---|---|---|---|---|---|
   | BF16 | 1.007× | 1.006× | 1.007× | **1.530×** (19.10 ± 0.53) | 1.613× (20.12 ± 1.03) |
   | RTN W4 | 1.006× | 1.006× | 1.008× | **1.800×** (29.22 ± 1.16) | 1.936× (31.44 ± 2.50) |
   | AWQ W4 | 1.009× | 1.005× | 1.004× | **1.028×** (15.44 ± 0.03) | 1.048× (15.73 ± 0.05) |

   Nearly all of block 1's sensitivity is in down_proj, the layer that writes
   the massive activations; AWQ removes it there. (With 3 seeds the
   whole-block BF16 number is 1.61× ± 0.08; the earlier 1-seed test gave
   1.70×.)
2. **Is it the scaling or the 4-bit grid?** AWQ's per-channel scales of
   block 1 were recovered from the checkpoint (llm-compressor folds them in):
   norm → q/k/v and norm → gate/up from the RMSNorm weight ratio (exact);
   up → down by least squares on up_proj's rows, cross-checked on down_proj's
   columns (log correlation 0.9995). With the recovered s, the BF16-vs-AWQ
   weight residual of down_proj drops from 4.75 to 0.115, exactly the 4-bit
   rounding level (0.115). **In block 1, AWQ's norm scales are exactly 1**: its
   only scaling there is on down_proj (s from 0.10 to 9.95; v → o is skipped
   under GQA, s ≈ 1). BF16 with the scales folded in, nothing quantized:

   | Variant | PCM 1 day, block 1 only | ratio | digital after folding |
   |---|---|---|---|
   | none | 20.12 ± 1.03 | 1.613× | 12.4776 |
   | **down_proj scale** | **13.00 ± 0.02** | **1.042×** | 12.4776 |
   | norm scales (s = 1, so = none) | 20.12 ± 1.03 | 1.613× | 12.4776 |
   | AWQ W4 (reference) | 15.73 ± 0.05 | 1.048× | 15.014 |

   The scaling alone reproduces AWQ's protection; the 4-bit grid plays no
   role. Folding is exact (digital perplexity unchanged), so the rounding
   costs digital accuracy and the scaling buys analog robustness, separately.
3. **Dose-response.** s = (mean|x_j|)^α on down_proj's input channels (x from
   4 × 512 WikiText-2 *train* tokens), normalized as AWQ does, folded into
   up_proj:

   | α | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
   |---|---|---|---|---|---|
   | down_proj | 1.613× | 1.062× | **1.031×** | 1.039× | 1.170× |
   | scale max/min | 1 | 4.3 | 18 | 77 | 328 |
   | gate+up (control) | 1.613× | 1.612× | 1.613× | 1.615× | 1.620× |

   Not monotone but U-shaped: a large gain already at α = 0.25, an optimum
   near 0.5, and a loss at α = 1, where the scales span 328× and the per-row
   tile mapping squeezes the other channels. AWQ's own down_proj scales fit
   α ≈ 0.49 (slope of log s_awq on log mean|x|, correlation 0.92), i.e. AWQ
   lands at the optimum. Scaling gate+up does nothing even at 80,000× spread.
   (The q/k/v control is still running.)
4. **Massive vs other coordinates.** Whole model analog (as in
   `eval_analog.py`), PCM 1 day and 1 year, 2 seeds. Hidden state after
   block 1: 2,754 entries ≥ 100 × median |h| (|h| up to 453) carry 99.4% of
   its energy; the 128 largest all sit on the first token, in 4 channels
   (400, 698, 1159, 2029). Relative error after block 1:

   | | massive (≥ 100× median) | kept magnitude (top-k gain) | **non-massive** | tokens after the first |
   |---|---|---|---|---|
   | BF16, 1 day | 0.39 | 0.63 | **2.13** | 0.48 |
   | RTN INT8, 1 day | 0.38 | 0.63 | **2.12** | 0.48 |
   | RTN W4, 1 day | 0.37 | 0.65 | **2.02** | 0.42 |
   | AWQ W4, 1 day | 0.37 | 0.65 | **0.41** | 0.47 |
   | BF16, 1 year | 0.51 | 0.50 | **2.33** | 0.62 |
   | AWQ W4, 1 year | 0.49 | 0.52 | **0.53** | 0.61 |

   The prediction was wrong in an informative way: AWQ does **not**
   preserve the massive values better (same error, same kept magnitude).
   The difference is on everything else, 2.1 vs 0.4, and since tokens after
   the first have equal error, the excess sits mostly on the first token
   outside its massive channels: without AWQ's scaling, the noise on the
   massive values spills into that token's other coordinates. The massive
   entries hold 99% of the energy, so any aggregate error metric hides
   this, which resolves why the per-layer error is equal at 1 year while
   perplexity is not. The first token is the attention sink (Xiao et al.
   2024), a plausible route to every later token; not tested.

### Charge-domain noise grounded in published silicon

Literature check (Jia ISSCC'21, Jia JSSC'20, CAP-RAM JSSC'21, PICO-RAM JSSC'24,
MOM-capacitor mismatch data; Valavi JSSC'19 and Lee VLSI'21 abstracts only):

- **Measured charge-domain chips are ADC-limited**, not limited by per-weight
  error ("the dominant chip noise is quantization", Jia ISSCC'21). Column noise
  0.4–0.7 LSB rms and INL ~1–2 LSB give about **5–7.5 effective bits**
  (central ~6.5) from nominal 6–8.5-bit ADCs. A 10-bit setting is beyond any
  chip found.
- **Per-weight error from capacitor mismatch** (bit-sliced weights, unit-cap
  σ 0.5–1.2%): about **0.05% / 0.5% / 1.2% of full scale** (low / central /
  high). Our placeholder (0.1 × PCM programming noise, about 0.1–0.4%) is
  inside that range, on the optimistic side; in `eval_analog.py` the scales
  S = 0.02 / 0.2 / 0.5 correspond to low / central / high.
- Caveats: no paper gives the Verma chips' own unit-cap σ; per-column
  gain/offset mismatch is systematic and not modeled; the real error scales
  with active weight bits, not with conductance.
- Sweep `cd_adc{5,6,7,8}_w{0.2,0.5}` plus `cd_adc7_w{0.02,0.1}`, 2 seeds, all
  formats (`analog.json`).
  WikiText-2 token perplexity at the central weight noise (S = 0.2, about 0.5%
  of full scale):

  | | 8 bits | 7 bits | 6 bits | 5 bits |
  |---|---|---|---|---|
  | BF16 | 13.68 | 15.78 | 34.06 | 736 |
  | RTN INT8 | 13.58 | 15.79 | 32.89 | 742 |
  | AWQ W4 | 15.55 | 17.04 | **26.08** | 565 |
  | FP8 block | 13.72 | 16.05 | 33.48 | 766 |
  | RTN W4 | 17.40 | 18.79 | 57.28 | 1125 |

  - **The weight noise barely matters; the ADC decides.** At 7 bits, S = 0.02
    / 0.1 / 0.2 / 0.5 give BF16 15.77 / 15.72 / 15.78 / 16.20 (AWQ W4 17.00 /
    16.98 / 17.04 / 17.66). The conclusion does not depend on the exact
    per-weight error, which answers the feedback on grounding it.
  - **The boundary is between 6 and 7 effective bits.** At ≥ 7 bits the GPU
    ranking holds (RTN INT8 15.8 vs AWQ W4 17.0); at 6 it flips (AWQ W4 26.1
    vs RTN INT8 32.9; RTN W4 worst at 57.3); at 5 every format collapses.
  - **Published charge-domain chips sit at about 6.5 effective bits**, right
    at that boundary: on real charge-domain hardware the GPU ranking cannot be
    assumed to hold.

## Threats to validity

- **Per-row tile scaling** (AIHWKit) ignores group/block scales; a real chip
  could map W4 groups differently. Any ranking change must be reported with this
  assumption.
- **Charge-domain noise level**: the placeholder is inside the range of
  published silicon, but the proxy models per-weight error with AIHWKit's PCM
  shape and an ideal ADC; per-column gain/offset mismatch is not modeled.
- **Layer-local diagnostics** (`conductance_stats.py`, `output_error.py`) use
  AIHWKit's noise functions directly without DAC/ADC; the depth analysis and
  perplexities use the full tile simulation.
- **The per-block test used 1 seed** and three formats; the block-1 effect is
  far above the spread of the other blocks, but smaller per-block differences
  are not resolved. The block-1 follow-ups use 3 seeds (BF16 block 1: 1.61× ±
  0.08 vs 1.70× with 1 seed).
- **Block-1 scales** were recovered from the AWQ checkpoint assuming
  llm-compressor's folding (norm → q/k/v, norm → gate/up, up → down, v → o
  skipped under GQA); the residual checks confirm it for block 1 only.
- **Activation quantization is not modeled** in Track B (AIHWKit's DAC replaces
  it), so FP8's A8 is absent there.
- **No retraining or hardware-aware calibration**, by design; results describe
  post-training formats only.
- **3 seeds, 16k tokens**: enough to separate the large effects above; small
  differences (e.g. PCM 1 s, 21.35 vs 22.01) need more tokens/seeds.

## Open questions

- Why does down_proj scaling protect against device noise? The tile maps each
  row by its abs-max, so the scaling changes which input channels use the
  conductance range; test 4 shows the effect is an error that spills from
  the massive values into the first token's other coordinates. Does that
  token's role as attention sink carry it to later tokens? Does folding down_proj scales into every block of BF16 (or
  RTN INT8) give an analog-robust 8-bit model at no digital cost?
- Per-column gain/offset mismatch (systematic, reported for CAP-RAM) is not in
  the charge-domain proxy; does it move the 6–7-bit boundary?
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
  Same day, later: RTN W4 control run (least robust; AWQ's scaling, not the
  grid, explains the robustness). Activation-weighted per-layer error
  (`output_error.py`) does not track perplexity, so the effect is
  network-level. Depth analysis: the error is set in block 1, where massive
  activations form, and AWQ protects it. Grounded the charge-domain noise in
  published silicon and started a sweep. Found that vLLM prefix caching
  invalidated TTFT and the first systems repeats; fixed and rerunning.
  Evening: per-block sensitivity confirms block 1 as the only sensitive block
  and the location of AWQ's advantage. Systems repeats with prefix caching off
  (mean ± std, true TTFT). Charge-domain sweep complete. VM stopped; the
  single-source ablations were dropped for time.
- **2026-12-18**: Block-1 mechanism (`block1_mechanism.py`). The L4 zone was
  out of stock, so the VM was cloned from a snapshot to us-east1-c
  (`sllm-l4-b`). Sublayer test: the damage is in down_proj. Scaling-only test:
  BF16 + AWQ's down_proj scales, no quantization, is as robust as AWQ W4
  (1.04× vs 1.05×). Dose-response in α is U-shaped with AWQ at the optimum.
  Massive-coordinate test: AWQ keeps the massive values no better; BF16's
  error spills into the non-massive coordinates of the first token (2.1 vs
  0.4). VM stopped.
