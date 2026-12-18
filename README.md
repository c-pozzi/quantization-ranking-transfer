# SLLM Final Project: Do GPU Quantization Rankings Transfer to Analog In-Memory Compute?

> **Course:** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team

- **Team ID:** T16
- **Theme:** own theme, combining Theme 7 (low-bit inference) and Theme 15
  (analog and digital inference)
- **Members:**
  - Corina Rios (clr2197, GitHub: @c-pozzi)

### Contribution statement

This is an individual project. Corina Rios defined the question, reviewed
the literature, wrote all code, ran every experiment on the GPU and
simulation tracks, analyzed the results, and wrote the paper and the
presentation.

## Links

| Item | Link |
| --- | --- |
| Repository | https://github.com/c-pozzi/quantization-ranking-transfer |
| Final paper | [`deliverables/T16_SLLM_Final_Paper.pdf`](deliverables/T16_SLLM_Final_Paper.pdf) (LaTeX source and figure script in [`paper/`](paper/)) |
| Final presentation | [`deliverables/T16_SLLM_Final_Presentation.pptx`](deliverables/T16_SLLM_Final_Presentation.pptx) ([PDF](deliverables/T16_SLLM_Final_Presentation.pdf)) |
| Experiment tracking | Logs and result JSONs in [`results/`](results/); index in [`results/README.md`](results/README.md) |

---

## 1. Theme and questions

LLM decode is limited by memory bandwidth and energy, and low-bit formats
attack that on GPUs. Analog in-memory computing (AIMC) computes inside the
memory array, but it adds error that GPU-oriented formats were never designed
for: device noise and drift in phase-change memory (PCM), and limited ADC
resolution in charge-domain designs.

**Question:** does the ranking of post-training quantization formats measured
on a GPU still hold under analog execution? And if it doesn't, what decides
which format is robust?

**Changes since the proposal:**

- **Track C (EnCharge AI hardware) is not included.** Publishing those
  results depends on the partner agreement, which was not cleared in time.
  Tracks A and B are the complete comparison, as the proposal's risk plan
  allowed.
- **The optional BitNet b1.58 comparison was dropped** for time.
- **Added RTN W4 as a control,** following the midpoint feedback. It shares
  AWQ's 4-bit grid but has no scaling, which separates the two effects.
- **The charge-domain proxy is grounded in published silicon:** 5–8 effective
  ADC bits and measured capacitor-mismatch error, instead of the planned 6, 8
  and 10 bits.
- **Throughput runs are repeated** for mean ± std (3 launches × 5 runs).
- **Added diagnostics** that locate the source of AWQ's robustness (Section 4).
- **FP8 block runs weight-only on the L4,** because block-scaled FP8 GEMMs
  need Hopper. Track A therefore measures FP8 weights, not W8A8 compute.

## 2. Map of the field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| Weight / activation PTQ | Outliers make naive low-bit rounding lose accuracy | LLM.int8() (Dettmers 2022), GPTQ (Frantar 2023), SmoothQuant (Xiao 2023), **AWQ** (Lin 2024) |
| Low-precision floats with fine-grained scaling | Keep outliers local so 8-bit floats match BF16 | FP8 formats (Micikevicius 2022), Microscaling MX (Rouhani 2023), **DeepSeek-V3** FP8 blocks (2024) |
| Serving systems and kernels | Turn fewer bits into speed | **vLLM** / PagedAttention (Kwon 2023), Marlin (Frantar 2024), Groq TSP (Abts 2020) |
| Analog IMC with PCM | Device noise and drift in resistive memory | Joshi 2020, AIHWKit (Rasch 2021), Le Gallo 2023 (64-core PCM chip) |
| Charge-domain IMC | Precision limited by compute SNR and the ADC | Verma 2019, Valavi 2019, Jia 2020, Gonugondla 2020 |
| LLMs on analog hardware | Off-the-shelf models degrade; retraining recovers them | Spoon 2021 (BERT on PCM), Analog Foundation Models (Büchel 2025), BitNet b1.58 (Ma 2024) |

**The gap:** no prior work takes the post-training formats deployed on GPUs
and asks whether their ranking survives analog execution *without
retraining*. The paper has the full taxonomy and the literature comparison.

## 3. Methods and setup

| Method | Category | Why we chose it | Implementation and version |
| --- | --- | --- | --- |
| Baseline: BF16 | n/a | reference point | transformers 5.20.2 / vLLM 0.31.0 |
| RTN INT8 (per-channel, W8A16) | round-to-nearest PTQ | simplest 8-bit format, supported everywhere | llm-compressor 0.14.0.1 |
| AWQ W4 (group 128, W4A16) | activation-aware weight PTQ | course method; tests whether activation-aware scaling helps under analog noise | llm-compressor 0.14.0.1 (512 C4 calibration samples) |
| FP8 block (128×128 weight blocks) | low-precision float, fine-grained scaling | DeepSeek-V3 scheme; block scales interact with the ADC/DAC range | llm-compressor 0.14.0.1 |
| RTN W4 (group 128), control | round-to-nearest PTQ | same grid as AWQ without the scaling | llm-compressor 0.14.0.1 |

Every method and the baseline use the same setup:

- **Model:** Llama-3.2-1B (base). Checkpoints are dequantized to fp32 for the
  simulator, so the analog tiles receive exactly each format's grid values.
- **Data and benchmarks:**
  - WikiText-2 raw: token perplexity on 32 windows × 512 tokens of the test
    split (16,384 tokens). This is the Track B metric.
  - lm-eval WikiText-2 word perplexity and ARC-Easy, for Track A.
  - C4 for AWQ calibration.
  - Licenses: CC BY-SA (WikiText), CC BY-SA (ARC), ODC-BY (C4). The model is
    under the Llama 3.2 Community License.
- **Software:** vLLM 0.31.0, lm-eval 0.4.13, llm-compressor 0.14.0.1, AIHWKit
  1.1.0 (Torch tiles), torch 2.13 / 2.14. Every pinned version is in
  [`requirements/`](requirements/).
- **Hardware:** 1× NVIDIA L4 (24 GB), on a GCP g2-standard-16 VM (16 vCPU,
  64 GB RAM).
- **Fixed settings:**
  - Track A: vLLM with `max_model_len` 704 and `gpu_memory_utilization` 0.85.
    Throughput uses 256 requests with 512 input / 128 output tokens. TPOT is
    measured at batch 1 and batch 32. Prefix caching is off for the repeats.
  - Track B: 512×512 tiles with per-row abs-max mapping, a 7-bit DAC and a
    9-bit ADC for PCM, and global drift compensation. `lm_head` stays digital.
- **Samples and seeds:**
  - Track B: 3 noise seeds per PCM point and 2 per charge-domain point, with
    fixed seeds (`torch.manual_seed(seed)` before programming). Results are
    reported as mean ± std.
  - Track A systems: 3 launches × 5 runs, mean ± std.
  - Differences inside the spread are reported as no measurable difference.
- **Metrics:** throughput (tok/s), TPOT, TTFT, weight memory (GiB),
  perplexity and ARC-Easy accuracy.
- **Compute used:** about 10 GPU-hours on the single L4. Logged Track B run
  time is 8.5 h; Track A is about 1–2 h, an estimate since it wasn't timed
  per run. VM time including setup and debugging was higher.

## 4. Results

**Track A: GPU (L4, vLLM).** Systems numbers are mean ± std over 15 runs.

| Method | Wiki word ppl ↓ | ARC-Easy ↑ | Weights (GiB) | TPOT bs1 (ms) | Output tok/s (256 req) | TTFT bs1 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 | 12.89 | 66.5 | 2.32 | 10.36 ± 0.02 | 2937 ± 32 | 27.3 ± 2.0 |
| RTN INT8 | 12.91 | 66.5 | 1.41 | 6.66 ± 0.01 | 2948 ± 14 | 27.7 ± 0.5 |
| AWQ W4 | 15.19 | 63.0 | 0.98 | 4.83 ± 0.01 | 3144 ± 18 | 24.1 ± 0.6 |
| FP8 block | 12.97 | 66.4 | 1.43 | 6.69 ± 0.01 | 2935 ± 14 | 27.8 ± 0.6 |
| RTN W4 | 16.22 | 61.4 | 0.98 | 4.85 ± 0.01 | 3143 ± 17 | 24.4 ± 0.7 |

Sources: `results/gpu/<format>/systems_r*.json` and `lm_eval/`.

**Track B: simulated analog (AIHWKit).** WikiText-2 token perplexity, mean ±
std.

| Method | Digital | PCM 1 day | PCM 1 year | Charge-domain, 7-bit ADC | Charge-domain, 6-bit ADC |
| --- | --- | --- | --- | --- | --- |
| BF16 | 12.48 | 47.0 ± 2.4 | 230 ± 32 | 15.78 ± 0.21 | 34.1 ± 0.2 |
| RTN INT8 | 12.50 | 47.3 ± 2.3 | 229 ± 29 | 15.79 ± 0.01 | 32.9 ± 2.1 |
| **AWQ W4** | 15.01 | **26.5 ± 0.3** | **46.7 ± 2.3** | 17.04 ± 0.14 | **26.1 ± 0.1** |
| FP8 block | 12.56 | 48.3 ± 2.7 | 241 ± 34 | 16.05 ± 0.01 | 33.5 ± 3.0 |
| RTN W4 | 16.24 | 92.8 ± 5.4 | 435 ± 35 | 18.79 ± 0.03 | 57.3 ± 1.2 |

Source: `results/aihwkit/<format>/analog.json`. The charge-domain columns use
central silicon-grounded per-weight noise (S = 0.2).

**Where AWQ's robustness comes from.** Only decoder block 1 analog (PCM, 1
day), 3 seeds; perplexity relative to each model's digital perplexity.

| | Only block 1 analog | Only block 1's `down_proj` analog | Any other sublayer of block 1 |
| --- | --- | --- | --- |
| BF16 | 1.61× | 1.53× | ≤ 1.01× |
| RTN W4 | 1.94× | 1.80× | ≤ 1.01× |
| AWQ W4 | 1.05× | 1.03× | ≤ 1.01× |
| **BF16 + AWQ's `down_proj` scales, no quantization** | **1.04×** | | |

Sources: `results/aihwkit/<format>/depth.json` and `block1.json`.

A last test resolves why AWQ wins even where its per-layer error equals
BF16's (whole model analog, 2 seeds):
- After block 1, the massive entries hold 99.4% of the hidden state's
  energy, all of the largest on the first token.
- AWQ does **not** keep the massive values better: their error is 0.39 for
  BF16 vs 0.37 for AWQ at 1 day.
- The difference is on the non-massive coordinates: relative error 2.13 for
  BF16 vs 0.41 for AWQ at 1 day, and 2.33 vs 0.53 at 1 year.
- Without AWQ's scaling, the noise on the massive values spills into the rest
  of the first token. An aggregate error metric can't see this.

**How we measured:**
- Track A: each vLLM launch runs a warm-up first.
  - TTFT is the median latency of a 1-token generation.
  - TPOT = (t_out − t_1) / (out_len − 1).
  - Throughput is output tokens over wall time for 256 concurrent requests.
  - Each number is the mean ± std of 5 runs × 3 launches.
- Track B: each seed is an independent programming and drift realization.

**Quality checks:**
- The `ideal` analog setup (tiles without noise) reproduces digital
  perplexity exactly.
- The simulator's mapping of each format was validated layer by layer
  (`results/aihwkit/mapping_validation.json`).
- AWQ was checked against RTN W4: it recovers ~30% of the 4-bit perplexity
  gap.
- Folding AWQ's scales into BF16 leaves digital perplexity unchanged
  (12.4776).
- The recovered scales reproduce the AWQ checkpoint to its 4-bit rounding
  level.

**Compared with the papers:**

| Method or claim | Paper reports | We measured | Why they agree or differ |
| --- | --- | --- | --- |
| FP8 (Micikevicius 2022; DeepSeek-V3) | FP8 matches 16-bit quality | FP8 block within 0.6% of BF16 perplexity | Agrees; on the L4 only the weights are FP8 |
| RTN INT8 weights (LLM.int8()) | Outliers break naive INT8 (in activations) | W8A16 RTN is lossless (12.50 vs 12.48) | Agrees: with weight-only INT8, activation outliers stay in 16-bit |
| AWQ W4 (Lin 2024) | Small loss at W4 g128 on 7B+ models | +18% perplexity, −3.5 ARC-Easy points on 1B | Smaller models lose more at 4 bits; AWQ still beats RTN W4 |
| Marlin W4 kernels (Frantar 2024) | Up to 2.8× end to end in vLLM | 2.1× lower TPOT at batch 1; +7% throughput at 256 requests | Agrees at low batch; at high batch the L4 is compute-bound, so the gain shrinks |
| Off-the-shelf LLMs on AIMC (Büchel 2025) | Degrade without hardware-aware training | Every format degrades under PCM (1.8–5.7× at 1 day) | Agrees; we add that the format ranking reverses |
| Charge-domain chips (Jia 2020/21, CAP-RAM, PICO-RAM) | ADC-limited, about 5–7.5 effective bits | GPU ranking holds at ≥ 7 bits and flips at 6 | Real chips sit at the boundary |

**Main finding:** the GPU ranking does not transfer. RTN INT8 beats AWQ W4
digitally (12.50 vs 15.01), but under PCM drift AWQ W4 degrades far less
(46.7 vs 229 after one year). The 4-bit grid is not the reason: RTN W4 is the
least robust format. AWQ's per-channel scaling of `down_proj` in block 1,
where Llama forms its massive activations, is enough on its own: BF16 with
those scales folded in and nothing quantized is as robust as AWQ W4.

## 5. Discussion

- **Trade-offs on the GPU:**
  - The 8-bit formats are free in accuracy and cut batch-1 TPOT by 36%, but
    don't change throughput at high batch.
  - W4 halves batch-1 TPOT at an accuracy cost.
- **Under analog noise:**
  - Under PCM, the 8-bit formats behave exactly like BF16.
  - What matters is how a format reshapes the weights that write the massive
    activations, not its bit width.
  - On charge-domain hardware the ADC's effective bits decide; published
    chips sit right at the 6–7-bit boundary where the ranking flips.
- **What didn't work or wasn't done:**
  - The EnCharge hardware track.
  - BitNet.
  - The single-error-source PCM ablations, dropped for time.
- **Limits:**
  - AIHWKit's per-row tile mapping ignores group and block scales.
  - The charge-domain proxy doesn't model column gain/offset mismatch.
  - There is no hardware-aware retraining.
  - Activation quantization is not modeled in Track B.
  - One model only.

[`analysis/findings.md`](analysis/findings.md) has every table, the
diagnostics that ruled out other explanations, and the threats to validity.

## 6. Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt          # points to requirements/ (three pinned environments)
├── requirements/             # track_b.txt, track_a_serve.txt, track_a_quant.txt
├── scripts/
│   ├── quantize/             # one llm-compressor script per format
│   ├── eval_gpu/             # vLLM systems benchmark, lm-eval accuracy
│   ├── eval_aihwkit/         # analog configs, mapping validation, analog perplexity,
│   │                         # diagnostics (conductance_stats, output_error,
│   │                         # depth_analysis, block1_mechanism)
│   ├── run_track_a.sh        # Track A end to end
│   ├── run_track_b.sh        # Track B sweeps and diagnostics
│   ├── run_block1.sh         # block-1 mechanism experiments
│   └── setup_vm.sh           # builds the three environments
├── analysis/                 # collect_results.py, findings.md
├── paper/                    # LaTeX source (IEEEtran), figures, make_figs.py
├── results/                  # result JSONs, summary.csv, gzipped logs (see results/README.md)
└── deliverables/             # final paper PDF and slides (PPTX and PDF)
```

## 7. How to reproduce

```bash
git clone https://github.com/c-pozzi/quantization-ranking-transfer.git
cd quantization-ranking-transfer
bash scripts/setup_vm.sh                 # three Python 3.10 environments (see requirements/)
# Llama-3.2-1B is gated: accept Meta's license on Hugging Face and place the
# snapshot at checkpoints/Llama-3.2-1B (weights are not included here).
bash scripts/run_track_a.sh bf16 rtn_int8 awq_w4 fp8_block rtn_w4   # quantize, systems, accuracy
bash scripts/run_track_b.sh                                          # analog sweep, all formats
python analysis/collect_results.py                                   # rebuild results/summary.csv
```

**Requirements:** Python 3.10, a CUDA 12.9+ driver, and a GPU with at least
24 GB (L4 or larger).

**Main result:** the ranking reversal under PCM, plus the block-1 mechanism,
takes about 1.5 h on one L4 once the checkpoints exist (`run_track_a.sh`
quantizes them):

```bash
CONFIGS="digital pcm_1d pcm_1y" bash scripts/run_track_b.sh rtn_int8 awq_w4 rtn_w4
bash scripts/run_block1.sh sublayer scaling
```

**Large files and checkpoints:** none are committed. The base model comes
from Hugging Face, and the quantized checkpoints are rebuilt by
`run_track_a.sh` in a few minutes.

Result JSONs written after commit `873870c` carry a `provenance` block:
commit, GPU, package versions and command line.

## 8. AI tool use

AI tools (Claude and other models) were used to help write and review the
experiment code, with rounds of checks across different models; to run the
experiment jobs on the cloud VM and aggregate the results; and to help
interpret them. The final decisions on code, experiments and conclusions were
taken by the author. Code was validated before use (an ideal analog setup
reproduces digital perplexity exactly, layer-wise mapping checks, synthetic
tests with known answers). They were also used to summarize papers, with every
cited claim checked against the original, to produce a first draft of this
paper and of the slides from the author's results and notes, and to edit the
English. Every number in the paper was traced to the result files in this
repository.

## 9. License and citation

Code released under the MIT License; see [`LICENSE`](LICENSE). Llama-3.2 is
subject to the [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).

```bibtex
@misc{rios2026quantanalog,
  title  = {Do GPU Quantization Rankings Transfer to Analog In-Memory Compute?},
  author = {Rios, Corina},
  year   = {2026},
  note   = {SLLM Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/c-pozzi/quantization-ranking-transfer}
}
```
