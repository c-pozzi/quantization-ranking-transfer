# Do GPU quantization rankings transfer to analog in-memory compute?

Course project for *Scaling LLMs* (Columbia, Fall 2026).

Post-training quantization formats are compared on GPUs by accuracy and serving
speed. This project asks whether that ranking still holds when the same
checkpoints run on analog in-memory-compute (IMC) hardware, where the error is
device noise, drift and ADC resolution rather than rounding.

- **Model:** Llama-3.2-1B
- **Formats:** BF16 (reference), RTN INT8 (per-channel, W8A16), AWQ W4
  (group 128, W4A16), FP8 block (128×128 weight blocks), RTN W4 (group 128,
  control for AWQ)
- **Track A (GPU):** vLLM systems benchmark (throughput, TPOT, TTFT, memory) and
  lm-eval accuracy (WikiText-2, ARC-Easy)
- **Track B (simulated analog):** WikiText-2 perplexity under
  [AIHWKit](https://github.com/IBM/aihwkit): a phase-change-memory (PCM) model
  at 1 s, 1 day and 1 year of drift, and a charge-domain proxy whose noise is
  grounded in published silicon (5–8 effective ADC bits). Plus diagnostics that
  locate where the analog error comes from: conductance use, per-layer output
  error, hidden-state error per block, one block / one sublayer analog at a
  time, and AWQ's channel scaling applied without quantization

## Headline results

- **The GPU ranking does not transfer to PCM.** RTN INT8 beats AWQ W4
  digitally (12.50 vs 15.01 token perplexity), but under drift AWQ W4 degrades
  far less: 26.5 vs 47.3 after 1 day, 46.7 vs 229 after 1 year. FP8 and INT8
  behave like BF16.
- **It is AWQ's channel scaling, not the 4-bit grid.** RTN W4 (same grid, no
  scaling) is the least robust format (435 after 1 year). Per-layer weight and
  output errors are the same for every format.
- **One layer decides.** The analog error is set in decoder block 1, where
  Llama forms its massive activations, and within it in `down_proj`: making
  only that layer analog costs BF16 1.53× perplexity and AWQ W4 1.03×. BF16
  with AWQ's `down_proj` scales folded in and nothing quantized is as robust
  as AWQ W4 (1.04× vs 1.05×).
- **On charge-domain hardware the ADC decides.** With silicon-grounded noise
  the GPU ranking holds at ≥ 7 effective ADC bits and flips at 6; published
  chips sit at about 6.5.
- **Systems (L4, vLLM, mean ± std over 3 launches × 5 runs):** INT8 and FP8
  throughput is level with BF16; the W4 formats are about 7% faster and halve
  single-request latency.

Full tables, interpretation and caveats: [`analysis/findings.md`](analysis/findings.md).
Every number: [`results/summary.csv`](results/summary.csv). Where each run's
raw results live: [`results/README.md`](results/README.md).

## Hardware and software

All runs used one NVIDIA L4 (24 GB) on a cloud VM with 16 vCPUs and 64 GB RAM.

| Environment | Purpose | Key versions |
|---|---|---|
| `.venv` | Track B | aihwkit 1.1.0 (Torch tiles), torch 2.13 (CUDA 12.9), transformers 5.20 |
| `.venv-gpu` | Track A serving and eval | vllm 0.31.0, lm-eval 0.4.13 |
| `.venv-quant` | Track A quantization | llmcompressor 0.14.0.1 |

`scripts/setup_vm.sh` builds all three. vLLM and llmcompressor need separate
environments because they pin different compressed-tensors versions.

## Reproducing

Llama-3.2-1B is a gated model: accept Meta's license on Hugging Face and place
the snapshot at `checkpoints/Llama-3.2-1B` (weights are not included here).

```bash
bash scripts/setup_vm.sh                 # build the three environments
bash scripts/run_track_a.sh              # quantize, benchmark and evaluate (all formats)
bash scripts/run_track_b.sh              # analog perplexity sweep (all checkpoints)
STATS=1 bash scripts/run_track_b.sh      # conductance stats    (also OUTERR=1, DEPTH=depth|blocks)
bash scripts/run_block1.sh               # block-1 mechanism: sublayer, scaling, alpha, massive
python analysis/collect_results.py       # rebuild results/summary.csv
```

Both runners take format names to run a subset:
`bf16 rtn_int8 awq_w4 fp8_block rtn_w4`. A full Track B sweep takes about
45 minutes per checkpoint on an L4.

Result JSONs written after commit `873870c` carry a `provenance` block (commit,
GPU, package versions, command line).

## Layout

```
scripts/quantize/       one llmcompressor script per format
scripts/eval_gpu/       vLLM systems benchmark, lm-eval accuracy
scripts/eval_aihwkit/   analog configs, mapping validation, perplexity under analog execution,
                        diagnostics (conductance_stats, output_error, depth_analysis,
                        block1_mechanism)
scripts/run_*.sh        end-to-end runners; sync_vm.sh copies code/results to and from the VM
analysis/               results collector and findings
results/README.md       index: which file holds which run
results/gpu/            Track A results per format
results/aihwkit/        Track B results and diagnostics per format, mapping validation
results/logs/           gzipped run logs
```

## License

Code is MIT-licensed (see [`LICENSE`](LICENSE)). Llama-3.2 is subject to the
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).
