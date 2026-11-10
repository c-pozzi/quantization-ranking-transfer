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
  at 1 s, 1 day and 1 year of drift, and a charge-domain proxy at 6, 8 and
  10-bit ADC resolution, 3 noise seeds each

## Headline result

The GPU ranking does not transfer to PCM. RTN INT8 beats AWQ W4 digitally
(12.50 vs 15.01 token perplexity), but under drift AWQ W4 degrades far less:
26.5 vs 47.3 after 1 day, 46.7 vs 229 after 1 year. Under the charge-domain
proxy the GPU ranking holds at 8 and 10 ADC bits and flips at 6. Whether AWQ's
robustness comes from the 4-bit grid or from AWQ's channel scaling is still
open; the RTN W4 control in Track B will separate the two.

Full tables, interpretation and caveats: [`analysis/findings.md`](analysis/findings.md).
Every number: [`results/summary.csv`](results/summary.csv).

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
scripts/eval_aihwkit/   analog configs, mapping validation, perplexity under analog execution
scripts/run_track_*.sh  end-to-end runners
analysis/               results collector and findings
results/gpu/            Track A results per format
results/aihwkit/        Track B results per format, mapping validation
results/logs/           gzipped run logs
```

## License

Code is MIT-licensed (see [`LICENSE`](LICENSE)). Llama-3.2 is subject to the
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/).
