# Pendings / status

Last updated: 2026-10-30. Next milestone: **Nov 9**: literature map, RTN + AWQ on
Llama-3.2-1B in both public tracks, validated simulator mapping, initial
throughput/memory results.

## Where things stand

| Item | Status |
|---|---|
| Track A pipeline (quantize → vLLM systems → lm-eval accuracy) | ✅ done, all formats run |
| AWQ sanity check (vs plain RTN W4) | ✅ AWQ helps; drop is intrinsic to 4-bit on 1B |
| Track B mapping validation (6 real layers, stand-in quantizers) | ✅ done on laptop |
| Track B full-model PCM timing | ⬜ needs ~45 GB RAM; never completed (laptop OOM) |
| Track B perplexity eval (`eval_analog.py`) | 🟡 smoke test done: digital = ideal (ppl 14.352, exact) ✅; PCM 1 day ppl 47.83 (1 seed). Works (peak RAM 16.7 GB, eval on GPU 5 s) but PCM programming takes 21 min per config, too slow for the full sweep |
| Literature map | ⬜ not started |
| Cross-track analysis / plots (`analysis/`) | ⬜ not started |
| Track C (EnCharge hardware) | ⬜ later; only normalized ratios go in `results/encharge/` |

## Track A results (L4, vLLM 0.31)

| | Wiki word ppl ↓ | ARC-Easy ↑ | Weights GiB | TPOT bs1 ms | TPOT bs32 ms | TTFT bs1 ms | out tok/s (256 req) |
|---|---|---|---|---|---|---|---|
| BF16 | 12.89 | 66.5% | 2.32 | 10.32 | 13.96 | 15.7 | 3118 |
| RTN INT8 (per-channel) | 12.92 | 66.5% | 1.41 | 6.62 | 9.85 | 11.6 | 3004 |
| AWQ W4 g128 | 15.19 | 63.0% | 0.98 | 4.82 | 8.17 | 10.9 | 3160 |
| RTN W4 g128 (AWQ control) | 16.22 | 61.4% | — | — | — | — | — |
| FP8 block | 12.97 | 66.4% | 1.43 | 6.64 | 9.91 | 11.9 | 2985 |

Raw JSON: `results/gpu/<name>/systems.json`, `results/gpu/<name>/lm_eval/`.
Weight GiB come from vLLM's "Model loading took X GiB" log line (see pending #2).

## Track B mapping validation findings (`results/aihwkit/mapping_validation.json`)

- Mapping is mechanically correct: ideal tiles store weights exactly, keep each
  format's grid, and match digital output (per layer ~3e-7; full model logits
  4e-5, identical ppl).
- **AIHWKit noise is format-blind**: tiles normalize each output row to full
  range, so PCM programming noise gives ~5% output error for every format.
  It moves 83% of INT8 weights and 74% of FP8 weights to a different grid
  level, but only 4% of W4. This could favor W4 vs the GPU ranking. Must be
  stated as a consequence of the mapping.
- **Per-group/block scales are not represented**: W4/FP8 groups use a median
  71% of the row's conductance range (10th pct 54%).
- **ADC dominates at ≤8 bits**: 8-bit ADC adds ~3% output error, more than
  INT8 (0.6%) or FP8 (1.4%) quantization error.
- Ideal-tile full model: 11 s convert, forward 1.4× slower than digital.

## Pending tasks (roughly in order)

1. **Speed up PCM programming in `eval_analog.py`, then run the full sweep.**
   Smoke test (BF16, 8 windows × 512 tokens, 1 seed):
   digital 14.352 | ideal 14.352 (exact) | **pcm_1d 47.83** (3.3× worse).
   Times: ideal build 14 s; **pcm_1d build 1,244 s** (tile-by-tile programming
   on CPU, ~3,700 tiles of 512×512), eval 5 s on GPU; peak RAM 16.7 GB. Memory
   fix works; speed is the blocker (full sweep = 5 models × 6 noisy configs ×
   3 seeds). Likely causes: `gc.collect()` after every tile in
   `program_tilewise`, and programming on CPU. Try: gc every ~100 tiles; move
   each tile to CUDA before `drift_weights`; print progress. Also sanity-check
   the PCM degradation level (47.8 ppl after 1 day with global drift
   compensation) against AIHWKit LLM results in the literature.
   Rerun:
   `cd scripts/eval_aihwkit && ../../.venv/bin/python eval_analog.py --model ../../checkpoints/Llama-3.2-1B --name smoke_bf16 --configs digital ideal pcm_1d --seeds 1 --n_windows 8 --out_dir /tmp/smoke`
   Then run all configs for bf16, rtn_int8, awq_w4, fp8_block (and rtn_w4).
2. **Fix weight-memory capture in `bench_systems.py`**: `weights_gib_vllm` is null
   because vLLM reconfigures logging after our handler is attached. Parse
   `logs/systems_<name>.log` instead, or attach the handler after import.
3. **FP8 caveat**: on the L4, vLLM ran FP8 block through
   `MarlinFP8ScaledMMLinearKernel` (weight-only; activations not quantized).
   Block-scaled FP8 GEMM needs Hopper. Option: add an `FP8_DYNAMIC`
   (per-channel) variant that runs natively on the L4.
4. **Full-model PCM timing on the VM** (62 GB RAM):
   `validate_mapping.py --timing pcm` (after `--timing digital` / `ideal`).
5. Validation used stand-in quantizers; optionally rerun the layer checks on
   the real checkpoints (loader in `eval_analog.load_model`).
6. Justify the charge-domain proxy's `weight_noise_scale=0.1` (static weight
   error modeled as scaled PCM programming noise; Torch tiles don't support
   `forward.w_noise`).
7. Validation used a single noise seed; add seeds for the final numbers.
8. Literature map (Nov 9).
9. Cross-track ranking tables/plots in `analysis/`.
10. Proposal: replace the remaining `[UNI]` placeholder (professor feedback).
11. Git: local only (`master`, no remote). If a GitHub remote is added, keep
    all EnCharge material out of it.

## Environment / how to resume

**VM**: `sllm-l4` (g2-standard-16, 1× L4, 62 GB RAM, standard pricing), project
`my-project-sllm-course`, zone `us-central1-a`, billed to the education
billing account. gcloud must be logged in as **clr2197@columbia.edu**.

```bash
# start / stop (stop whenever idle: a running VM bills hourly)
gcloud compute instances start sllm-l4 --zone=us-central1-a --project=my-project-sllm-course
gcloud compute instances stop  sllm-l4 --zone=us-central1-a --project=my-project-sllm-course

ssh sllm-l4                         # ~/.ssh/config entry tunnels through IAP
bash scripts/sync_vm.sh push        # local code -> VM (~/finalProject)
bash scripts/sync_vm.sh pull        # VM results/ -> local
```

- No public IP (Columbia org policy). Internet egress via Cloud NAT
  `sllm-nat` / router `sllm-router` (us-central1). **The NAT bills even when the
  VM is stopped**; delete at project end:
  `gcloud compute routers delete sllm-router --region=us-central1 --project=my-project-sllm-course`
- If L4 stocks out on start, try again later or recreate in another zone (also
  needs a NAT in that region). Spot was preempted within seconds; don't use it.

**Envs on the VM** (`scripts/setup_vm.sh` rebuilds all three):

| env | purpose | key versions |
|---|---|---|
| `.venv` | Track B | aihwkit 1.1.0 (Torch tiles only), torch 2.13 cu129, compressed-tensors 0.19 |
| `.venv-gpu` | Track A serving/eval | vllm 0.31.0, compressed-tensors 0.17.0, lm-eval 0.4.13 |
| `.venv-quant` | Track A quantization | llmcompressor 0.14.0.1, compressed-tensors 0.19 |

vLLM 0.31 and llmcompressor can't share an env (compressed-tensors pin). The DL
image lacks `python3.10-venv`, `python3.10-dev`, `g++` (setup script installs them).

**On the VM, not in git**: `checkpoints/` (base model symlink + all quantized
checkpoints), `logs/`. Llama-3.2-1B was copied from the laptop HF cache (no HF
token on the VM).

**Laptop**: `.venv` (CPU torch + aihwkit 1.1.0) works for small Track B tests;
full-model PCM does not fit in laptop RAM.

**Gotchas found**
- aihwkit C++ tiles (`InferenceRPUConfig`) are broken with current torch → use `TorchInferenceRPUConfig`.
- llmcompressor `W8A16` preset = group-128, not per-channel → RTN script uses an explicit channel scheme.
- AIHWKit PCM keeps ~9 fp32 copies per weight; fp16 tiles crash in drift compensation.
