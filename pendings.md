# Pendings / status

Last updated: 2026-11-02. Next milestones: **Nov 6** map of the field finished;
**Nov 9** midpoint check-in (taxonomy of approaches + first comparison results).

Where things live:
- `analysis/findings.md`: what the results mean (findings, caveats, hypotheses, log)
- `results/summary.csv`: every number (`python analysis/collect_results.py`)
- this file: status, next steps, how to resume
- Literature map (Claude Doc): https://claude.ai/artifact/DoZ4i16bWKtnZNEgRiGKun

## Where things stand

| Item | Status |
|---|---|
| Track A: quantize → vLLM systems → lm-eval accuracy, all formats | ✅ done |
| AWQ sanity check (vs plain RTN W4) | ✅ AWQ helps; 4-bit loss is intrinsic on 1B |
| Track B mapping validation (6 layers, stand-in quantizers) | ✅ done |
| Track B perplexity sweep: BF16, RTN INT8, AWQ W4, FP8 | ✅ done (3 seeds, 8 setups each) |
| Track B RTN W4 control | ⬜ skipped for time; **needed** to explain AWQ's robustness |
| Literature map | 🟡 drafted (22 refs); waiting for your review |
| Cross-track comparison tables/plots (`analysis/`) | ⬜ not started (input: `results/summary.csv`) |
| Midpoint check-in material | ⬜ format to decide |
| Track C (EnCharge hardware) | ⬜ later; only ratios to RTN go in `results/encharge/` |

**Headline result:** the GPU ranking does not transfer to PCM. RTN INT8 beats
AWQ W4 digitally (12.50 vs 15.01 ppl), but AWQ W4 degrades far less under drift
(1 day: 26.5 vs 47.3; 1 year: 46.7 vs 229). FP8 and RTN INT8 behave like BF16.
Details in `analysis/findings.md`.

## Next steps (in order)

1. **Cross-track comparison** (no VM): ranking per setup, where it flips; plots
   of ppl vs PCM drift time and vs ADC bits, one line per format. Answers Q1.
2. **Literature map**: your review → revise. Check the EnCharge wording
   (public info only) and whether our own validation finding belongs there.
3. **Midpoint check-in material** (Nov 9): taxonomy + Track A table + Track B
   comparison + caveats. Decide the format (slides / short report).
4. **Speed up `eval_analog.py` before the next Track B run**: program once per
   seed and reuse it across PCM drift times (1 s / 1 d / 1 y) and across ADC
   settings (weights identical, ADC applies at read time). ~45 → ~20 min per
   checkpoint. Then run **RTN W4** (`bash scripts/run_track_b.sh rtn_w4`).
5. **Explain AWQ's robustness**: RTN W4 result + per-row conductance
   histograms of AWQ W4 vs RTN W4 (hypotheses in `analysis/findings.md`).
6. **Ground the charge-domain proxy's weight noise** in the Verma papers
   (currently 0.1 × PCM programming noise, a placeholder; Torch tiles don't
   support `forward.w_noise`).
7. Optional: rerun the mapping layer checks on the real checkpoints (loader:
   `eval_analog.load_model`).
8. Optional: FP8 variant that runs true W8A8 on the L4 (`FP8_DYNAMIC`); on the
   L4, FP8 block runs weight-only (Marlin).
9. Track C planning with EnCharge (Nov 20): which checkpoints, ratios to RTN.
10. Optional (Dec 4): BitNet b1.58 2B4T, per-layer sensitivity.
11. Housekeeping: replace `[UNI]` in the proposal; decide on a GitHub remote
    (keep EnCharge material out); delete the Cloud NAT at project end.

## Provenance notes

- From commit `873870c` on, every result JSON carries a `provenance` block
  (commit, dirty flag, UTC time, host, GPU, package versions, argv).
- Earlier results have none. Their code: Track A and mapping validation
  `3ec49ca`; Track B BF16 `14931ba`; Track B RTN INT8 / AWQ W4 / FP8 `8964db6`.
- VM logs are backed up gzipped in `results/logs/` by `sync_vm.sh pull`.

## Environment / how to resume

**VM**: `sllm-l4` (g2-standard-16, 1× L4, 62 GB RAM, standard pricing), project
`my-project-sllm-course`, zone `us-central1-a`, billed to the education billing
account. Currently **stopped**.

```bash
# gcloud must be logged in as clr2197@columbia.edu. Columbia sessions expire
# every few days; refresh with --force (plain login reuses the dead token):
gcloud auth login clr2197@columbia.edu --force

gcloud compute instances start sllm-l4 --zone=us-central1-a --project=my-project-sllm-course
gcloud compute instances stop  sllm-l4 --zone=us-central1-a --project=my-project-sllm-course

ssh sllm-l4                         # ~/.ssh/config entry tunnels through IAP
bash scripts/sync_vm.sh push        # local code -> VM (writes CODE_VERSION)
bash scripts/sync_vm.sh pull        # VM results/ + logs/ -> local
python analysis/collect_results.py  # refresh results/summary.csv
```

- **Start can fail with STOCKOUT** (no L4 free in the zone). Retrying every
  10 min worked on the first retry on 2026-11-02. Moving zones means a disk
  snapshot + a NAT in the new region.
- No public IP (Columbia org policy). Egress via Cloud NAT `sllm-nat` / router
  `sllm-router` (us-central1). **The NAT bills even when the VM is stopped**;
  delete at project end:
  `gcloud compute routers delete sllm-router --region=us-central1 --project=my-project-sllm-course`
- Long runs: start on the VM with `setsid nohup … &` (survives disconnects).
  Local watchers pause if the laptop sleeps; block sleep for the run with
  `systemd-inhibit --what=sleep:idle:handle-lid-switch --why=... sleep <seconds>`.

**Envs on the VM** (`scripts/setup_vm.sh` rebuilds all three):

| env | purpose | key versions |
|---|---|---|
| `.venv` | Track B | aihwkit 1.1.0 (Torch tiles only), torch 2.13 cu129, compressed-tensors 0.19, transformers 5.20 |
| `.venv-gpu` | Track A serving/eval | vllm 0.31.0, compressed-tensors 0.17.0, lm-eval 0.4.13 |
| `.venv-quant` | Track A quantization | llmcompressor 0.14.0.1, compressed-tensors 0.19 |

**On the VM, not in git**: `checkpoints/` (base model symlink + all quantized
checkpoints, including RTN W4), `logs/` (backed up in `results/logs/`).

**Runners**: `scripts/run_track_a.sh [names]`, `scripts/run_track_b.sh [names]`
(names: bf16 rtn_int8 awq_w4 fp8_block rtn_w4).

**Gotchas found**
- aihwkit C++ tiles are broken with current torch → `TorchInferenceRPUConfig` only.
- llmcompressor `W8A16` preset = group-128, not per-channel → RTN script uses an explicit channel scheme.
- AIHWKit PCM keeps ~9 fp32 copies per weight → program tile by tile on the GPU, freeing buffers (`eval_analog.program_tilewise`).
- compressed-tensors models ignore `.to(device)` → `eval_analog.load_model` copies dequantized weights into a fresh model.
- vLLM 0.31 and llmcompressor can't share an env (compressed-tensors pin).
- The DL image lacks `python3.10-venv`, `python3.10-dev`, `g++` (setup script installs them).
- `pgrep -f`/`pkill -f` over ssh match their own command line; use a `[x]yz` pattern.
