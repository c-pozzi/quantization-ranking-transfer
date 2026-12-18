# Results

All results from the project's runs on the L4 VM, one folder per format:
`bf16`, `rtn_int8`, `awq_w4`, `fp8_block`, `rtn_w4`.

- [`summary.csv`](summary.csv) collects every number in long format,
  rebuilt by `python analysis/collect_results.py`.
- [`../analysis/findings.md`](../analysis/findings.md) explains what the
  numbers mean.
- JSONs written after commit `873870c` carry a `provenance` block: commit,
  GPU, package versions and command line.

## Track A: GPU (`gpu/<format>/`)

| File | Run | Script |
|---|---|---|
| `systems.json` | vLLM systems benchmark, single run: throughput, TPOT, TTFT, memory | `scripts/eval_gpu/bench_systems.py` |
| `systems_r1.json` … `systems_r3.json` | 3 launches × 5 runs with prefix caching off. Pooled as mean ± std in `summary.csv` (setup `vllm_l4_repeats`) | `SYSTEMS_REPEATS=3 bash scripts/run_track_a.sh` |
| `lm_eval/…/results_*.json` | lm-eval accuracy (WikiText-2, ARC-Easy) | `scripts/eval_gpu/eval_accuracy.sh` |

## Track B: simulated analog (`aihwkit/<format>/`)

| File | Run | Script |
|---|---|---|
| `analog.json` | WikiText-2 perplexity per analog setup and seed. Setups: `digital`, `ideal`, `pcm_1s` / `pcm_1d` / `pcm_1y` (PCM drift), `cd_adc{N}_w{S}` (charge-domain sweep with N ADC bits and weight noise S), and `cd_adc{6,8,10}` (earlier placeholder sweep) | `scripts/eval_aihwkit/eval_analog.py` |
| `conductance.json` | Conductance-use histograms and weight-domain PCM error | `conductance_stats.py` (`STATS=1`) |
| `output_error.json` | Activation-weighted PCM error per layer | `output_error.py` (`OUTERR=1`) |
| `depth.json` | `depth_pcm_1d`: hidden-state error after each block. `blocks_pcm_1d`: one block analog at a time | `depth_analysis.py` (`DEPTH=depth` / `blocks`) |
| `block1.json` | Block-1 mechanism. `sublayer_pcm_1d`: one sublayer analog. `scaling_pcm_1d`: AWQ's scales folded into BF16, no quantization. `alpha_<group>_pcm_1d`: dose-response in α. `massive`: error on massive vs other coordinates | `block1_mechanism.py` (`scripts/run_block1.sh`) |

`aihwkit/mapping_validation.json` holds the simulator mapping checks, run
once before the sweeps (`validate_mapping.py`).

## Logs (`logs/`)

Gzipped logs of every run, named `<experiment>_<format>.log.gz`.
`queue.log.gz` and `block1_queue.log.gz` are the logs of the job queues.

## Not here

- **`encharge/`** is reserved for Track C (EnCharge hardware). Only
  normalized ratios may go there; absolute values and hardware specs stay out.
- Model checkpoints are not included (see the main README).
