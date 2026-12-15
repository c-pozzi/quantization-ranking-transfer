"""
Track A systems metrics for one checkpoint, served with vLLM (offline engine).

  throughput   N requests at once, fixed input/output length (ignore_eos):
               output tokens/s, total tokens/s, requests/s
  latency      TTFT ~ latency of a 1-token generation; TPOT = (t_out - t_1) / (out_len - 1),
               at batch size 1 and at a loaded batch size
  memory       model weight memory reported by vLLM at load time, checkpoint
               size on disk, and GPU memory in use after the runs (includes
               the preallocated KV cache, so it mostly reflects
               gpu_memory_utilization)

Prompts are random token ids so every format sees identical work. Prefix
caching is disabled. Results before commit 92b4185 (systems.json) ran with
vLLM's default prefix caching: their throughput is a first-time run and is
valid, but TTFT was measured on already-cached prompts (prefill skipped).

Repeats (for mean ± std): --runs repeats the throughput measurement inside one
engine; latency keeps every repetition (the reported value stays the median).
Run the script several times with --tag to also capture launch-to-launch
variance; each launch writes systems_<tag>.json, and
analysis/collect_results.py pools all repeats into mean ± std.
"""
import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# Keep the engine in-process so vLLM's "Model loading took X GiB" log line
# is visible to the handler below.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402


class _LoadMemCapture(logging.Handler):
    pattern = re.compile(r"Model loading took ([\d.]+) ?GiB")

    def __init__(self):
        super().__init__()
        self.gib = None

    def emit(self, record):
        m = self.pattern.search(record.getMessage())
        if m:
            self.gib = float(m.group(1))


def make_prompts(n, input_len, vocab_size, seed):
    rng = np.random.default_rng(seed)
    return [TokensPrompt(prompt_token_ids=rng.integers(100, vocab_size - 100, input_len).tolist())
            for _ in range(n)]


def timed_generate(llm, prompts, out_len):
    params = SamplingParams(max_tokens=out_len, min_tokens=out_len, ignore_eos=True, temperature=0.0)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    dt = time.perf_counter() - t0
    n_out = sum(len(o.outputs[0].token_ids) for o in outs)
    return dt, n_out


def latency(llm, prompts, out_len, reps):
    t1 = [timed_generate(llm, prompts, 1)[0] for _ in range(reps)]
    tn = [timed_generate(llm, prompts, out_len)[0] for _ in range(reps)]
    ttft, e2e = float(np.median(t1)), float(np.median(tn))
    return {"batch_size": len(prompts), "ttft_s": ttft, "e2e_s": e2e,
            "tpot_ms": 1e3 * (e2e - ttft) / (out_len - 1),
            "ttft_s_reps": t1, "e2e_s_reps": tn}


def gpu_mem_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])


def dir_size_gib(path):
    p = Path(path)
    if not p.exists():
        return None
    return sum(f.stat().st_size for f in p.rglob("*.safetensors")) / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint dir or HF id")
    ap.add_argument("--name", required=True, help="label, e.g. bf16 / rtn_int8 / awq_w4 / fp8_block")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "results/gpu"))
    ap.add_argument("--input_len", type=int, default=512)
    ap.add_argument("--output_len", type=int, default=128)
    ap.add_argument("--num_requests", type=int, default=256)
    ap.add_argument("--loaded_batch", type=int, default=32)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=1, help="throughput repeats in this engine")
    ap.add_argument("--tag", default="", help="write systems_<tag>.json (repeat launches)")
    args = ap.parse_args()

    cap = _LoadMemCapture()
    logging.getLogger("vllm").addHandler(cap)

    t0 = time.perf_counter()
    # Prefix caching off: the throughput repeats and the latency runs reuse the
    # same prompts, and a cached 512-token prefix would skip prefill (it
    # doubled throughput on repeats and hid prefill from TTFT).
    llm = LLM(model=args.model, max_model_len=args.input_len + args.output_len + 64,
              gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
              enable_prefix_caching=False)
    load_s = time.perf_counter() - t0
    vocab = llm.get_tokenizer().vocab_size

    # warmup
    timed_generate(llm, make_prompts(8, args.input_len, vocab, args.seed + 1), 16)

    prompts = make_prompts(args.num_requests, args.input_len, vocab, args.seed)
    runs = [timed_generate(llm, prompts, args.output_len) for _ in range(args.runs)]
    dt, n_out = runs[0]
    throughput = {
        "num_requests": args.num_requests, "input_len": args.input_len, "output_len": args.output_len,
        "elapsed_s": dt, "requests_per_s": args.num_requests / dt,
        "output_tokens_per_s": n_out / dt,
        "total_tokens_per_s": (n_out + args.num_requests * args.input_len) / dt,
        "output_tokens_per_s_runs": [n / t for t, n in runs],
    }

    lat = [latency(llm, prompts[:bs], args.output_len, args.reps) for bs in (1, args.loaded_batch)]

    res = {
        "name": args.name, "model": args.model,
        "load_s": load_s,
        # often null: vLLM reconfigures logging after the handler is attached;
        # analysis/collect_results.py falls back to logs/systems_<name>.log
        "weights_gib_vllm": cap.gib,
        "checkpoint_gib_disk": dir_size_gib(args.model),
        "gpu_mem_used_mib_after": gpu_mem_used_mib(),
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "provenance": provenance(),
        "throughput": throughput,
        "latency": lat,
    }
    out = Path(args.out_dir) / args.name / (f"systems_{args.tag}.json" if args.tag else "systems.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
