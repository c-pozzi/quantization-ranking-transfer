"""
Validate how quantized weights are represented in AIHWKit before trusting any
Track B results (professor feedback: the simulator does not preserve each
format's scaling automatically).

For each format (RTN INT8 per-channel, W4 group-128, FP8 block-128) and a few
real Llama-3.2-1B layers, the dequantized weights are mapped onto analog tiles
and we check:

  1. storage     ideal tile returns exactly the quantized weights
  2. grid        read-back weights still lie on the format's quantization grid
  3. ideal_out   ideal-tile output equals digital output on real activations
  4. range_used  fraction of the per-channel conductance range each
                 quantization group actually uses (tile scaling is per output
                 channel, not per group/block)
  5. prog_noise  PCM programming noise: relative weight error, and the fraction
                 of weights pushed to a different grid level
  6. adc         charge-domain proxy output error from ADC/DAC alone

With --timing {digital,ideal,pcm} it instead runs one full-model phase per
process (conversion time, forward latency, peak memory); run digital first so
ideal can compare logits against it.

Note: W4 here is the AWQ *grid* (symmetric int4, group 128) without AWQ's
activation-aware channel scaling. Rerun on the real llm-compressor checkpoints
once they exist.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from aihwkit.nn.conversion import convert_to_analog

from rpu_configs import charge_domain_config, ideal_config, pcm_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402

TEXT = (
    "The tower is 324 metres tall, about the same height as an 81-storey building, "
    "and the tallest structure in Paris. Its base is square, measuring 125 metres on "
    "each side. During its construction, the Eiffel Tower surpassed the Washington "
    "Monument to become the tallest man-made structure in the world, a title it held "
    "for 41 years until the Chrysler Building in New York City was finished in 1930. "
    "It was the first structure to reach a height of 300 metres. Due to the addition "
    "of a broadcasting aerial at the top of the tower in 1957, it is now taller than "
    "the Chrysler Building by 5.2 metres. Excluding transmitters, the Eiffel Tower is "
    "the second tallest free-standing structure in France after the Millau Viaduct."
)

LAYERS = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.15.self_attn.q_proj",
    "model.layers.15.mlp.gate_proj",
    "model.layers.15.mlp.down_proj",
]


# ---------------------------------------------------------------- quantizers
# Each returns (dequantized weight, requant fn that snaps a tensor to the same
# grid with the same scales, per-element group abs-max used for range_used).

def quant_rtn_int8(w):
    s = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
    requant = lambda x: torch.round(x / s).clamp(-128, 127) * s
    return requant(w), requant, w.abs().amax(1, keepdim=True).expand_as(w)


def quant_w4_g128(w, group=128):
    out, inp = w.shape
    g = w.reshape(out, inp // group, group)
    amax = g.abs().amax(2, keepdim=True)
    s = (amax / 7).clamp_min(1e-12)

    def requant(x):
        xg = x.reshape(out, inp // group, group)
        return (torch.round(xg / s).clamp(-8, 7) * s).reshape(out, inp)

    return requant(w), requant, amax.expand_as(g).reshape(out, inp)


def quant_fp8_block(w, block=128):
    out, inp = w.shape
    b = w.reshape(out // block, block, inp // block, block)
    amax = b.abs().amax((1, 3), keepdim=True)
    s = (amax / 448).clamp_min(1e-12)

    def requant(x):
        xb = x.reshape(out // block, block, inp // block, block)
        return ((xb / s).to(torch.float8_e4m3fn).float() * s).reshape(out, inp)

    # Range used is per row: the row's slice of each block vs the row abs-max.
    seg = w.reshape(out, inp // block, block).abs().amax(2, keepdim=True)
    return requant(w), requant, seg.expand(out, inp // block, block).reshape(out, inp)


FORMATS = {"rtn_int8": quant_rtn_int8, "w4_g128": quant_w4_g128, "fp8_block": quant_fp8_block}


# ------------------------------------------------------------------- helpers

def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def to_analog(weight, cfg):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    lin.weight.data.copy_(weight)
    m = convert_to_analog(nn.Sequential(lin), cfg)
    m.eval()
    return m


def capture_inputs(model, tok, names):
    acts, hooks = {}, []
    mods = dict(model.named_modules())
    for n in names:
        hooks.append(mods[n].register_forward_hook(
            lambda _m, inp, _o, n=n: acts.__setitem__(n, inp[0].detach()[0])))
    with torch.no_grad():
        model(**tok(TEXT, return_tensors="pt"))
    for h in hooks:
        h.remove()
    return acts


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ----------------------------------------------------------- layer checks

def validate_layer(w, x):
    y_fp = x @ w.T
    res = {}
    for fmt, qfn in FORMATS.items():
        wq, requant, group_amax = qfn(w)
        y_q = x @ wq.T
        r = {"quant_out_rel_err_vs_fp": rel(y_q, y_fp)}

        m = to_analog(wq, ideal_config())
        w_back, _ = m[0].get_weights()
        r["storage_max_abs_err"] = (w_back - wq).abs().max().item()
        r["grid_mismatch_frac"] = (requant(w_back) != wq).float().mean().item()
        with torch.no_grad():
            r["ideal_out_rel_err"] = rel(m(x), y_q)

        row_amax = w.abs().amax(1, keepdim=True)
        used = (group_amax / row_amax)
        r["range_used_median"] = used.median().item()
        r["range_used_p10"] = used.flatten().kthvalue(max(1, used.numel() // 10)).values.item()

        m = to_analog(wq, pcm_config(read_noise=False, drift=False, io_noise=False))
        m.drift_analog_weights(0.0)
        w_prog, _ = m[0].get_weights()
        r["prog_noise_weight_rel_err"] = rel(w_prog, wq)
        r["prog_noise_level_flip_frac"] = (requant(w_prog) != wq).float().mean().item()
        with torch.no_grad():
            r["prog_noise_out_rel_err"] = rel(m(x), y_q)

        for bits in (6, 8, 10):
            m = to_analog(wq, charge_domain_config(adc_bits=bits, dac_bits=8, weight_noise_scale=0.0))
            with torch.no_grad():
                r[f"adc{bits}_out_rel_err"] = rel(m(x), y_q)

        res[fmt] = r
    return res


# ------------------------------------------------------------------ timing

def time_forward(model, inputs, reps=3):
    with torch.no_grad():
        model(**inputs)  # warmup
        t0 = time.perf_counter()
        for _ in range(reps):
            out = model(**inputs)
    return (time.perf_counter() - t0) / reps, out.logits


def timing(model_id, tok, n_tokens, phase):
    """One phase per process so only one model copy is resident.
    phase: digital | ideal (convert + compare logits) | pcm (program, drift 1 day).
    pcm needs ~45 GB RAM on Llama-3.2-1B: the PCM tiles keep ~9 fp32 copies per
    weight, and fp16 tiles fail in aihwkit 1.1.0 drift compensation."""
    inputs = tok(TEXT, return_tensors="pt", truncation=True, max_length=n_tokens)
    res = {"n_tokens": inputs["input_ids"].shape[1]}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    res["load_rss_gb"] = peak_rss_gb()
    if phase == "digital":
        res["forward_s"], logits = time_forward(model, inputs)
    else:
        cfg = ideal_config() if phase == "ideal" else pcm_config()
        t0 = time.perf_counter()
        model = convert_to_analog(model, cfg, exclude_modules=["lm_head"], inplace=True).eval()
        res["convert_s"] = time.perf_counter() - t0
        res["convert_rss_gb"] = peak_rss_gb()
        if phase == "pcm":
            t0 = time.perf_counter()
            model.drift_analog_weights(86400.0)
            res["program_drift_s"] = time.perf_counter() - t0
        res["forward_s"], logits = time_forward(model, inputs)
    res["ppl"] = ppl(logits, inputs["input_ids"])
    res["peak_rss_gb"] = peak_rss_gb()
    torch.save(logits, Path(__file__).parent / f".logits_{phase}.pt")
    return res


def ppl(logits, ids):
    loss = nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
    return torch.exp(loss).item()


# -------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "results/aihwkit/mapping_validation.json"))
    ap.add_argument("--timing", choices=["digital", "ideal", "pcm"], default=None,
                    help="run one full-model timing phase instead of the layer checks")
    ap.add_argument("--n_tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() else {}

    if args.timing:
        results.setdefault("timing", {})[args.timing] = timing(args.model_id, tok, args.n_tokens, args.timing)
        results["timing"][args.timing]["provenance"] = provenance()
        if args.timing == "ideal" and (Path(__file__).parent / ".logits_digital.pt").exists():
            fp = torch.load(Path(__file__).parent / ".logits_digital.pt")
            ideal = torch.load(Path(__file__).parent / ".logits_ideal.pt")
            results["timing"]["ideal"]["logits_max_abs_err_vs_digital"] = (ideal - fp).abs().max().item()
        out.write_text(json.dumps(results, indent=2))
        print(json.dumps(results["timing"][args.timing], indent=2))
        return

    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32).eval()
    acts = capture_inputs(model, tok, LAYERS)
    mods = dict(model.named_modules())
    weights = {n: mods[n].weight.detach().clone() for n in LAYERS}
    del model, mods

    results["layers_provenance"] = provenance()
    results["layers"] = {}
    for n in LAYERS:
        t0 = time.perf_counter()
        results["layers"][n] = validate_layer(weights[n], acts[n])
        print(f"{n}  shape={tuple(weights[n].shape)}  {time.perf_counter() - t0:.1f}s", flush=True)

    out.write_text(json.dumps(results, indent=2))
    summarize(results)
    print(f"\nwrote {args.out}")


def summarize(results):
    keys = ["storage_max_abs_err", "grid_mismatch_frac", "ideal_out_rel_err",
            "range_used_median", "range_used_p10", "prog_noise_weight_rel_err",
            "prog_noise_level_flip_frac", "prog_noise_out_rel_err",
            "adc6_out_rel_err", "adc8_out_rel_err", "adc10_out_rel_err", "quant_out_rel_err_vs_fp"]
    layers = results["layers"]
    print(f"\n{'mean over layers':30s}" + "".join(f"{f:>12s}" for f in FORMATS))
    for k in keys:
        vals = [sum(layers[l][f][k] for l in layers) / len(layers) for f in FORMATS]
        print(f"{k:30s}" + "".join(f"{v:12.3g}" for v in vals))
    for phase, t in results.get("timing", {}).items():
        print(f"\ntiming[{phase}]: " + ", ".join(f"{k}={v:.4g}" for k, v in t.items()))

if __name__ == "__main__":
    main()
