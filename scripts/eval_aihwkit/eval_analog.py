"""
Track B: WikiText-2 perplexity of one checkpoint under AIHWKit analog configs.

  digital        no analog conversion (reference on the same token windows)
  ideal          analog tiles, perfect MVM, no device noise (must equal digital)
  pcm_1s/1d/1y   PCM preset, programmed then drifted to t (global drift compensation)
  cd_adc6/8/10   charge-domain proxy: no drift, low static weight error, N-bit ADC

Charge-domain sweep (opt-in): cd_adc<B>_w<S> = N-bit ADC with weight-noise
scale S (multiplier on PCM programming noise; cd_adc<B> means S = 0.1, about
0.1-0.4% of full scale per weight). Published silicon (Jia ISSCC'21, CAP-RAM,
PICO-RAM, MOM-cap mismatch data) puts per-weight error at about 0.05% / 0.5% /
1.2% of full scale (low / central / high; S ~ 0.02 / 0.2 / 0.5) and the ADC at
about 5-7.5 effective bits (ideal-ADC equivalent).

Ablations (not in the default sweep; pass with --configs). One PCM error source
each, everything else ideal, to see which one a format is robust to:
  pcm_prog       programming noise only (no read noise, drift, DAC/ADC/out noise)
  pcm_drift_1d   drift only, at 1 day, with global drift compensation
  pcm_drift_1y   drift only, at 1 year, with global drift compensation
  pcm_io         PCM periphery only: 7-bit DAC, 9-bit ADC, output noise 0.04

Quantized checkpoints are loaded decompressed (dense dequantized weights), so
the tiles receive exactly the values on each format's grid; see
validate_mapping.py for what the per-row tile scaling does to them. Activation
quantization (FP8 block's A8) is not modeled: AIHWKit's DAC replaces it.

Memory: PCM programming keeps ~9 fp32 copies per weight. Tiles are programmed
one at a time on CPU and their programming-only buffers are freed right away,
so the programmed model fits on the GPU for evaluation.
"""
import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig
from aihwkit.nn.conversion import convert_to_analog

from rpu_configs import charge_domain_config, ideal_config, pcm_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402

T_DRIFT = {"pcm_1s": 1.0, "pcm_1d": 86400.0, "pcm_1y": 3.15e7}
ADC = {"cd_adc6": 6, "cd_adc8": 8, "cd_adc10": 10}
ABLATIONS = {  # name: (pcm_config kwargs, t_inference)
    "pcm_prog": (dict(read_noise=False, drift=False, io_noise=False), 0.0),
    "pcm_drift_1d": (dict(prog_noise=False, read_noise=False, io_noise=False), 86400.0),
    "pcm_drift_1y": (dict(prog_noise=False, read_noise=False, io_noise=False), 3.15e7),
    "pcm_io": (dict(prog_noise=False, read_noise=False, drift=False), 0.0),
}
ALL_CONFIGS = ["digital", "ideal", *T_DRIFT, *ADC]
NOISY = set(T_DRIFT) | set(ADC) | set(ABLATIONS)
CD_SWEEP = re.compile(r"cd_adc(\d+)_w(\d+(?:\.\d+)?)$")


def config_name(name):
    if name in ALL_CONFIGS or name in ABLATIONS or CD_SWEEP.match(name):
        return name
    raise argparse.ArgumentTypeError(f"unknown config {name}")


def is_noisy(name):
    return name in NOISY or bool(CD_SWEEP.match(name))
PROGRAM_ONLY_BUFFERS = ("reference_combined_weights", "programmed_weights",
                        "drift_noise_parameters", "drift_readout_tensor")


QUANT_PARAM_SUFFIXES = ("weight_scale", "weight_shape", "weight_zero_point", "weight_g_idx",
                        "input_scale", "input_zero_point")


def load_model(path):
    """Plain fp32 HF model. Quantized checkpoints are dequantized, then their
    weights are copied into a fresh model: the compressed-tensors model keeps
    its weights on CPU and ignores .to(device)."""
    cfg = AutoConfig.from_pretrained(path)
    if not getattr(cfg, "quantization_config", None):
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    q = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, quantization_config=CompressedTensorsConfig(dequantize=True))
    state = {k: v.detach().to("cpu", torch.float32).clone() for k, v in q.state_dict().items()
             if not k.endswith(QUANT_PARAM_SUFFIXES)}
    del q
    del cfg.quantization_config
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied to embed_tokens
    assert not missing and not unexpected, (missing, unexpected)
    model.tie_weights()
    return model.eval()


def windows(tok, n, seq_len):
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    assert ids.numel() >= n * seq_len, f"only {ids.numel()} tokens"
    return ids[: n * seq_len].view(n, seq_len)


@torch.no_grad()
def perplexity(model, ids, device, batch):
    nll, count = 0.0, 0
    for i in range(0, len(ids), batch):
        x = ids[i:i + batch].to(device)
        logits = model(x).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        nll += loss.item()
        count += x[:, 1:].numel()
    return float(torch.exp(torch.tensor(nll / count)))


def program_tilewise(model, t_inference, gc_every=200):
    """drift_analog_weights(t), one tile at a time, freeing programming buffers."""
    tiles = list(model.analog_tiles())
    t0 = time.perf_counter()
    for i, tile in enumerate(tiles, 1):
        tile.drift_weights(t_inference)
        for name in PROGRAM_ONLY_BUFFERS:
            if hasattr(tile, name):
                setattr(tile, name, None)
        if i % gc_every == 0 or i == len(tiles):
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  programmed {i}/{len(tiles)} tiles  {time.perf_counter() - t0:.0f}s", flush=True)


def build(path, cfg_name, seed, device):
    """Convert on CPU, then move to `device` before programming: the unprogrammed
    analog model fits on the L4, and programming on the GPU is much faster."""
    model = load_model(path)
    if cfg_name == "digital":
        return model
    if cfg_name == "ideal":
        cfg = ideal_config()
    elif cfg_name in T_DRIFT:
        cfg = pcm_config()
    elif cfg_name in ABLATIONS:
        cfg = pcm_config(**ABLATIONS[cfg_name][0])
    else:
        m = CD_SWEEP.match(cfg_name)
        cfg = (charge_domain_config(adc_bits=int(m[1]), weight_noise_scale=float(m[2])) if m
               else charge_domain_config(adc_bits=ADC[cfg_name]))
    model = convert_to_analog(model, cfg, exclude_modules=["lm_head"], inplace=True).eval()
    model.to(device)
    if is_noisy(cfg_name):
        torch.manual_seed(seed)
        t = ABLATIONS[cfg_name][1] if cfg_name in ABLATIONS else T_DRIFT.get(cfg_name, 0.0)
        program_tilewise(model, t)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--configs", nargs="+", default=ALL_CONFIGS, type=config_name)
    ap.add_argument("--seeds", type=int, default=3, help="noise realizations for noisy configs")
    ap.add_argument("--n_windows", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "results/aihwkit"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = windows(tok, args.n_windows, args.seq_len)
    out = Path(args.out_dir) / args.name / "analog.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"model": args.model, "n_tokens": ids.numel(), "seq_len": args.seq_len})
    res.setdefault("configs", {})

    for cfg_name in args.configs:
        runs = []
        for seed in range(args.seeds if is_noisy(cfg_name) else 1):
            t0 = time.perf_counter()
            model = build(args.model, cfg_name, seed, args.device)
            t_build = time.perf_counter() - t0
            model.to(args.device)
            t0 = time.perf_counter()
            ppl = perplexity(model, ids, args.device, args.batch)
            runs.append({"seed": seed, "ppl": ppl, "build_s": t_build, "eval_s": time.perf_counter() - t0})
            print(f"{args.name} {cfg_name} seed={seed} ppl={ppl:.3f} "
                  f"build={t_build:.0f}s eval={runs[-1]['eval_s']:.0f}s", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        p = torch.tensor([r["ppl"] for r in runs])
        res["configs"][cfg_name] = {"ppl_mean": p.mean().item(),
                                    "ppl_std": p.std().item() if len(p) > 1 else 0.0, "runs": runs,
                                    "provenance": provenance()}
        out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
