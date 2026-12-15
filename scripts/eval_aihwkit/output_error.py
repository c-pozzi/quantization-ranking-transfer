"""
Activation-weighted PCM error per layer (Track B diagnostic, no tile simulation).

conductance_stats.py showed that every format has nearly the same weight-domain
PCM error ||dW|| / ||W||, yet AWQ W4 degrades far less in perplexity. Revised
hypothesis: what matters is the output error ||dW x|| on real activations.
AWQ scales salient input channels up in the weights (and down in the
activations, folded into the previous op), so noise on those columns is
relatively smaller and is multiplied by smaller activations.

For each analog linear layer, the clean (digital) model is run on calibration
text and the layer's real inputs X are captured with a forward hook. The
layer's weights get the same PCM noise as in conductance_stats.py
(PCMLikeNoiseModel, per-tile global drift compensation, no DAC/ADC), and

    out_err = ||(W_noisy - W) X|| / ||W X||        (Frobenius, over tokens)
    w_err   = ||W_noisy - W|| / ||W||

are recorded. Errors are layer-local: each layer sees clean inputs, so nothing
propagates. Aggregates are energy-weighted over all layers:
sqrt(sum ||dW X||^2 / sum ||W X||^2).

Prediction if AWQ's scaling is the cause: AWQ W4 has a clearly lower out_err
than BF16 / RTN INT8 / FP8 / RTN W4, while w_err stays the same.

Usage (on the VM, .venv):
  python output_error.py --model ../../checkpoints/Llama-3.2-1B-AWQ-W4A16 --name awq_w4
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from conductance_stats import PROJ_TYPES, analog_linears, pcm_noisy_weights, tile_normalize
from eval_analog import load_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402


def calibration_ids(tok, n, seq_len):
    """WikiText-2 *train* windows (the perplexity evals use the test split)."""
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    ids = tok(text[:2_000_000], return_tensors="pt").input_ids[0]
    assert ids.numel() >= n * seq_len, f"only {ids.numel()} tokens"
    return ids[: n * seq_len].view(n, seq_len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n_windows", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "results/aihwkit"))
    ap.add_argument("--ids", help=argparse.SUPPRESS)  # testing: token ids from a .pt file
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = load_model(args.model).to(args.device)
    if args.ids:
        ids = torch.load(args.ids)
    else:
        ids = calibration_ids(AutoTokenizer.from_pretrained(args.model), args.n_windows, args.seq_len)

    # sums over layers, per setup: ||dW X||^2, ||dW||^2 (per seed); and ||W X||^2, ||W||^2
    out_sq, w_sq, ref_out, ref_w = {}, {}, [0.0], [0.0]
    per_layer = {}

    def hook(name):
        @torch.no_grad()
        def fn(mod, inputs, output):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            w = mod.weight.float()
            y_ref = (x @ w.T).pow(2).sum().item()
            w_ref = w.pow(2).sum().item()
            ref_out[0] += y_ref
            ref_w[0] += w_ref
            wn, amax = tile_normalize(w)
            rec = {}
            for seed in range(args.seeds):
                for setup, wq in pcm_noisy_weights(wn, amax, seed, drift_only_setups=False):
                    dw = wq - w
                    o = (x @ dw.T).pow(2).sum().item()
                    d = dw.pow(2).sum().item()
                    out_sq.setdefault(setup, [0.0] * args.seeds)[seed] += o
                    w_sq.setdefault(setup, [0.0] * args.seeds)[seed] += d
                    r = rec.setdefault(setup, {"out_err": 0.0, "w_err": 0.0})
                    r["out_err"] += math.sqrt(o / y_ref) / args.seeds
                    r["w_err"] += math.sqrt(d / w_ref) / args.seeds
                    del dw, wq
            per_layer[name] = {"out_sq_ref": y_ref, "w_sq_ref": w_ref, **rec}
        return fn

    layers = analog_linears(model)
    handles = [m.register_forward_hook(hook(n)) for n, m in layers]
    with torch.no_grad():                  # one batched pass: each hook fires once per layer
        model(ids.to(args.device))
    print(f"  {args.name}: {len(layers)} layers  {time.perf_counter() - t0:.0f}s", flush=True)
    for h in handles:
        h.remove()

    def stats(vals):
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return {"mean": m, "std": sd, "runs": vals}

    res = {
        "model": args.model,
        "n_tokens": ids.numel(),
        "split": "wikitext-2-raw-v1 train",
        "seeds": args.seeds,
        "out_err": {k: stats([math.sqrt(s / ref_out[0]) for s in v]) for k, v in out_sq.items()},
        "w_err": {k: stats([math.sqrt(s / ref_w[0]) for s in v]) for k, v in w_sq.items()},
        "by_proj": {},
        "per_layer": per_layer,
        "provenance": provenance(),
    }
    # per projection type: plain mean of the per-layer errors (each already a seed mean)
    for p in PROJ_TYPES:
        ls = {n: v for n, v in per_layer.items() if n.endswith(p)}
        if ls:
            res["by_proj"][p] = {k: sum(v[k]["out_err"] for v in ls.values()) / len(ls)
                                 for k in next(iter(ls.values())) if k not in ("out_sq_ref", "w_sq_ref")}

    out = Path(args.out_dir) / args.name / "output_error.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    for k in res["out_err"]:
        print(f"  {k:8s} out_err {res['out_err'][k]['mean']:.4f}  w_err {res['w_err'][k]['mean']:.4f}", flush=True)
    print(f"wrote {out}  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
