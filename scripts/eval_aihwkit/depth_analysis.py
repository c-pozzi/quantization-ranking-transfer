"""
Where in the network does a format's analog degradation come from?

conductance_stats.py and output_error.py showed that, layer by layer, every
format sees about the same PCM error (weight-domain and on real activations),
yet perplexity degradation differs by 2-5x (AWQ W4 1.8x, BF16 3.8x, RTN W4
5.7x at PCM 1 day). So the difference is a network-level effect. Two views:

  depth    Whole model analog (same as eval_analog.py). Hidden states after
           every decoder block are compared with the digital model on the
           same tokens: rel_err[l] = ||h_analog[l] - h_digital[l]|| / ||h_digital[l]||
           (Frobenius over tokens). Shows whether the gap between formats
           appears in specific blocks or grows steadily with depth.
  blocks   One decoder block analog at a time (all 7 of its linears), the rest
           digital. Perplexity per block: which blocks the model is sensitive to.

Same eval windows and analog config as eval_analog.py (WikiText-2 test, PCM
preset with global drift compensation, 7-bit DAC, 9-bit ADC). Results merge
into results/aihwkit/<name>/depth.json.

Usage (on the VM, .venv):
  python depth_analysis.py --model ../../checkpoints/Llama-3.2-1B-AWQ-W4A16 --name awq_w4 --mode depth
  python depth_analysis.py --model ... --name awq_w4 --mode blocks
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from aihwkit.nn.conversion import convert_to_analog
from transformers import AutoTokenizer

from eval_analog import T_DRIFT, build, load_model, perplexity, program_tilewise, windows
from rpu_configs import pcm_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402


@torch.no_grad()
def hidden_states(model, ids, device, batch):
    """Per-block hidden states (CPU, fp32) and the token NLL, one batch at a time.
    hs[0] is the embedding output, hs[l] the output of block l (the last one
    after the final norm, as HF returns it)."""
    out, nll, count = None, 0.0, 0
    for i in range(0, len(ids), batch):
        x = ids[i:i + batch].to(device)
        o = model(x, output_hidden_states=True)
        logits = o.logits[:, :-1].float()
        nll += torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        count += x[:, 1:].numel()
        hs = [h.float().cpu() for h in o.hidden_states]
        out = hs if out is None else [torch.cat([a, b]) for a, b in zip(out, hs)]
    return out, float(torch.exp(torch.tensor(nll / count)))


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def mode_depth(args, ids):
    ref, ppl_digital = hidden_states(load_model(args.model).to(args.device), ids, args.device, args.batch)
    gc.collect()
    torch.cuda.empty_cache()
    ref_norm = [h.pow(2).sum().sqrt().item() for h in ref]
    runs = []
    for seed in range(args.seeds):
        t0 = time.perf_counter()
        model = build(args.model, args.setup, seed, args.device)
        hs, ppl = hidden_states(model, ids, args.device, args.batch)
        free(model)
        rel = [(h - r).pow(2).sum().sqrt().item() / n for h, r, n in zip(hs, ref, ref_norm)]
        runs.append({"seed": seed, "ppl": ppl, "rel_err": rel})
        print(f"{args.name} depth {args.setup} seed={seed} ppl={ppl:.2f} "
              f"rel_err last={rel[-1]:.3f}  {time.perf_counter() - t0:.0f}s", flush=True)
        del hs
    n_layers = len(ref)
    mean = [sum(r["rel_err"][l] for r in runs) / len(runs) for l in range(n_layers)]
    return {"setup": args.setup, "ppl_digital": ppl_digital, "ref_norm": ref_norm,
            "rel_err_mean": mean, "runs": runs}


def mode_blocks(args, ids):
    n_blocks = load_model(args.model).config.num_hidden_layers
    t = T_DRIFT[args.setup]
    res = []
    for b in range(n_blocks):
        ppls = []
        for seed in range(args.seeds):
            t0 = time.perf_counter()
            model = load_model(args.model)
            exclude = ["lm_head"] + [f"model.layers.{j}" for j in range(n_blocks) if j != b]
            model = convert_to_analog(model, pcm_config(), exclude_modules=exclude, inplace=True).eval()
            model.to(args.device)
            torch.manual_seed(seed)
            program_tilewise(model, t, gc_every=10**9)
            ppls.append(perplexity(model, ids, args.device, args.batch))
            free(model)
            print(f"{args.name} block {b} {args.setup} seed={seed} ppl={ppls[-1]:.3f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        p = torch.tensor(ppls)
        res.append({"block": b, "ppl_mean": p.mean().item(),
                    "ppl_std": p.std().item() if len(p) > 1 else 0.0, "runs": ppls})
    return {"setup": args.setup, "blocks": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["depth", "blocks"], required=True)
    ap.add_argument("--setup", default="pcm_1d", choices=list(T_DRIFT))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n_windows", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "results/aihwkit"))
    ap.add_argument("--ids", help=argparse.SUPPRESS)  # testing: token ids from a .pt file
    args = ap.parse_args()

    ids = torch.load(args.ids) if args.ids else windows(
        AutoTokenizer.from_pretrained(args.model), args.n_windows, args.seq_len)
    out = Path(args.out_dir) / args.name / "depth.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"model": args.model, "n_tokens": ids.numel()})
    r = mode_depth(args, ids) if args.mode == "depth" else mode_blocks(args, ids)
    r["provenance"] = provenance()
    res[f"{args.mode}_{args.setup}"] = r
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
