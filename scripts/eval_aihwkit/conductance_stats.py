"""
Conductance-utilization diagnostics for one checkpoint (Track B, no tile
simulation, no perplexity).

Hypothesis being tested: a format is robust under PCM when its weights use more
of each tile row's conductance range. AIHWKit maps each output row of each
512-input tile so that its abs-max sits at g_max (weight_scaling_omega=1,
columnwise). A weight's target conductance is therefore

    g_rel = |w| / max|w over its row segment in the tile|      in [0, 1]

and every noise source in PCMLikeNoiseModel is worst at small g_rel:
  - programming noise sigma(g) = (0.263 + 1.965 g - 1.173 g^2) uS: almost
    constant, so its relative size grows as g shrinks
  - drift exponent nu: mean 0.049 for g_rel > 0.2, rising to 0.1 below ~0.008;
    its spread (what global compensation cannot undo) is 0.008 for
    g_rel > 0.33, rising to 0.045 below ~0.017
  - 1/f read noise is relative and scales as g_rel^-0.65

Outputs, per checkpoint (results/aihwkit/<name>/conductance.json):
  1. histogram of g_rel over all analog linear layers (and per projection type)
  2. summary stats: mean/rms g_rel, fraction of exact zeros, fraction below
     0.2 (where nu starts rising) and below 0.05
  3. weight-domain PCM error: the layer weights are pushed through the same
     PCMLikeNoiseModel calls AIHWKit uses (programming noise, drift
     coefficients, drift + read noise at t, per-tile global drift compensation
     against the just-programmed baseline), without DAC/ADC/output noise.
     Reported as ||W_noisy - W|| / ||W|| (Frobenius, original weight units,
     aggregated over all layers), for:
       prog        programming noise only (t = 0)
       full_<t>    programming + read noise + drift, compensated
       drift_<t>   drift only (no programming or read noise), compensated
     If the format ranking of these errors matches the perplexity ranking in
     analog.json, the weight distribution explains the result; if not, the
     difference comes from error propagation through the network.

Usage (on the VM, .venv):
  python conductance_stats.py --model ../../checkpoints/Llama-3.2-1B-AWQ-W4A16 --name awq_w4
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from aihwkit.inference import PCMLikeNoiseModel

from eval_analog import load_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402

TILE = 512                      # rpu_configs._mapping(): max_input_size = max_output_size = 512
TIMES = {"1s": 1.0, "1d": 86400.0, "1y": 3.15e7}   # same as eval_analog.T_DRIFT
N_BINS = 200
PROJ_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def analog_linears(model):
    """The layers convert_to_analog turns into tiles (everything but lm_head)."""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and not n.endswith("lm_head")]


def tile_normalize(w, tile=TILE):
    """Per-row, per-input-tile abs-max scaling, as AIHWKit does it.
    Returns normalized weights in [-1, 1] (same shape) and the scales."""
    out, inp = w.shape
    assert inp % tile == 0, (w.shape, tile)
    wb = w.view(out, inp // tile, tile)
    amax = wb.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    return (wb / amax).view(out, inp), amax


def tile_denormalize(wn, amax, tile=TILE):
    out, inp = wn.shape
    return (wn.view(out, inp // tile, tile) * amax).view(out, inp)


def per_tile_mean_abs(x, tile=TILE):
    """Mean |x| per (tile x tile) block: GlobalDriftCompensation reads one
    scalar per tile (identity input, mean abs of the outputs)."""
    out, inp = x.shape
    ot, it = math.ceil(out / tile), inp // tile
    pad = ot * tile - out
    xa = x.abs()
    if pad:
        xa = torch.cat([xa, xa.new_zeros(pad, inp)])
    sums = xa.view(ot, tile, it, tile).sum((1, 3))
    rows = torch.full((ot,), float(tile), device=x.device)
    if pad:
        rows[-1] = tile - pad
    return sums / (rows[:, None] * tile)


def expand_tiles(a, shape, tile=TILE):
    out, inp = shape
    return a.repeat_interleave(tile, 0)[:out].repeat_interleave(tile, 1)[:, :inp]


def pcm_noisy_weights(wn, amax, seed, drift_only_setups=True):
    """Yield (setup, noisy weight in original units) for one layer, through the
    same PCMLikeNoiseModel calls AIHWKit uses, with per-tile global drift
    compensation against the just-programmed baseline."""
    full = PCMLikeNoiseModel()
    drift_only = PCMLikeNoiseModel(prog_noise_scale=0.0, read_noise_scale=0.0)

    def compensated(model, w_prog, nu, t):
        w_t = model.apply_drift_noise(w_prog, nu, t)
        alpha = per_tile_mean_abs(w_prog) / per_tile_mean_abs(w_t).clamp_min(1e-4)
        return w_t * expand_tiles(alpha, w_t.shape)

    torch.manual_seed(seed)
    w_prog, nu = full.apply_programming_noise(wn)
    yield "prog", tile_denormalize(w_prog, amax)
    for tag, t in TIMES.items():
        yield f"full_{tag}", tile_denormalize(compensated(full, w_prog, nu, t), amax)
    if not drift_only_setups:
        return
    torch.manual_seed(seed)
    w_prog0, nu0 = drift_only.apply_programming_noise(wn)    # == wn, but samples nu
    for tag, t in TIMES.items():
        yield f"drift_{tag}", tile_denormalize(compensated(drift_only, w_prog0, nu0, t), amax)


def pcm_errors(wn, amax, w, seed):
    """Weight-domain PCM error for one layer. Returns squared-error sums
    (original units) per setup, so the caller can aggregate across layers."""
    return {k: (wq - w).pow(2).sum().item() for k, wq in pcm_noisy_weights(wn, amax, seed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, default=3, help="noise realizations for the PCM error")
    ap.add_argument("--no_pcm", action="store_true", help="histograms and stats only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "results/aihwkit"))
    args = ap.parse_args()

    t_start = time.perf_counter()
    model = load_model(args.model)
    layers = analog_linears(model)
    edges = torch.linspace(0, 1, N_BINS + 1)

    hist = {k: torch.zeros(N_BINS, dtype=torch.float64) for k in ("all", *PROJ_TYPES)}
    n = zeros = below_02 = below_005 = 0
    sum_g = sum_g2 = 0.0
    w_sq = 0.0
    err = {}

    for i, (lname, lin) in enumerate(layers, 1):
        w = lin.weight.detach().to(args.device, torch.float32)
        wn, amax = tile_normalize(w)
        g = wn.abs()

        h = torch.histc(g, bins=N_BINS, min=0.0, max=1.0).double().cpu()
        hist["all"] += h
        ptype = next((p for p in PROJ_TYPES if lname.endswith(p)), None)
        if ptype:
            hist[ptype] += h
        n += g.numel()
        zeros += (g == 0).sum().item()
        below_02 += (g < 0.2).sum().item()
        below_005 += (g < 0.05).sum().item()
        sum_g += g.sum().item()
        sum_g2 += g.pow(2).sum().item()

        if not args.no_pcm:
            w_sq += w.pow(2).sum().item()
            for seed in range(args.seeds):
                for k, v in pcm_errors(wn, amax, w, seed).items():
                    err.setdefault(k, [0.0] * args.seeds)[seed] += v
        del w, wn, amax, g
        if i % 16 == 0 or i == len(layers):
            print(f"  {args.name}: {i}/{len(layers)} layers  {time.perf_counter() - t_start:.0f}s", flush=True)

    res = {
        "model": args.model,
        "tile": TILE,
        "n_layers": len(layers),
        "n_weights": n,
        "g_rel": {
            "mean": sum_g / n,
            "rms": math.sqrt(sum_g2 / n),
            "frac_zero": zeros / n,
            "frac_below_0.2": below_02 / n,
            "frac_below_0.05": below_005 / n,
        },
        "hist": {"bin_edges": edges.tolist(),
                 "density": {k: (h / h.sum().clamp_min(1)).tolist() for k, h in hist.items()}},
        "provenance": provenance(),
    }
    if err:
        rel = {k: [math.sqrt(s / w_sq) for s in v] for k, v in err.items()}
        res["pcm_weight_rel_err"] = {
            k: {"mean": sum(v) / len(v),
                "std": (sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0,
                "runs": v}
            for k, v in rel.items()}

    out = Path(args.out_dir) / args.name / "conductance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    s = res["g_rel"]
    print(f"{args.name}: mean g_rel={s['mean']:.3f} rms={s['rms']:.3f} zero={s['frac_zero']:.3f} "
          f"<0.2={s['frac_below_0.2']:.3f}", flush=True)
    for k, v in res.get("pcm_weight_rel_err", {}).items():
        print(f"  {k:10s} rel err {v['mean']:.4f} ± {v['std']:.4f}", flush=True)
    print(f"wrote {out}  ({time.perf_counter() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
