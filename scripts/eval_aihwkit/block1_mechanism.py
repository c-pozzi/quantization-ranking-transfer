"""
Why does AWQ W4 make block 1 (0-indexed) insensitive to PCM noise?

depth_analysis.py --mode blocks showed that with only block 1 analog (PCM,
1 day), BF16 perplexity rises 1.70x and RTN W4 2.06x, but AWQ W4 only 1.05x;
every other block costs <= 1.06x. Block 1 is where Llama forms its massive
activations. Four follow-ups, same block-1 setup (PCM preset, global drift
compensation, rest of the model digital, WikiText-2 test windows):

  sublayer  Only one group of block 1's linears analog: qkv, o, gateup, down
            (and all, = the earlier per-block test). Which sublayer carries
            the damage?
  scaling   Decisive test: BF16 weights with AWQ's per-channel scales folded
            into block 1, no 4-bit rounding. llm-compressor folds the scales
            into the checkpoint, so they are recovered from it:
              input_layernorm -> q,k,v  and  post_attention_layernorm -> gate,up:
                  s = ln_base / ln_awq  (norm weights are not quantized: exact)
              up_proj -> down_proj:  least squares per row of up_proj (whose
                  input-column scales are known exactly from the norm):
                  up_awq[j] ~ up_base[j] * s_gateup / s_j. Cross-checked against
                  the columns of down_proj (noisier: a few columns are off by
                  up to ~60% on a synthetic test, the up rows by < 5%)
              v_proj -> o_proj: estimated the same way; with GQA (Llama-3.2-1B:
                  v 512 rows, o 2048 columns) AWQ skips it and s ~ 1
            Each recovered s is checked: ||s*W_base - W_awq|| / ||W_awq|| must
            drop to the 4-bit rounding level (vs. s = 1). Folding is exact in
            exact arithmetic, so the digital perplexity must equal BF16's.
            Variants: none, down, ln (qkv+gateup), all.
  alpha     Dose-response: BF16, s = (mean |x_j|)^alpha on one group's input
            channels (x from WikiText-2 *train*), normalized as AWQ does
            (s / sqrt(max s * min s)), folded into the preceding op. alpha in
            0 .. 1. Prediction: block-1 perplexity falls monotonically.
            Also fits the effective alpha of AWQ's recovered scales
            (slope of log s_awq on log mean|x|), when --awq is given.
  massive   Whole model analog (as eval_analog.py). Per hidden state, the
            relative error on the massive entries (|h| >= 100 x median |h| of
            the digital reference, and the top-k entries) vs. on everything
            else. Question: at 1 year AWQ's per-layer output error equals
            BF16's, yet its perplexity is far better; does it preserve the
            few massive values better?

Usage (on the VM, .venv, from scripts/eval_aihwkit):
  python block1_mechanism.py --model ../../checkpoints/Llama-3.2-1B --name bf16 --mode sublayer
  python block1_mechanism.py --model ../../checkpoints/Llama-3.2-1B --name bf16 --mode scaling \
      --awq ../../checkpoints/Llama-3.2-1B-AWQ-W4A16
  python block1_mechanism.py --model ../../checkpoints/Llama-3.2-1B --name bf16 --mode alpha --group down
  python block1_mechanism.py --model ../../checkpoints/Llama-3.2-1B-AWQ-W4A16 --name awq_w4 --mode massive
Results merge into results/aihwkit/<name>/block1.json.
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
from aihwkit.nn.conversion import convert_to_analog
from transformers import AutoTokenizer

from depth_analysis import hidden_states
from eval_analog import T_DRIFT, build, load_model, perplexity, program_tilewise, windows
from rpu_configs import pcm_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import provenance  # noqa: E402

GROUPS = {
    "qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "o": ["self_attn.o_proj"],
    "gateup": ["mlp.gate_proj", "mlp.up_proj"],
    "down": ["mlp.down_proj"],
}
ALL_LINEARS = [l for g in GROUPS.values() for l in g]
FOLDABLE = ("qkv", "gateup", "down")       # o_proj's predecessor (v_proj, GQA) has fewer rows


def sub(module, dotted):
    for p in dotted.split("."):
        module = getattr(module, p)
    return module


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def stats(vals):
    t = torch.tensor(vals, dtype=torch.float64)
    return {"mean": t.mean().item(), "std": t.std().item() if len(t) > 1 else 0.0, "runs": list(vals)}


# ---------------------------------------------------------------- analog block test

def block_ppl(model, args, ids, linears, seed, setup=None):
    """Convert only `linears` of block args.block to analog PCM, program to t,
    return perplexity. `model` is consumed."""
    n = model.config.num_hidden_layers
    b = args.block
    exclude = (["lm_head"] + [f"model.layers.{j}" for j in range(n) if j != b]
               + [f"model.layers.{b}.{l}" for l in ALL_LINEARS if l not in linears])
    model = convert_to_analog(model, pcm_config(), exclude_modules=exclude, inplace=True).eval()
    model.to(args.device)
    n_tiles = len(list(model.analog_tiles()))
    assert n_tiles > 0, "nothing converted"
    torch.manual_seed(seed)
    program_tilewise(model, T_DRIFT[setup or args.setup], gc_every=10**9)
    ppl = perplexity(model, ids, args.device, args.batch)
    free(model)
    return ppl


def run_block_test(make_model, args, ids, linears, label):
    ppls = []
    for seed in range(args.seeds):
        t0 = time.perf_counter()
        ppls.append(block_ppl(make_model(), args, ids, linears, seed))
        print(f"{args.name} {label} {args.setup} seed={seed} ppl={ppls[-1]:.3f} "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    return stats(ppls)


def digital_ppl(model, args, ids):
    p = perplexity(model.to(args.device), ids, args.device, args.batch)
    free(model)
    return p


# ---------------------------------------------------------------- scales

def col_scale(w_target, w_base):
    """Least-squares s_j with w_target[:, j] ~ s_j * w_base[:, j]."""
    return (w_target * w_base).sum(0) / w_base.pow(2).sum(0).clamp_min(1e-30)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def rtn_w4_err(w, group=128):
    """Relative error of symmetric 4-bit group-128 rounding of w (reference level)."""
    out, inp = w.shape
    wg = w.reshape(out, inp // group, group)
    scale = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
    q = (wg / scale).round().clamp(-8, 7) * scale
    return rel(q.reshape(out, inp), w)


def summarize_scale(s):
    return {"min": s.min().item(), "max": s.max().item(), "median": s.median().item(),
            "max_over_min": (s.max() / s.min()).item(), "std_log": s.log().std().item()}


def recover_awq_scales(base, awq, b):
    """AWQ's per-channel scales of block b, recovered from the checkpoint."""
    lb, la = base.model.layers[b], awq.model.layers[b]
    def W(layer, name):
        return sub(layer, name).weight.detach().float()
    scales, checks = {}, {}

    for group, norm in (("qkv", "input_layernorm"), ("gateup", "post_attention_layernorm")):
        s = sub(lb, norm).weight.detach().float() / sub(la, norm).weight.detach().float()
        scales[group] = s
        checks[group] = {"scale": summarize_scale(s)}
        for l in GROUPS[group]:
            wb, wa = W(lb, l), W(la, l)
            checks[group][l] = {"res_s1": rel(wb, wa), "res_s": rel(wb * s, wa),
                                "rtn_w4_level": rtn_w4_err(wb * s),
                                "ls_vs_norm_ratio_median": (col_scale(wa, wb) / s).median().item()}

    # up_proj -> down_proj: down columns (least squares), cross-checked on up rows
    db, da = W(lb, "mlp.down_proj"), W(la, "mlp.down_proj")
    s_down_cols = col_scale(da, db)
    ub_scaled = W(lb, "mlp.up_proj") * scales["gateup"][None, :]
    ua = W(la, "mlp.up_proj")
    s_down = ub_scaled.pow(2).sum(1) / (ub_scaled * ua).sum(1)   # ua[j] ~ ub_scaled[j] / s_j
    scales["down"] = s_down
    # up_proj's rows also carry down's 1/s: its gateup check only means something with both
    checks["gateup"]["mlp.up_proj"]["res_s"] = rel(ub_scaled / s_down[:, None], ua)
    checks["down"] = {"scale": summarize_scale(s_down),
                      "res_s1": rel(db, da), "res_s": rel(db * s_down, da),
                      "rtn_w4_level": rtn_w4_err(db * s_down),
                      "res_s_down_cols_estimate": rel(db * s_down_cols, da),
                      "up_rows_res_s": rel(ub_scaled / s_down[:, None], ua),
                      "up_rows_res_s1": rel(ub_scaled, ua),
                      "cross_check_corr_log": torch.corrcoef(torch.stack(
                          [s_down.clamp_min(1e-6).log(), s_down_cols.clamp_min(1e-6).log()]))[0, 1].item(),
                      "cross_check_ratio_median": (s_down_cols / s_down).median().item()}

    ob, oa = W(lb, "self_attn.o_proj"), W(la, "self_attn.o_proj")
    s_o = col_scale(oa, ob)
    checks["o"] = {"scale": summarize_scale(s_o), "res_s1": rel(ob, oa), "res_s": rel(ob * s_o, oa),
                   "rtn_w4_level": rtn_w4_err(ob),
                   "note": "AWQ skips v->o under GQA; expect s ~ 1 and res_s ~ res_s1"}
    return scales, checks


def fold(model, b, group, s):
    """Scale `group`'s input channels by s, and the preceding op by 1/s (exact)."""
    layer = model.model.layers[b]
    s = s.to(layer.mlp.down_proj.weight.dtype)
    with torch.no_grad():
        if group in ("qkv", "gateup"):
            norm = layer.input_layernorm if group == "qkv" else layer.post_attention_layernorm
            norm.weight /= s
            for l in GROUPS[group]:
                sub(layer, l).weight *= s[None, :]
        elif group == "down":
            layer.mlp.up_proj.weight /= s[:, None]
            layer.mlp.down_proj.weight *= s[None, :]
        else:
            raise ValueError(group)
    return model


@torch.no_grad()
def input_mean_abs(model, b, group, ids, device, batch):
    """mean |x_j| over tokens of the input to `group` in block b (digital)."""
    target = sub(model.model.layers[b], GROUPS[group][0])
    acc, count = [0.0], [0]

    def hook(mod, inputs):
        x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
        acc[0] = acc[0] + x.abs().sum(0)
        count[0] += x.shape[0]

    h = target.register_forward_pre_hook(hook)
    model.to(device)
    for i in range(0, len(ids), batch):
        model(ids[i:i + batch].to(device))
    h.remove()
    return (acc[0] / count[0]).cpu()


def normalized(s):
    return s / (s.max() * s.min()).sqrt()


# ---------------------------------------------------------------- modes

def mode_sublayer(args, ids):
    out = {"setup": args.setup, "block": args.block,
           "ppl_digital": digital_ppl(load_model(args.model), args, ids), "groups": {}}
    for g in [*GROUPS, "all"]:
        linears = ALL_LINEARS if g == "all" else GROUPS[g]
        r = run_block_test(lambda: load_model(args.model), args, ids, linears, f"block{args.block}:{g}")
        r["ratio"] = r["mean"] / out["ppl_digital"]
        out["groups"][g] = r
    return out


def mode_scaling(args, ids):
    assert args.awq, "--awq checkpoint needed to recover the scales"
    base, awq = load_model(args.model), load_model(args.awq)
    scales, checks = recover_awq_scales(base, awq, args.block)
    del awq
    for g, c in checks.items():
        print(f"  scale {g}: {json.dumps(c)}", flush=True)
    ppl_base = digital_ppl(base, args, ids)
    variants = {"none": [], "down": ["down"], "ln": ["qkv", "gateup"], "all": ["qkv", "gateup", "down"]}
    out = {"setup": args.setup, "block": args.block, "awq": args.awq, "ppl_digital": ppl_base,
           "scale_checks": checks, "variants": {}}

    def make(groups):
        def f():
            m = load_model(args.model)
            for g in groups:
                fold(m, args.block, g, scales[g])
            return m
        return f

    for v, groups in variants.items():
        d = digital_ppl(make(groups)(), args, ids)
        r = run_block_test(make(groups), args, ids, ALL_LINEARS, f"scaled:{v}")
        r.update({"ppl_digital_folded": d, "ratio": r["mean"] / ppl_base})
        out["variants"][v] = r
        print(f"  variant {v}: digital {d:.4f} (base {ppl_base:.4f})  block-{args.block} ratio {r['ratio']:.3f}",
              flush=True)
    return out


def mode_alpha(args, ids):
    if args.calib_ids:
        calib = torch.load(args.calib_ids)
    else:
        from output_error import calibration_ids
        calib = calibration_ids(AutoTokenizer.from_pretrained(args.model), 4, args.seq_len)
    out = {"setup": args.setup, "block": args.block, "group": args.group,
           "ppl_digital": digital_ppl(load_model(args.model), args, ids), "alphas": {}}
    m = load_model(args.model)
    xmean = input_mean_abs(m, args.block, args.group, calib, args.device, args.batch).clamp_min(1e-8)
    free(m)
    out["xmean"] = summarize_scale(xmean)

    if args.awq:   # effective alpha of AWQ's own scales on this group
        base, awq = load_model(args.model), load_model(args.awq)
        scales, _ = recover_awq_scales(base, awq, args.block)
        del base, awq
        s_awq = scales[args.group].clamp_min(1e-8)
        x, y = xmean.log(), s_awq.log()
        slope = ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).pow(2).sum()
        out["awq_effective_alpha"] = {"slope": slope.item(),
                                      "corr": torch.corrcoef(torch.stack([x, y]))[0, 1].item(),
                                      "awq_scale": summarize_scale(s_awq)}
        print(f"  AWQ effective alpha on {args.group}: {out['awq_effective_alpha']}", flush=True)

    for a in args.alphas:
        s = normalized(xmean.pow(a))

        def make(s=s):
            return fold(load_model(args.model), args.block, args.group, s)

        d = digital_ppl(make(), args, ids)
        r = run_block_test(make, args, ids, ALL_LINEARS, f"alpha={a}:{args.group}")
        r.update({"ppl_digital_folded": d, "ratio": r["mean"] / out["ppl_digital"],
                  "scale": summarize_scale(s)})
        out["alphas"][str(a)] = r
        print(f"  alpha {a}: max/min {r['scale']['max_over_min']:.1f}  ratio {r['ratio']:.3f}", flush=True)
    return out


def masked_err(h, r, mask):
    d = (h - r)
    num = d[mask].pow(2).sum().sqrt().item()
    den = r[mask].pow(2).sum().sqrt().item()
    return num / den if den > 0 else float("nan")


def mode_massive(args, ids):
    ref, ppl_digital = hidden_states(load_model(args.model).to(args.device), ids, args.device, args.batch)
    gc.collect()
    torch.cuda.empty_cache()
    masks, mask_info = [], []
    for l, r in enumerate(ref):
        a = r.abs()
        med = a.flatten().kthvalue(a.numel() // 2).values.item()
        m100 = a >= 100 * med
        k = 4 * r.shape[0]                       # about 4 entries per sequence
        thr_k = a.flatten().topk(k).values[-1].item()
        mk = a >= thr_k
        first = torch.zeros_like(a, dtype=torch.bool)
        first[:, 0, :] = True
        masks.append({"x100_median": m100, "topk": mk, "first_token": first})
        e_tot = r.pow(2).sum().item()
        dims = torch.unique(mk.nonzero()[:, 2]).tolist()
        mask_info.append({"median_abs": med, "max_abs": a.max().item(),
                          "n_x100": int(m100.sum()), "energy_frac_x100": r[m100].pow(2).sum().item() / e_tot,
                          "topk_k": k, "topk_thr": thr_k, "topk_dims": dims[:20],
                          "topk_frac_first_token": mk[:, 0, :].sum().item() / max(1, int(mk.sum())),
                          "energy_frac_topk": r[mk].pow(2).sum().item() / e_tot})
    print(f"  block 1 output (hs[2]): {mask_info[min(2, len(mask_info) - 1)]}", flush=True)

    out = {"ppl_digital": ppl_digital, "masks": mask_info, "setups": {}}
    for setup in args.setups:
        runs = []
        for seed in range(args.seeds):
            t0 = time.perf_counter()
            model = build(args.model, setup, seed, args.device)
            hs, ppl = hidden_states(model, ids, args.device, args.batch)
            free(model)
            per_layer = []
            for h, r, m in zip(hs, ref, masks):
                row = {"all": rel(h, r)}
                for name, mk in m.items():
                    row[name] = masked_err(h, r, mk)
                    row[f"not_{name}"] = masked_err(h, r, ~mk)
                    # signed magnitude kept on the mask: <h, r> / <r, r>
                    row[f"gain_{name}"] = ((h[mk] * r[mk]).sum() / r[mk].pow(2).sum()).item()
                per_layer.append(row)
            runs.append({"seed": seed, "ppl": ppl, "per_layer": per_layer})
            l1 = per_layer[min(2, len(per_layer) - 1)]
            print(f"{args.name} massive {setup} seed={seed} ppl={ppl:.2f} after block 1: "
                  f"all {l1['all']:.3f}  x100 {l1['x100_median']:.3f} / rest {l1['not_x100_median']:.3f}  "
                  f"topk {l1['topk']:.3f} gain {l1['gain_topk']:.3f}  {time.perf_counter() - t0:.0f}s",
                  flush=True)
            del hs
        keys = runs[0]["per_layer"][0].keys()
        mean = [{k: sum(r["per_layer"][l][k] for r in runs) / len(runs) for k in keys}
                for l in range(len(ref))]
        out["setups"][setup] = {"ppl": stats([r["ppl"] for r in runs]), "per_layer_mean": mean,
                                "runs": runs}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["sublayer", "scaling", "alpha", "massive"], required=True)
    ap.add_argument("--awq", help="AWQ checkpoint (scaling; optional for alpha)")
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--setup", default="pcm_1d", choices=list(T_DRIFT))
    ap.add_argument("--setups", nargs="+", default=["pcm_1d", "pcm_1y"], help="massive mode")
    ap.add_argument("--group", default="down", choices=FOLDABLE, help="alpha mode")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_windows", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "results/aihwkit"))
    ap.add_argument("--ids", help=argparse.SUPPRESS)        # testing: token ids from a .pt file
    ap.add_argument("--calib_ids", help=argparse.SUPPRESS)  # testing
    args = ap.parse_args()

    ids = torch.load(args.ids) if args.ids else windows(
        AutoTokenizer.from_pretrained(args.model), args.n_windows, args.seq_len)
    out = Path(args.out_dir) / args.name / "block1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"model": args.model, "n_tokens": ids.numel()})
    r = {"sublayer": mode_sublayer, "scaling": mode_scaling,
         "alpha": mode_alpha, "massive": mode_massive}[args.mode](args, ids)
    r["provenance"] = provenance()
    key = args.mode + (f"_{args.group}" if args.mode == "alpha" else "") + \
        (f"_{args.setup}" if args.mode != "massive" else "")
    res[key] = r
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
