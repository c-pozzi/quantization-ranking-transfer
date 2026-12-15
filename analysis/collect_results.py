"""
Collect every result JSON into one long-format table: results/summary.csv
(one row per track x checkpoint x setup x metric) and print the main tables.

  Track A      results/gpu/<ckpt>/systems.json, results/gpu/<ckpt>/lm_eval/**/results_*.json
               weight memory and GEMM kernel parsed from logs/systems_<ckpt>.log
               (or results/logs/systems_<ckpt>.log.gz)
  Track B      results/aihwkit/<ckpt>/analog.json
               results/aihwkit/<ckpt>/conductance.json (g_rel stats, weight-domain PCM error)
  Validation   results/aihwkit/mapping_validation.json (mean over layers)

Run from anywhere: python analysis/collect_results.py
"""
import csv
import glob
import gzip
import json
import re

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ORDER = ["bf16", "rtn_int8", "awq_w4", "fp8_block", "rtn_w4"]
FIELDS = ["track", "checkpoint", "setup", "metric", "value", "std", "n", "unit", "note", "commit", "source"]


def rel(p):
    return str(Path(p).relative_to(ROOT))


def commit_of(prov):
    code = (prov or {}).get("code") or {}
    c = code.get("commit")
    return (c[:7] + ("+dirty" if code.get("dirty") else "")) if c else ""


def read_log(name):
    for p in (ROOT / "logs" / f"{name}.log", RES / "logs" / f"{name}.log.gz"):
        if p.exists():
            return (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)).read()
    return ""


def track_a(rows):
    for sys_json in sorted(RES.glob("gpu/*/systems.json")):
        ck = sys_json.parent.name
        s = json.loads(sys_json.read_text())
        commit = commit_of(s.get("provenance"))
        log = read_log(f"systems_{ck}")
        m = re.search(r"Model loading took ([\d.]+) ?GiB", log)
        weights = s.get("weights_gib_vllm") or (float(m.group(1)) if m else None)
        ks = re.findall(r"(?:Using|Selected) (\w+Kernel) for (CompressedTensors\w+)", log)
        kernel = f"{ks[0][0]} ({ks[0][1]})" if ks else ""
        t, (l1, lb) = s["throughput"], s["latency"]
        add = lambda metric, value, unit, note="": rows.append(dict(
            track="A", checkpoint=ck, setup="vllm_l4", metric=metric, value=value, unit=unit,
            note=note, commit=commit, source=rel(sys_json)))
        add("weights_gib", weights, "GiB", "from vLLM log" if m and not s.get("weights_gib_vllm") else "")
        add("output_tok_per_s", t["output_tokens_per_s"], "tok/s",
            f"{t['num_requests']} req, {t['input_len']} in / {t['output_len']} out")
        add("tpot_bs1_ms", l1["tpot_ms"], "ms")
        add(f"tpot_bs{lb['batch_size']}_ms", lb["tpot_ms"], "ms")
        add("ttft_bs1_ms", 1e3 * l1["ttft_s"], "ms")
        add("gemm_kernel", "", "", kernel)

        # repeat launches (systems_r<k>.json): pooled mean ± std over every repeat
        reps = [json.loads(f.read_text()) for f in sorted(sys_json.parent.glob("systems_r*.json"))]
        if reps:
            def pooled(metric, vals, unit, note):
                v = np.array(vals, dtype=float)
                rows.append(dict(track="A", checkpoint=ck, setup="vllm_l4_repeats", metric=metric,
                                 value=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0, n=len(v),
                                 unit=unit, note=note, commit=commit_of(reps[0].get("provenance")),
                                 source=rel(sys_json.parent / "systems_r*.json")))
            note = f"{len(reps)} launches; std over all repeats"
            pooled("output_tok_per_s", [x for r in reps for x in r["throughput"]["output_tokens_per_s_runs"]],
                   "tok/s", note)
            for li, tag in ((0, "bs1"), (1, f"bs{reps[0]['latency'][1]['batch_size']}")):
                tp = [1e3 * (e - r["latency"][li]["ttft_s"]) / (r["throughput"]["output_len"] - 1)
                      for r in reps for e in r["latency"][li]["e2e_s_reps"]]
                pooled(f"tpot_{tag}_ms", tp, "ms", note + "; each e2e rep minus that launch's median TTFT")
            pooled("ttft_bs1_ms", [1e3 * t for r in reps for t in r["latency"][0]["ttft_s_reps"]], "ms", note)

        files = sorted(glob.glob(str(sys_json.parent / "lm_eval/**/results_*.json"), recursive=True))
        if files:
            r = json.loads(Path(files[-1]).read_text())["results"]
            rows.append(dict(track="A", checkpoint=ck, setup="lm_eval", metric="wikitext_word_ppl",
                             value=r["wikitext"]["word_perplexity,none"], unit="ppl", source=rel(files[-1])))
            rows.append(dict(track="A", checkpoint=ck, setup="lm_eval", metric="arc_easy_acc",
                             value=r["arc_easy"]["acc,none"], std=r["arc_easy"]["acc_stderr,none"],
                             unit="acc", note="std = stderr", source=rel(files[-1])))


def track_b(rows):
    for f in sorted(RES.glob("aihwkit/*/analog.json")):
        d = json.loads(f.read_text())
        for setup, c in d["configs"].items():
            rows.append(dict(track="B", checkpoint=f.parent.name, setup=setup, metric="wikitext_token_ppl",
                             value=c["ppl_mean"], std=c["ppl_std"], n=len(c["runs"]), unit="ppl",
                             note=f"{d['n_tokens']} tokens", commit=commit_of(c.get("provenance")),
                             source=rel(f)))


def conductance(rows):
    for f in sorted(RES.glob("aihwkit/*/conductance.json")):
        d = json.loads(f.read_text())
        common = dict(track="B-conductance", checkpoint=f.parent.name,
                      commit=commit_of(d.get("provenance")), source=rel(f))
        for metric, v in d["g_rel"].items():
            rows.append(dict(common, setup="g_rel", metric=metric, value=v, n=d["n_weights"]))
        for setup, v in d.get("pcm_weight_rel_err", {}).items():
            rows.append(dict(common, setup=setup, metric="weight_rel_err", value=v["mean"], std=v["std"],
                             n=len(v["runs"]), note="weight domain, no DAC/ADC"))


def validation(rows):
    f = RES / "aihwkit/mapping_validation.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    layers = d["layers"]
    fmts = next(iter(layers.values())).keys()
    for fmt in fmts:
        for metric in next(iter(layers.values()))[fmt]:
            vals = [layers[l][fmt][metric] for l in layers]
            rows.append(dict(track="B-validation", checkpoint=fmt, setup="layer_check", metric=metric,
                             value=sum(vals) / len(vals), n=len(vals), note="mean over layers",
                             commit=commit_of(d.get("layers_provenance")), source=rel(f)))


def fmt_num(v):
    return "" if v in (None, "") else (f"{v:.4g}" if isinstance(v, float) else str(v))


def print_tables(rows):
    cks = lambda track: sorted({r["checkpoint"] for r in rows if r["track"] == track},
                               key=lambda c: ORDER.index(c) if c in ORDER else 99)
    get = lambda track, ck, setup, metric: next((r for r in rows if (r["track"], r["checkpoint"], r["setup"],
                                                 r["metric"]) == (track, ck, setup, metric)), None)

    cols = [("lm_eval", "wikitext_word_ppl", "wiki ppl"), ("lm_eval", "arc_easy_acc", "arc acc"),
            ("vllm_l4", "weights_gib", "W GiB"), ("vllm_l4", "tpot_bs1_ms", "TPOT1"),
            ("vllm_l4", "tpot_bs32_ms", "TPOT32"), ("vllm_l4", "ttft_bs1_ms", "TTFT1"),
            ("vllm_l4", "output_tok_per_s", "tok/s")]
    print("Track A (GPU)\n" + f"{'':11s}" + "".join(f"{c[2]:>10s}" for c in cols))
    for ck in cks("A"):
        cells = [get("A", ck, s, m) for s, m, _ in cols]
        print(f"{ck:11s}" + "".join(f"{fmt_num(c['value']) if c else '':>10s}" for c in cells))

    setups = ["digital", "ideal", "pcm_1s", "pcm_1d", "pcm_1y", "cd_adc10", "cd_adc8", "cd_adc6"]
    print("\nTrack B (AIHWKit) WikiText-2 token perplexity, mean ± std over seeds\n"
          + f"{'':11s}" + "".join(f"{s:>15s}" for s in setups))
    for ck in cks("B"):
        line = f"{ck:11s}"
        for s in setups:
            r = get("B", ck, s, "wikitext_token_ppl")
            cell = "{:.2f} ± {:.2f}".format(r["value"], r["std"]) if r else ""
            line += f"{cell:>15s}"
        print(line)

    abl = ["pcm_prog", "pcm_drift_1d", "pcm_drift_1y", "pcm_io"]
    if any(get("B", ck, s, "wikitext_token_ppl") for ck in cks("B") for s in abl):
        print("\nTrack B ablations (one PCM error source each)\n"
              + f"{'':11s}" + "".join(f"{s:>15s}" for s in abl))
        for ck in cks("B"):
            r = [get("B", ck, s, "wikitext_token_ppl") for s in abl]
            print(f"{ck:11s}" + "".join(f"{'{:.2f} ± {:.2f}'.format(x['value'], x['std']) if x else '':>15s}"
                                        for x in r))

    sweep = sorted({r["setup"] for r in rows if r["track"] == "B" and re.match(r"cd_adc\d+_w", r["setup"])},
                   key=lambda x: (float(x.split("_w")[1]), -int(re.match(r"cd_adc(\d+)", x)[1])))
    if sweep:
        print("\nCharge-domain sweep (cd_adc<bits>_w<weight-noise scale>), WikiText-2 token perplexity\n"
              + f"{'':11s}" + "".join(f"{x.replace('cd_', ''):>14s}" for x in sweep))
        for ck in cks("B"):
            r = [get("B", ck, x, "wikitext_token_ppl") for x in sweep]
            print(f"{ck:11s}" + "".join(f"{'{:.2f}'.format(v['value']) if v else '':>14s}" for v in r))

    cs = ["prog", "full_1s", "full_1d", "full_1y", "drift_1y"]
    if cks("B-conductance"):
        print("\nConductance use and weight-domain PCM error (rel. Frobenius)\n"
              + f"{'':11s}{'mean g':>8s}{'<0.2':>7s}{'zero':>7s}" + "".join(f"{s:>10s}" for s in cs))
        for ck in cks("B-conductance"):
            g = lambda m: get("B-conductance", ck, "g_rel", m)["value"]
            e = [get("B-conductance", ck, s, "weight_rel_err") for s in cs]
            print(f"{ck:11s}{g('mean'):8.3f}{g('frac_below_0.2'):7.2f}{g('frac_zero'):7.2f}"
                  + "".join(f"{x['value'] if x else float('nan'):10.4f}" for x in e))


def main():
    rows = []
    track_a(rows)
    track_b(rows)
    conductance(rows)
    validation(rows)
    out = RES / "summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt_num(r.get(k)) if k in ("value", "std") else r.get(k, "") for k in FIELDS})
    print_tables(rows)
    print(f"\n{len(rows)} rows -> {rel(out)}")


if __name__ == "__main__":
    main()
