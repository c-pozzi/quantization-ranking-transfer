import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
def logfmt(ax, ticks):
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f"{v:g}"))

B = Path(sys.argv[1]); OUT = Path(sys.argv[2])
# Usage: python paper/make_figs.py results paper/figs   (or a bundle dir that holds data/)
D = B / "data" if (B / "data").exists() else B
rows = list(csv.DictReader(open(D / "summary.csv")))
def val(c, s, m, f="value"):
    h = [r for r in rows if r["checkpoint"] == c and r["setup"] == s and r["metric"] == m]
    assert len(h) == 1, (c, s, m); return float(h[0][f])
KEYS = ["bf16", "rtn_int8", "fp8_block", "awq_w4", "rtn_w4"]
NAME = dict(zip(KEYS, ["BF16", "RTN INT8", "FP8 block", "AWQ W4", "RTN W4"]))
COL = dict(zip(KEYS, ["#8C8C8C", "#2A78D6", "#1BAF7A", "#EB6834", "#6250D6"]))
MK = dict(zip(KEYS, ["o", "s", "^", "D", "v"]))
PPL = "wikitext_token_ppl"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999", "axes.labelcolor": "#222",
                     "xtick.color": "#444", "ytick.color": "#444", "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
W = 3.45

def series(ax, x, k, ys, **kw):
    ax.plot(x, ys, color=COL[k], marker=MK[k], ms=4.5, lw=2.2 if k == "awq_w4" else 1.4,
            mec="white", mew=0.6, label=NAME[k], zorder=3 if k == "awq_w4" else 2, **kw)

# Fig 1: PCM drift
fig, ax = plt.subplots(figsize=(W, 2.35))
st = ["digital", "pcm_1s", "pcm_1d", "pcm_1y"]; x = range(4)
for k in KEYS:
    ys = [val(k, s, PPL) for s in st]; err = [0] + [val(k, s, PPL, "std") for s in st[1:]]
    series(ax, x, k, ys)
    ax.errorbar(x, ys, yerr=err, fmt="none", ecolor=COL[k], elinewidth=0.8, capsize=2, zorder=1)
ax.set_yscale("log"); logfmt(ax,[10,20,50,100,200,500]); ax.set_xticks(list(x), ["Digital", "1 s", "1 day", "1 year"])
ax.set_ylabel("WikiText-2 token perplexity (log)"); ax.set_xlabel("time since programming")
ax.annotate(f"{val('awq_w4','pcm_1y',PPL):.1f}", (3, val('awq_w4','pcm_1y',PPL)), xytext=(4, -9),
            textcoords="offset points", color="#222", fontsize=7)
ax.annotate(f"{val('rtn_int8','pcm_1y',PPL):.0f}", (3, val('rtn_int8','pcm_1y',PPL)), xytext=(4, -3),
            textcoords="offset points", color="#222", fontsize=7)
ax.legend(ncol=3, fontsize=6.5, loc="upper left", handlelength=1.6, columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_pcm.pdf")

# Fig 2: per-block sensitivity
fig, ax = plt.subplots(figsize=(W, 2.2))
for k in ["bf16", "awq_w4", "rtn_w4"]:
    d = json.load(open(D / f"aihwkit/{k}/depth.json"))
    dig = d["depth_pcm_1d"]["ppl_digital"]
    ys = [b["ppl_mean"] / dig for b in sorted(d["blocks_pcm_1d"]["blocks"], key=lambda b: b["block"])]
    series(ax, range(16), k, ys)
    ax.annotate(f"{ys[1]:.2f}×", (1, ys[1]), xytext=(6, -3) if k != "awq_w4" else (10, -12),
                textcoords="offset points", fontsize=7, color="#222")
ax.set_xticks(range(16)); ax.set_ylim(0.9, 2.2)
ax.set_xlabel("decoder block made analog alone (0-indexed)"); ax.set_ylabel("perplexity / digital")
ax.legend(fontsize=6.5, loc="upper right")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_blocks.pdf")

# Fig 3: charge-domain ADC sweep
fig, ax = plt.subplots(figsize=(W, 2.35))
cs = ["digital", "cd_adc8_w0.2", "cd_adc7_w0.2", "cd_adc6_w0.2", "cd_adc5_w0.2"]
ax.axvspan(1.5, 4.3, color="#EB6834", alpha=0.10, lw=0, zorder=0)
ax.text(1.6, 1400, "published chips: 5–7.5 effective bits", fontsize=6.5, color="#8a3a12")
for k in KEYS:
    series(ax, range(5), k, [val(k, s, PPL) for s in cs])
ax.set_yscale("log"); logfmt(ax,[10,20,50,100,200,500,1000]); ax.set_ylim(10, 2500); ax.set_xlim(-0.2, 4.3)
ax.set_xticks(range(5), ["Digital", "8", "7", "6", "5"]); ax.set_xlabel("effective ADC bits")
ax.set_ylabel("WikiText-2 token perplexity (log)")
ax.legend(ncol=2, fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.62))
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_cd.pdf")

# Fig 4: depth
fig, ax = plt.subplots(figsize=(W, 2.1))
for k in ["bf16", "awq_w4", "rtn_w4"]:
    d = json.load(open(D / f"aihwkit/{k}/depth.json"))["depth_pcm_1d"]["rel_err_mean"][1:]
    series(ax, range(16), k, d)
ax.set_xticks(range(16), [str(i) for i in range(15)] + ["15+n"], fontsize=6.5)
ax.set_ylim(0, 0.9); ax.set_xlabel("after decoder block (0-indexed)")
ax.set_ylabel("hidden-state rel. error")
ax.legend(fontsize=6.5, loc="upper left")
fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_depth.pdf")
print("ok")

# Fig 0: ranking flip slopegraph
fig, ax = plt.subplots(figsize=(W, 2.0))
gpu = {k: val(k, "lm_eval", "wikitext_word_ppl") for k in KEYS}
pcm = {k: val(k, "pcm_1y", PPL) for k in KEYS}
go = sorted(KEYS, key=lambda k: gpu[k]); po = sorted(KEYS, key=lambda k: pcm[k])
for k in KEYS:
    yl, yr = -go.index(k), -po.index(k)
    ax.plot([0, 1], [yl, yr], color=COL[k], lw=2.6 if k == "awq_w4" else 1.4, marker="o", ms=5, mec="white")
    ax.text(-0.04, yl, f"{NAME[k]}  {gpu[k]:.2f}", ha="right", va="center", fontsize=7, color="#222")
    ax.text(1.04, yr, f"{pcm[k]:.1f}  {NAME[k]}" if k == "awq_w4" else f"{pcm[k]:.0f}  {NAME[k]}", ha="left", va="center", fontsize=7, color="#222")
ax.text(0, 0.75, "GPU (word ppl)", ha="center", fontsize=7.5, weight="bold")
ax.text(1, 0.75, "PCM, 1 year (token ppl)", ha="center", fontsize=7.5, weight="bold")
ax.set_xlim(-0.75, 1.75); ax.set_ylim(-4.5, 1.1); ax.axis("off")
fig.tight_layout(pad=0.2); fig.savefig(OUT / "fig_rank.pdf")
print("rank ok")
