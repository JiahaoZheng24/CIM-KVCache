"""Redraw Figures 3 and 4 of the paper from the result files in results/kv.

    python plot_paper_figures.py

Writes figures/fig3_kv_storage_noise.{pdf,png} and figures/fig4_crossbar_noise.{pdf,png}.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join("results", "kv")
OUT_DIR = "figures"

# label -> (file prefix, sigma=0 reference tag, storage-noise sweep tag, rotation-crossbar tag)
# On Qwen2.5-14B the projections' bias is removed before quantization (KV_DEBIAS=1).
MODELS = {
    "Llama-3.2-3B": ("meta-llama__Llama-3.2-3B-Instruct_quarot_turboquant4bit_l2_half",
                     "cmp", "noiseeval_cc_kvnoise", "q_dac6_acc0.02_cc_qxbar"),
    "Llama-3.1-8B": ("meta-llama__Llama-3.1-8B-Instruct_quarot_turboquant4bit_l2_half",
                     "cmp", "noiseeval_kvnoise", "q_dac6_acc0.02_qxbar"),
    "Qwen2.5-14B": ("Qwen__Qwen2.5-14B-Instruct_quarot_turboquant4bit_l2_half",
                    "cmp_debias", "noiseeval_debias_kvnoise", "q_dac6_acc0.02_debias_qxbar"),
}
SIGMAS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
CTX = [4096, 8192, 16384, 32768]
CTX_LABEL = ["4k", "8k", "16k", "32k"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def load(prefix, tag):
    with open(os.path.join(RESULTS_DIR, f"{prefix}_{tag}_noise.json")) as f:
        return json.load(f)


def point(results, sigma):
    return results["kv_noise"][f"{sigma * 100:.3f}pct"]


def mv(entry, ctx):
    r = entry["ruler"]["niah_multivalue"][str(ctx)]
    return r["accuracy_mean"], r["accuracy_std"]


def arc(entry):
    a = entry["lmeval"]["arc_challenge"]
    return a["mean"], a.get("std", 0.0)


def kv_noise_data(prefix, ref_tag, sweep_tag):
    """Multi-value retrieval (mean, std) per context length and sigma."""
    ref = load(prefix, ref_tag)
    short = load(prefix, sweep_tag)               # 4k / 8k / 16k
    long = load(prefix, sweep_tag + "32k")         # 32k
    mean = np.zeros((len(CTX), len(SIGMAS)))
    std = np.zeros_like(mean)
    for j, s in enumerate(SIGMAS):
        for i, c in enumerate(CTX):
            src = ref if s == 0 else (long if c == 32768 else short)
            mean[i, j], std[i, j] = mv(point(src, s), c)
    return mean, std


plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 2.6,
    "pdf.fonttype": 42,
})
os.makedirs(OUT_DIR, exist_ok=True)

# --- Figure 3: KV storage noise -----------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.06), sharey=True)
x = [int(round(s * 100)) for s in SIGMAS]
for ax, (label, (prefix, ref_tag, sweep_tag, _)) in zip(axes, MODELS.items()):
    mean, std = kv_noise_data(prefix, ref_tag, sweep_tag)
    ax.axvspan(0, 3, color="#2ca02c", alpha=0.08, lw=0)
    for i, ctx in enumerate(CTX_LABEL):
        ax.errorbar(x, mean[i], yerr=std[i], color=COLORS[i], label=ctx,
                    capsize=1.2, elinewidth=0.6, capthick=0.6)
    ax.set_title(label, pad=2)
    ax.set_xlabel(r"$\sigma$ (% FS)", labelpad=1)
    ax.set_xlim(-0.15, 5.15)
    ax.set_ylim(40, 102)
    ax.set_xticks(x)
    ax.tick_params(length=2, pad=1)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
axes[0].set_ylabel("MV retrieval", labelpad=1)
axes[2].legend(ncol=2, title="ctx", title_fontsize=6, frameon=False,
               loc="lower right", borderpad=0.1, handlelength=1.2,
               columnspacing=0.7, labelspacing=0.2, handletextpad=0.4)
fig.subplots_adjust(left=0.095, right=0.995, top=0.85, bottom=0.29, wspace=0.10)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT_DIR, f"fig3_kv_storage_noise.{ext}"), dpi=300)
print("wrote figures/fig3_kv_storage_noise.{pdf,png}")

# --- Figure 4: ideal rotation vs. analog rotation crossbar ---------------------------
# Analog crossbar: 2% conductance noise, 6-bit input DAC, 2% accumulation noise.
labels = ["3B", "8B", "14B"]
arc_ideal, arc_analog, arc_std, mv_ideal, mv_analog, mv_std = [], [], [], [], [], []
for prefix, ref_tag, _, xbar_tag in MODELS.values():
    ideal = point(load(prefix, ref_tag), 0.0)
    analog = point(load(prefix, xbar_tag), 0.02)
    arc_ideal.append(arc(ideal)[0])
    m, s = arc(analog)
    arc_analog.append(m)
    arc_std.append(s)
    mv_ideal.append(mv(ideal, 32768)[0])
    m, s = mv(analog, 32768)
    mv_analog.append(m)
    mv_std.append(s)

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.06))
pos = np.arange(3)
w = 0.36
for ax, (title, iv, av, sd, ylim) in zip(axes, [
        ("ARC-Challenge", arc_ideal, arc_analog, arc_std, (0, 84)),
        ("RULER-MV @ 32k", mv_ideal, mv_analog, mv_std, (0, 112))]):
    ax.bar(pos - w / 2, iv, w, color="#1f77b4", label="ideal rotation")
    ax.bar(pos + w / 2, av, w, yerr=sd, color="#ff7f0e", label="analog crossbar",
           error_kw=dict(lw=0.6, capsize=1.2, capthick=0.6))
    for xi, v in zip(pos - w / 2, iv):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=5.8)
    for xi, v in zip(pos + w / 2, av):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=5.8)
    ax.set_title(title, pad=2)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_ylim(*ylim)
    ax.tick_params(length=2, pad=1)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
axes[0].set_ylabel("accuracy", labelpad=1)
axes[0].legend(frameon=False, loc="upper left", fontsize=5.8, borderpad=0.1,
               handlelength=1.0, labelspacing=0.2, handletextpad=0.4)
fig.subplots_adjust(left=0.095, right=0.995, top=0.85, bottom=0.15, wspace=0.22)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT_DIR, f"fig4_crossbar_noise.{ext}"), dpi=300)
print("wrote figures/fig4_crossbar_noise.{pdf,png}")
