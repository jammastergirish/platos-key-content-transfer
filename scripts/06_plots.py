"""Figures for the write-up.

uv run scripts/06_plots.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
SERIES = {"citizenship": "#2a78d6", "occupation": "#eb6834", "tongue": "#1baf7a"}
LABEL = {
    "citizenship": "Nationality",
    "occupation": "Occupation",
    "tongue": "Mother tongue (never trained)",
}
BLUES = LinearSegmentedColormap.from_list(
    "blues",
    ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
    }
)

ap = argparse.ArgumentParser()
ap.add_argument("--results_dir", default="results")
ap.add_argument("--fig_dir", default="figures")
ap.add_argument("--recipient", default="Llama-3.2-3B")
ap.add_argument("--recipient_short", default="Llama")
ap.add_argument("--donor", default="Qwen2.5-1.5B")
ap.add_argument("--donor_short", default="Qwen")
args = ap.parse_args()
RD, FD, REC, RS = Path(args.results_dir), Path(args.fig_dir), args.recipient, args.recipient_short
DON, DS = args.donor, args.donor_short

r = json.loads((RD / "05_fictional_transfer.json").read_text())
FD.mkdir(parents=True, exist_ok=True)

# ---- Figure 1: conditions x relation ----
conds = [
    ("ft_donor_rotated", "Rotated key,\nfine-tuned donor"),
    ("donor_self_swap", "Donor self-swap\n(ceiling)"),
    ("base_donor_rotated", "Rotated key,\nbase donor"),
    ("recipient_own_key", "Recipient's own\nkey for the name"),
    ("ft_donor_random_rotation", "Random\nrotation"),
]
res = r["test_at_best_val_layers"]
rels = list(SERIES)
fig, ax = plt.subplots(figsize=(9, 4.2))
w = 0.26
x = np.arange(len(conds))
for k, rel in enumerate(rels):
    vals = [res[c][rel]["acc"] for c, _ in conds]
    bars = ax.bar(
        x + (k - 1) * w, vals, w - 0.03, color=SERIES[rel], label=LABEL[rel], zorder=3
    )
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.012,
            f"{v:.0%}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK2,
        )
for k, rel in enumerate(rels):
    ch = r["chance"][rel]
    ax.hlines(
        ch, -0.5, len(conds) - 0.5, colors=MUTED, linestyles=(0, (2, 2)), lw=1, zorder=2
    )
ax.text(
    len(conds) - 0.45,
    max(r["chance"].values()) + 0.01,
    "chance\n(8–12.5%)",
    fontsize=8,
    color=MUTED,
    va="bottom",
)
ax.set_xticks(x, [c[1] for c in conds])
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="y", color="#e6e5e1", lw=0.8, zorder=0)
ax.set_ylabel("Recipient gives the invented\nperson's attribute (test entities)")
la, lb = r["best_layers_val"]
ax.set_title(
    f"{REC} reads facts about invented people from {DON}'s rotated key  (layers {la} → {lb})",
    loc="left",
    color=INK,
    fontsize=11,
)
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(FD / "fig1_conditions.png", dpi=180)

# ---- Figure 2: validation grid over (lA, lB) ----
g = r["val_grid_mean_acc"]
LA = sorted({int(k.split(",")[0]) for k in g})
LB = sorted({int(k.split(",")[1]) for k in g})
M = np.array([[g[f"{a},{b}"] for b in LB] for a in LA])
real = json.loads((RD / "02_real_transfer.json").read_text())
RG = real["val_grid"]
RLA = sorted({int(k.split(",")[0]) for k in RG})
RLB = sorted({int(k.split(",")[1]) for k in RG})
RM = np.array([[RG[f"{a},{b}"] for b in RLB] for a in RLA])

fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, mat, la_, lb_, title in [
    (axs[0], RM, RLA, RLB, "Real facts (base donor): transfer accuracy"),
    (axs[1], M, LA, LB, "Invented people (fine-tuned donor): mean accuracy"),
]:
    im = ax.imshow(
        mat, cmap=BLUES, vmin=0, vmax=max(0.6, mat.max()), origin="lower", aspect="auto"
    )
    ax.set_xticks(range(len(lb_)), lb_)
    ax.set_yticks(range(len(la_)), la_)
    ax.set_xlabel(f"Recipient layer ({REC})")
    ax.set_ylabel(f"Donor layer ({DON})")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    i, j = np.unravel_index(mat.argmax(), mat.shape)
    ax.text(
        j, i, f"{mat[i, j]:.0%}", ha="center", va="center", fontsize=8, color="#ffffff"
    )
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(FD / "fig2_layer_grids.png", dpi=180)
print(f"wrote {FD}/fig1_conditions.png, {FD}/fig2_layer_grids.png")

# ---- Figure 3: subspace removal and swap (paired differences, 95% bootstrap CI over entities) ----
p7 = RD / "07_subspace_ablation.json"
if p7.exists():
    s7 = json.loads(p7.read_text())
    D = s7["paired_differences"]
    rn, ro = s7["probe"]["nationality"]["rank"], s7["probe"]["occupation"]["rank"]
    panels = [
        ("Remove one subspace from the rotated key\n(change vs. intact rotated key)",
         [("remove_nationality", f"Nationality\nsubspace ({rn}-d)"), ("remove_occupation", f"Occupation\nsubspace ({ro}-d)"), (f"remove_random_rank{rn}", f"Random\n{rn}-d")]),
        ("Copy one subspace into the host's own key\n(change vs. host's own key)",
         [("swap_in_nationality", f"Nationality\nsubspace ({rn}-d)"), ("swap_in_occupation", f"Occupation\nsubspace ({ro}-d)"), (f"swap_in_random_rank{rn}", f"Random\n{rn}-d")]),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (title, cs) in zip(axs, panels):
        x = np.arange(len(cs))
        for k, rel in enumerate(rels):
            v = np.array([D[c][rel]["diff"] for c, _ in cs])
            lo = np.array([D[c][rel]["ci95"][0] for c, _ in cs])
            hi = np.array([D[c][rel]["ci95"][1] for c, _ in cs])
            ax.bar(x + (k - 1) * w, v, w - 0.03, color=SERIES[rel], label=LABEL[rel], zorder=3)
            ax.errorbar(x + (k - 1) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=4)
            for xi, vi, hi_, lo_ in zip(x + (k - 1) * w, v, hi, lo):
                if abs(vi) >= 0.05:
                    ax.text(xi, (hi_ + 0.015) if vi > 0 else (lo_ - 0.015), f"{vi*100:+.0f}", ha="center",
                            va="bottom" if vi > 0 else "top", fontsize=8, color=INK2)
        ax.axhline(0, color=MUTED, lw=0.8, zorder=2)
        ax.set_xticks(x, [c[1] for c in cs])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8, zorder=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:+.0f}"))
    axs[0].set_ylabel(f"Change in how often {RS} gives the invented\nperson's attribute (percentage points)")
    axs[0].set_ylim(-0.33, 0.33)
    axs[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FD / "fig3_subspaces.png", dpi=180)
    print(f"wrote {FD}/fig3_subspaces.png")

# ---- Figure 4: learned directions, copy-in and removal vs number of directions (held-out people) ----
p8 = RD / "08_learned_subspace.json"
if p8.exists():
    r8 = json.loads(p8.read_text())
    own = "recipient" if any(n.startswith("recipient|") for n in r8["runs"]) else "llama"  # older runs used "llama"
    SRC = {own: ("#2a78d6", f"Learned from {RS}'s real people"), "transfer": ("#eb6834", f"Learned from {DS}'s rotated keys")}
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (attr, rel, title) in zip(axs, [
        ("nationality", "citizenship", "Nationality"),
        ("occupation", "occupation", "Occupation"),
        ("nationality", "tongue", "Mother tongue (never trained)"),
    ]):
        ks = sorted({int(n.split("|")[2]) for n in r8["runs"]})
        for src, (col, lab) in SRC.items():
            for kind, ls, mk in [("copy_in", "-", "o"), ("removal", (0, (3, 2)), "s")]:
                y = [r8["runs"][f"{src}|{attr}|{k}"][kind][rel]["acc"] for k in ks]
                lo = [r8["runs"][f"{src}|{attr}|{k}"][kind][rel]["ci95"][0] for k in ks]
                hi = [r8["runs"][f"{src}|{attr}|{k}"][kind][rel]["ci95"][1] for k in ks]
                ax.fill_between(ks, lo, hi, color=col, alpha=0.10, lw=0)
                ax.plot(ks, y, color=col, ls=ls, lw=2, marker=mk, ms=6, mec=SURF, mew=1.5,
                        label=f"{lab} — {'copy in only these' if kind == 'copy_in' else 'remove these'}")
        full = r8["baseline"]["rotated_key"][rel]["acc"]
        ax.axhline(full, color=INK2, lw=1, zorder=1)
        ax.text(1.05, full + 0.015, f"full rotated key {full:.0%}", fontsize=8, color=INK2)
        ch = r["chance"][rel]
        ax.axhline(ch, color=MUTED, lw=1, ls=(0, (2, 2)))
        ax.text(1.05, ch + 0.015, f"chance {ch:.0%}", fontsize=8, color=MUTED)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Number of learned directions")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axs[0].set_ylabel(f"{RS} gives the invented person's attribute\n(test people)")
    axs[0].set_ylim(0, 1.0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FD / "fig4_learned_directions.png", dpi=180)
    print(f"wrote {FD}/fig4_learned_directions.png")
