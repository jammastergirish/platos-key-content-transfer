"""Figure 5: patching only the last name token vs every name token, both directions.

uv run scripts/10_plot_name_tokens.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
SERIES = {"citizenship": "#2a78d6", "occupation": "#eb6834", "tongue": "#1baf7a"}
LABEL = {
    "citizenship": "Nationality",
    "occupation": "Occupation",
    "tongue": "Mother tongue (never trained)",
}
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

PANELS = [
    (
        "Llama → Qwen (Llama fine-tuned)",
        "results/swap/09_all_name_tokens_anylen.json",
        "12",
        "12,8",
        "all_token_rotation",
    ),
    (
        "Qwen → Llama (Qwen fine-tuned)",
        "results/09_all_name_tokens_anylen.json",
        "16",
        "16,8",
        "last_token_rotation",
    ),
]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, (title, path, la, key, rot) in zip(axs, PANELS):
    r = json.loads(Path(path).read_text())
    groups = [
        ("Donor into itself\nlast token", r["self_swap"][la]["last"]),
        ("Donor into itself\nall name tokens", r["self_swap"][la]["all"]),
        ("Across models\nlast token", r["cross"][key]["last_token_rotation"]["last"]),
        ("Across models\nall name tokens", r["cross"][key][rot]["all"]),
    ]
    x = np.arange(len(groups))
    w = 0.26
    for k, rel in enumerate(SERIES):
        v = np.array([g[1][rel]["acc"] for g in groups])
        lo = np.array([g[1][rel]["ci95"][0] for g in groups])
        hi = np.array([g[1][rel]["ci95"][1] for g in groups])
        ax.bar(
            x + (k - 1) * w, v, w - 0.03, color=SERIES[rel], label=LABEL[rel], zorder=3
        )
        ax.errorbar(
            x + (k - 1) * w,
            v,
            yerr=[v - lo, hi - v],
            fmt="none",
            ecolor=INK2,
            elinewidth=1,
            capsize=2,
            zorder=4,
        )
        for xi, vi, h in zip(x + (k - 1) * w, v, hi):
            ax.text(
                xi,
                h + 0.015,
                f"{vi:.0%}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK2,
            )
    ax.axvline(1.5, color="#e6e5e1", lw=1)
    ax.set_xticks(x, [g[0] for g in groups], fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8, zorder=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
axs[0].set_ylabel("Recipient gives the invented\nperson's attribute (test people)")
axs[0].set_ylim(0, 1.12)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/fig5_all_name_tokens.png", dpi=180)
print("wrote figures/fig5_all_name_tokens.png")
