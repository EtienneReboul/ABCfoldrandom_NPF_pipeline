"""Two summary figures for the deck (not part of the pipeline).

1. corner_sources.png: for the resolved proteins, which backend and which MSA
   depth produced the models that sit near each corner (alpha >= 0.8).
2. consensus_wide.png: reports/tm_consensus/corners.csv as a 3 x 53 grid.

Run from the repo root:
  /opt/homebrew/Cellar/micromamba/2.8.1/envs/tm-analysis/bin/python \
      presentation/scripts/summary_figures.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

OUT = "presentation/figures/results"
STATES = ["OF", "Occ", "IF"]
BACKENDS = {"boltz": "Boltz-2", "chai1": "Chai-1", "openfold3": "OpenFold3",
            "protenix": "Protenix", "rosettafold3": "RF3"}
DEPTHS = ["full", "max64_ext128", "max32_ext64", "max16_ext32", "max8_ext16",
          "max4_ext8", "max2_ext4", "max1_ext2"]
DEPTH_LBL = ["full", "64:128", "32:64", "16:32", "8:16", "4:8", "2:4", "1:2"]
ALPHA = 0.8

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#888888"})


def corner_sources():
    summ = pd.read_csv("reports/tm_states/tm_states_summary.csv")
    resolved = set(summ.loc[summ.verdict == "resolved", "protein"])
    frames = []
    for f in glob.glob("results/*/tm_states/tm_states.parquet"):
        t = pd.read_parquet(f, columns=["protein", "depth", "backend", "fitted",
                                        "state", "alpha_OF", "alpha_Occ", "alpha_IF"])
        if t.protein.iat[0] in resolved:
            frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    t = t[t.fitted & t.state.isin(STATES)]
    a = np.select([t.state == s for s in STATES],
                  [t[f"alpha_{s}"] for s in STATES])
    t = t[a >= ALPHA]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2),
                             gridspec_kw={"width_ratios": [5, 8]})
    for ax, col, order, labels, title in [
        (axes[0], "backend", list(BACKENDS), list(BACKENDS.values()), "backend"),
        (axes[1], "depth", DEPTHS, DEPTH_LBL, "MSA depth"),
    ]:
        # share of each state's corner models that come from each backend / depth
        ct = pd.crosstab(t[col], t.state).reindex(index=order, columns=STATES).fillna(0)
        share = (ct / ct.sum(axis=0)).T * 100
        ax.imshow(share.values, cmap="Blues", vmin=0, vmax=60, aspect="auto")
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                v = share.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if v > 35 else "#222222")
        ax.set_xticks(range(len(labels)), labels, rotation=30 if col == "depth" else 20)
        ax.set_yticks(range(3), [f"{s}\n(n={int(ct[s].sum()):,})" for s in STATES])
        ax.set_title(f"% of the corner models, by {title}", fontsize=11)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Where the near-corner models (alpha >= {ALPHA}) come from: "
                 f"{len(resolved)} resolved proteins", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/corner_sources.png", dpi=200, facecolor="white")
    print(pd.crosstab(t.backend, t.state, normalize="columns").round(3))
    print(pd.crosstab(t.depth, t.state, normalize="columns").round(3))


def consensus_wide():
    c = pd.read_csv("reports/tm_consensus/corners.csv")
    summ = pd.read_csv("reports/tm_states/tm_states_summary.csv")
    order = summ.protein.tolist()  # pipeline order (NPF1.1 ... NPF8.5)
    unres = set(summ.loc[summ.verdict != "resolved", "protein"])
    colors = {"confirmed": "#4daf4a", "conflict": "#e41a1c",
              "geometry only": "#d9d9d9", "unsupported": "#999999"}
    fig, ax = plt.subplots(figsize=(15, 2.9))
    for j, p in enumerate(order):
        for i, s in enumerate(STATES):
            row = c[(c.protein == p) & (c.corner == s)]
            g = row.grade.iat[0] if len(row) else "unsupported"
            ax.add_patch(plt.Rectangle((j + 0.05, i + 0.05), 0.9, 0.9,
                                       color=colors.get(g, "#999999"), lw=0))
            if g == "conflict":
                ax.text(j + 0.5, i + 0.5, row.proposed.iat[0], ha="center",
                        va="center", fontsize=6.5, color="white", fontweight="bold")
    ax.set_xlim(0, len(order))
    ax.set_ylim(3, 0)
    ax.set_yticks([0.5, 1.5, 2.5], STATES)
    lbl = [p.split("_")[0] + ("*" if p in unres else "") for p in order]
    ax.set_xticks(np.arange(len(order)) + 0.5, lbl, rotation=90, fontsize=8)
    for t, p in zip(ax.get_xticklabels(), order):
        if p in unres:
            t.set_color("#c0392b")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    counts = c.grade.value_counts()
    ax.legend(handles=[Patch(color=v, label=f"{k} ({counts.get(k, 0)})")
                       for k, v in colors.items()],
              loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/consensus_wide.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    corner_sources()
    consensus_wide()
