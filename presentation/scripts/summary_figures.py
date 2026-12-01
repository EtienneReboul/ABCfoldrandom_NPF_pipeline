"""Summary figures for the deck (not part of the pipeline).

state_sources.png: which backend and which MSA depth produced the models of
each pocket state (results/<protein>/tm_pocket_states/states.parquet), over the
proteins of presentation/figures/results/pocket_summary.csv marked trustworthy.

pocket_summary.{csv,svg} and state_dag.svg next to it come from the pipeline's
own scripts, rerun on the current states tables (see main.tex header).

Run from the repo root:
  /opt/homebrew/Cellar/micromamba/2.8.1/envs/tm-analysis/bin/python \
      presentation/scripts/summary_figures.py
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "presentation/figures/results"
STATES = ["OF", "Occ-OF", "Occ", "Occ-IF", "IF"]
BACKENDS = {"boltz": "Boltz-2", "chai1": "Chai-1", "openfold3": "OpenFold3",
            "protenix": "Protenix", "rosettafold3": "RF3"}
DEPTHS = ["full", "max64_ext128", "max32_ext64", "max16_ext32", "max8_ext16",
          "max4_ext8", "max2_ext4", "max1_ext2"]
DEPTH_LBL = ["full", "64:128", "32:64", "16:32", "8:16", "4:8", "2:4", "1:2"]

plt.rcParams.update({"font.size": 11})


def state_sources():
    summ = pd.read_csv(f"{OUT}/pocket_summary.csv")
    keep = set(summ.loc[summ.trustworthy, "protein"])
    t = pd.concat([pd.read_parquet(f, columns=["protein", "depth", "backend", "pocket_state"])
                   for f in glob.glob("results/*/tm_pocket_states/states.parquet")],
                  ignore_index=True)
    t = t[t.protein.isin(keep) & t.pocket_state.isin(STATES)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6),
                             gridspec_kw={"width_ratios": [5, 8]})
    for ax, col, order, labels, title in [
        (axes[0], "backend", list(BACKENDS), list(BACKENDS.values()), "backend"),
        (axes[1], "depth", DEPTHS, DEPTH_LBL, "MSA depth"),
    ]:
        # share of each state's models coming from each backend / depth
        ct = pd.crosstab(t[col], t.pocket_state).reindex(index=order, columns=STATES).fillna(0)
        share = (ct / ct.sum(axis=0)).T * 100
        ax.imshow(share.values, cmap="Blues", vmin=0, vmax=60, aspect="auto")
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                v = share.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if v > 35 else "#222222")
        ax.set_xticks(range(len(labels)), labels, rotation=30 if col == "depth" else 20)
        ax.set_yticks(range(len(STATES)), [f"{s}\n(n={int(ct[s].sum()):,})" for s in STATES],
                      fontsize=9)
        ax.set_title(f"% of the state's models, by {title}", fontsize=11)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Where each pocket state comes from: {len(keep)} trustworthy proteins",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/state_sources.png", dpi=200, facecolor="white")
    print(pd.crosstab(t.backend, t.pocket_state, normalize="columns").round(3)[STATES])
    print(pd.crosstab(t.depth, t.pocket_state, normalize="columns").round(3)[STATES])


if __name__ == "__main__":
    state_sources()
