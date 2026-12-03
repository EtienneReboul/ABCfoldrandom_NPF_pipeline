#!/usr/bin/env python
"""
The state-annotation DAG: how a fitted model gets its label, which script and
which threshold decides each branch, and how many models take it.

Reads the real tables, so the counts are always the current ones:
  tm_pockets/pockets.parquet          the pocket call of every model
  tm_pocket_states/sides.parquet      the gaps of the occluded ones
  tm_pocket_states/states.parquet     the final label

The side-assignment node carries the evidence for its threshold: the within-
protein AUC of the Ca bundle opening (which the pocket call never sees) per
margin band. Pooling proteins would be confounded, since they differ in
baseline opening.

The side counts use tm_pocket_states.classify() itself, so the DAG cannot drift
from the labelling. A thin wall (min gap <= --thin-gap) is advisory only, as in
tm_occluded_sides (the `kind` column): it is shown as a note, and those models
keep their Occ-OF / Occ-IF / Occ label (no branch back to OF / IF since
2026-12-01).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import save_fig  # noqa: E402
from tm_pocket_states import classify  # noqa: E402

C = {"OF": "#d62728", "Occ-OF": "#f0a30a", "Occ-IF": "#17a398", "IF": "#2457c5", "Occ": "#c7a76c",
     "drop": "#b0b0b0", "step": "#eef2f7", "edge": "#55606e"}


def box(ax, x, y, w, h, text, fc, fontsize=8, bold=False, ec=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec=ec or C["edge"], lw=1.0, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.45)


def arrow(ax, p, q, label="", color=None, fontsize=7, dx=0.0, dy=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11,
                                 lw=1.0, color=color or C["edge"], zorder=1,
                                 shrinkA=2, shrinkB=3))
    if label:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, label, ha="center", va="center",
                fontsize=fontsize, color="#333", zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--thin-gap", type=float, default=2.5,
                    help="advisory only: count of thin-walled occluded models, shown as a note")
    ap.add_argument("--min-margin", type=float, default=1.0,
                    help="|gap_extra - gap_intra| below this: no side, the model stays Occ")
    ap.add_argument("--min-cdd-frac", type=float, default=0.4)
    ap.add_argument("--max-vol-ratio", type=float, default=0.4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--formats", default="svg")
    a = ap.parse_args()

    pk = pd.concat([pd.read_parquet(f) for f in glob.glob(str(a.results / "NPF*/tm_pockets/pockets.parquet"))])
    st = pd.concat([pd.read_parquet(f) for f in glob.glob(str(a.results / "NPF*/tm_pocket_states/states.parquet"))])
    sd = pd.concat([pd.read_parquet(f) for f in glob.glob(str(a.results / "NPF*/tm_pocket_states/sides.parquet"))])
    sd = sd[sd["status"] == "ok"]
    n = len(pk)
    call = pk["call"].value_counts()
    lab = st["pocket_state"].value_counts()

    ge = pd.to_numeric(sd["gap_extra"], errors="coerce").reset_index(drop=True)
    gi = pd.to_numeric(sd["gap_intra"], errors="coerce").reset_index(drop=True)
    side = classify(ge, gi, a.min_margin)
    isolated = ge.isna() & gi.isna()                  # no vestibule within max_gap: stays Occ
    res = {k: int(side.eq(k).sum()) for k in ("Occ-OF", "Occ-IF", "Occ")}
    n_isolated = int(isolated.sum())
    thin_n = int((np.minimum(ge.fillna(np.inf), gi.fillna(np.inf)) <= a.thin_gap).sum())

    fig, ax = plt.subplots(figsize=(14.5, 10.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    box(ax, 5, 9.55, 5.0, 0.52, f"every fitted model   n = {n:,}", "#dfe7f0", 9, True)

    # ---- step 1: the pocket call
    ax.text(0.15, 8.95, "scripts/tm_pockets.py  —  pyKVFinder cavity of every model", fontsize=8.5,
            style="italic", color="#444")
    box(ax, 5, 8.55, 7.8, 0.56,
        "pocket = the cavity lining the most CDD site residues; where do its openings sit?\n"
        f"probe_in 1.4 A · probe_out 8 A · volume_cutoff 100 A$^3$ · min_area 20 A$^2$ · side_z 0.5",
        C["step"], 8)
    arrow(ax, (5, 9.29), (5, 8.83))

    lvl1 = [(1.15, "no pocket", f"no pocket\n{call.get('no pocket', 0):,}", C["drop"],
             f"cdd_frac < {a.min_cdd_frac}"),
            (2.9, "other", f"other\n{call.get('both-open', 0) + call.get('lateral-only', 0):,}", C["drop"],
             "both-open /\nlateral-only"),
            (5.0, "occluded", f"occluded\n{call.get('occluded', 0):,}", C["Occ"], "no opening"),
            (7.1, "extra", f"OF\n{call.get('extra-open', 0):,}", C["OF"], "opening above\nthe mid-plane"),
            (8.85, "intra", f"IF\n{call.get('intra-open', 0):,}", C["IF"], "opening below")]
    for x, _, txt, c, lb in lvl1:
        box(ax, x, 7.45, 1.45, 0.62, txt, c, 8, True)
        arrow(ax, (5, 8.27), (x, 7.78), lb, dy=0.0, fontsize=6.6)

    # ---- step 2: the sides of the occluded ones
    ax.text(0.15, 6.75, "scripts/tm_occluded_sides.py  —  distance from the pocket to the nearest "
            "vestibule on each side (gap_extra, gap_intra)", fontsize=8.5, style="italic", color="#444")
    box(ax, 5, 6.3, 6.4, 0.46, "a vestibule = any other cavity that opens, above min_area", C["step"], 8)
    arrow(ax, (5, 7.14), (5, 6.53))

    ax.text(1.55, 5.3,
            f"advisory only: {thin_n:,} have a thin wall\n(min gap $\\leq$ {a.thin_gap} A, one side chain).\n"
            "They keep their side label:\nno branch back to OF / IF,\nthe gap is a continuum",
            fontsize=7, ha="center", va="center", color="#555",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f4f4f4", ec="#c8c8c8"))

    # ---- step 3: the side assignment, current vs proposed
    ax.text(0.15, 4.52, "scripts/tm_pocket_states.py  —  is it sealed towards one side, "
            "or towards both?", fontsize=8.5, style="italic", color="#444")
    box(ax, 3.1, 3.72, 4.5, 0.82,
        f"margin = |gap_extra - gap_intra| $\\geq$ {a.min_margin} A\n"
        "the nearer vestibule is decisively nearer\n"
        f"$\\to$ Occ-OF {res['Occ-OF']:,}      Occ-IF {res['Occ-IF']:,}",
        "#eaf6ee", 8.2, ec="#2e7d4f")
    box(ax, 7.5, 3.72, 3.3, 0.82,
        f"margin < {a.min_margin} A — a near tie,\n"
        f"or no vestibule within max_gap ({n_isolated:,})\n"
        f"$\\to$ Occ {res['Occ']:,}",
        "#f6f1e4", 8.2, ec="#9a8550")
    arrow(ax, (5, 6.07), (3.1, 4.17))
    arrow(ax, (5, 6.07), (7.5, 4.17))
    ax.text(5.0, 2.82,
            "why 1 A: within-protein AUC of the Ca bundle opening, by margin band\n"
            "(0, 0.5] 0.52   (0.5, 1] 0.56   |   (1, 1.5] 0.70   (1.5, 2] 0.76   (2, 3] 0.82   > 5 A 1.00\n"
            "chance below 1 A, informative above — distance to the vestibule is NOT the discriminator",
            fontsize=7.2, ha="center", color="#333",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6", ec="#d6c36a"))

    # ---- step 4: the volume guard and the final labels
    ax.text(0.15, 2.3, "scripts/tm_pocket_states.py  —  final label", fontsize=8.5, style="italic", color="#444")
    box(ax, 5, 1.92, 7.0, 0.46,
        f"a sealed pocket still larger than {a.max_vol_ratio} x min(median OF, median IF) volume "
        "is not compact: $\\to$ occluded-large", C["step"], 8)
    arrow(ax, (3.1, 3.31), (4.2, 2.15))
    arrow(ax, (7.5, 3.31), (5.8, 2.15))

    final = [(1.3, "OF", lab.get("OF", 0)), (3.1, "Occ-OF", lab.get("Occ-OF", 0)),
             (4.75, "Occ", lab.get("Occ", 0)), (6.4, "Occ-IF", lab.get("Occ-IF", 0)),
             (8.2, "IF", lab.get("IF", 0))]
    for x, s, v in final:
        box(ax, x, 0.95, 1.4, 0.55, f"{s}\n{v:,}", C[s], 8, True)
    box(ax, 9.45, 0.95, 1.0, 0.55, f"occluded-\nlarge\n{lab.get('occluded-large', 0):,}", "#9467bd", 7)
    arrow(ax, (5, 1.69), (4.75, 1.23))
    for x in (1.3, 3.1, 6.4, 8.2, 9.45):
        arrow(ax, (5, 1.69), (x, 1.23))

    ax.text(5, 0.3, "boxes = labels, grey = not a state;  counts are the models in each bin, "
            "from the tables as they stand", fontsize=7, ha="center", color="#666")
    fig.suptitle("How a model gets its conformational state", fontsize=12, y=0.985)
    save_fig(fig, a.out, a.formats.split(","))
    print(f"[dag] sides: Occ-OF {res['Occ-OF']:,}  Occ {res['Occ']:,} (isolated {n_isolated:,})  "
          f"Occ-IF {res['Occ-IF']:,}  (min_margin {a.min_margin} A; thin walls, advisory: {thin_n:,})")
    print(f"[dag] final labels: " + "  ".join(f"{s} {lab.get(s, 0):,}" for s in
                                              ["OF", "Occ-OF", "Occ", "Occ-IF", "IF", "occluded-large"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
