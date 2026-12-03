#!/usr/bin/env python
"""
Step 6q (family): tm_pocket_summary: the pocket-first calls of all 53 NPFs in
one table and one figure.

Per protein, from results/<protein>/tm_pocket_states/states.parquet:
  - the call composition (OF / Occ / IF and the three bins that are not a
    state: no pocket, other, occluded-large)
  - which states are *sampled* (>= min_models models from >= min_seeds
    distinct (backend, seed) runs); a state that is not sampled supports no
    claim about that protein
  - whether a sampled state rests on a single backend (>= backend_dominance
    of its models), which is a weaker claim than one several backends agree on
  - the median pocket volume per state
  - two consistency checks that the call itself does not enforce, so they can
    contradict it:
      occ_tightest  both occluded medians (Occ-OF, Occ-IF) are below both the
                    OF and the IF one (an occluded site should be the compact one)
      geom_agrees   OF models have a more outward-open Ca bundle than IF ones
                    (extra_bundle - intra_bundle), by at least min_geom_gap,
                    i.e. the pocket call points the same way as the step-4
                    geometry. The sign alone is too weak a test: the gap is
                    6.7 A for the median NPF and 4.5 A for the next-lowest, so
                    a 2 A floor passes every protein whose two states really
                    are geometrically distinct and fails the one whose OF and
                    IF models are the same shape (NPF2.2, gap 0.07 A).
A protein is called `trustworthy` when OF and IF are sampled, *at least one*
of the three occluded states is sampled, and both consistency checks pass.
That is a statement about the sampling and the internal consistency of this
protein's models, not about the biology.

The occluded requirement is deliberately `any` and not `all three` (user
decision, 2026-12-03). Which occluded bin a model lands in is decided by the
side rule -- a sealed pocket whose two walls differ by >= min_margin is
Occ-OF or Occ-IF, and only a near-symmetric one stays strict `Occ` -- so
strict `Occ` is the *residual* of that split, not the canonical occluded
state. A protein whose sealed models are consistently asymmetric therefore
has few or no strict `Occ` models however well it samples the occluded
conformation. NPF3.1 is the case that forced this: 151 Occ-OF + 22 Occ-IF +
3 strict Occ, geom_gap 7.94 A, and it is the best-characterised GA importer
in the family -- excluding it for having only 3 models in the residual bin
would have been an artefact of the vocabulary. `trustworthy_strict` keeps the
old all-five definition for anyone who wants it; 49/53 pass the relaxed test
against 44/53 the strict one.

Outputs: summary.csv (one row per protein) and a figure with four panels
sharing the protein axis: composition, sampled states, median volume per
state, and the size of the geometric cross-check (geom_gap).

There used to be a fifth number here, `same_as_tm_states`: the agreement with
the PCA-extremity labels of step 5. Step 5's GMM / geometry assignment was
removed from the pipeline on 2026-12-01, so there is nothing left to agree
with -- the `state` column still sitting in states.parquet is a fossil carried
through from pockets.parquet and will vanish the next time tm_pockets runs.
The last panel shows geom_gap instead, which is the honest cross-check: the Ca
bundle opening never enters the pocket call, so OF-minus-IF on it is
independent evidence that the two calls point the same way.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import save_fig  # noqa: E402

STATES = ["OF", "Occ-OF", "Occ", "Occ-IF", "IF"]
BINS = STATES + ["occluded-large", "other", "no pocket"]
COLORS = {"OF": "#d62728", "Occ-OF": "#f0a30a", "Occ-IF": "#17a398", "IF": "#2457c5",
          "Occ": "#c7a76c", "occluded-large": "#9467bd", "other": "#8c8c8c", "no pocket": "#d0d0d0"}
OCC = ["Occ-OF", "Occ", "Occ-IF"]


def ncol(b: str) -> str:
    """Count column for a bin: 'Occ-OF' -> 'n_Occ_OF' (csv-safe, one spelling everywhere)."""
    return "n_" + b.replace(" ", "_").replace("-", "_")


def subfamily(p: str) -> str:
    return p.split("_")[0].split(".")[0]           # NPF6.1_Q9LYR6 -> NPF6


def one(table: Path, min_models: int, min_seeds: int, dominance: float, min_gap: float) -> dict:
    d = pd.read_parquet(table)
    protein = d["protein"].iloc[0]
    js = table.parent / "states.json"
    info = json.loads(js.read_text())["states"] if js.exists() else {}
    lab = d["pocket_state"]
    row = {"protein": protein, "subfamily": subfamily(protein), "n_models": len(d),
           "no_cdd_site": bool(d["weak"].any())}
    for b in BINS:
        row[ncol(b)] = int((lab == b).sum())
    row["frac_called"] = round(float(lab.isin(STATES).mean()), 3)

    vols = {}
    for s in STATES:
        g = d[lab == s]
        i = info.get(s, {})
        sampled = i.get("sampled")
        if sampled is None:                        # states.json absent: recompute
            sampled = len(g) >= min_models and g["run"].nunique() >= min_seeds
        bk = g["backend"].value_counts()
        row[f"{s}_sampled"] = bool(sampled)
        row[f"{s}_models"] = len(g)
        row[f"{s}_runs"] = int(g["run"].nunique())
        row[f"{s}_single_backend"] = bool(len(g) and bk.iloc[0] / len(g) >= dominance)
        row[f"{s}_top_backend"] = bk.index[0] if len(bk) else ""
        v = float(g["volume"].median()) if len(g) else float("nan")
        vols[s] = v
        row[f"{s}_volume_median"] = None if np.isnan(v) else round(v, 1)
        row[f"{s}_cdd_frac_median"] = None if g["cdd_frac"].isna().all() else round(float(g["cdd_frac"].median()), 2)

    # consistency checks the call does not enforce
    occ = [vols[s] for s in OCC if np.isfinite(vols[s])]
    row["occ_tightest"] = bool(occ and np.isfinite([vols["OF"], vols["IF"]]).all()
                               and max(occ) < min(vols["OF"], vols["IF"]))
    bo = d.loc[lab == "OF", "extra_bundle"] - d.loc[lab == "OF", "intra_bundle"]
    bi = d.loc[lab == "IF", "extra_bundle"] - d.loc[lab == "IF", "intra_bundle"]
    row["geom_agrees"] = bool(len(bo) and len(bi) and bo.median() - bi.median() >= min_gap)
    row["geom_gap"] = None if not (len(bo) and len(bi)) else round(float(bo.median() - bi.median()), 2)

    # `any` occluded, not `all three`: strict Occ is the residual of the side
    # split, so a protein with consistently asymmetric walls can sample the
    # occluded conformation well and still have almost no strict Occ (see the
    # module docstring). Both flags are written; the strict one is the old test.
    row["n_occ_sampled"] = int(sum(row[f"{s}_sampled"] for s in OCC))
    row["trustworthy"] = bool(row["OF_sampled"] and row["IF_sampled"]
                              and row["n_occ_sampled"] >= 1
                              and row["occ_tightest"] and row["geom_agrees"])
    row["trustworthy_strict"] = bool(all(row[f"{s}_sampled"] for s in STATES)
                                     and row["occ_tightest"] and row["geom_agrees"])
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, nargs="+", required=True)
    ap.add_argument("--min-models", type=int, default=5)
    ap.add_argument("--min-seeds", type=int, default=2)
    ap.add_argument("--backend-dominance", type=float, default=0.9)
    ap.add_argument("--min-geom-gap", type=float, default=2.0,
                    help="A of Ca bundle opening by which OF must exceed IF (see geom_agrees)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--formats", default="svg")
    a = ap.parse_args()

    min_gap = a.min_geom_gap
    t = pd.DataFrame([one(x, a.min_models, a.min_seeds, a.backend_dominance, min_gap) for x in a.tables])
    # NPF2.10 after NPF2.9, not after NPF2.1: sort on the two numbers, not the string
    num = t["protein"].str.extract(r"NPF(\d+)\.(\d+)").astype(int)
    t = t.assign(_a=num[0], _b=num[1]).sort_values(["_a", "_b"]).drop(columns=["_a", "_b"]).reset_index(drop=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)

    name = [p.split("_")[0] for p in t["protein"]]
    x = np.arange(len(t))
    fig, axes = plt.subplots(4, 1, figsize=(max(12, 0.3 * len(t)), 12), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 0.9, 2.0, 1.3]})

    # 1. call composition
    ax = axes[0]
    bot = np.zeros(len(t))
    for b in BINS:
        v = t[ncol(b)].to_numpy() / t["n_models"].to_numpy()
        ax.bar(x, v, bottom=bot, color=COLORS[b], width=0.82, label=b, lw=0)
        bot += v
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of models")
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))

    # 2. sampled states (and single-backend ones hatched)
    ax = axes[1]
    top = len(STATES) - 1                      # STATES order downwards: OF at the top
    for j, s in enumerate(STATES):
        ok = t[f"{s}_sampled"].to_numpy()
        single = t[f"{s}_single_backend"].to_numpy() & ok
        ax.scatter(x[ok], np.full(ok.sum(), top - j), s=42, marker="s", color=COLORS[s], lw=0)
        ax.scatter(x[single], np.full(single.sum(), top - j), s=16, marker="x", color="white", lw=1.2)
        ax.scatter(x[~ok], np.full((~ok).sum(), top - j), s=42, marker="s",
                   facecolor="none", edgecolor=COLORS[s], lw=0.8)
    ax.set_yticks(list(range(top, -1, -1)))
    ax.set_yticklabels(STATES)
    ax.set_ylim(-0.6, top + 0.6)
    ax.set_ylabel("sampled")
    ax.text(1.002, 0.5, "open = not sampled\nx = one backend", transform=ax.transAxes, fontsize=7, va="center")

    # 3. median pocket volume per state
    ax = axes[2]
    for s in STATES:
        v = pd.to_numeric(t[f"{s}_volume_median"], errors="coerce")
        ax.plot(x, v, "o-", ms=4, lw=0.8, color=COLORS[s], label=s, alpha=0.85)
    bad = ~t["occ_tightest"].to_numpy()
    if bad.any():
        ax.scatter(x[bad], pd.to_numeric(t["Occ-IF_volume_median"], errors="coerce").to_numpy()[bad],
                   s=110, marker="o", facecolor="none", edgecolor="black", lw=1.3, zorder=5,
                   label="Occ not tightest")
    ax.set_yscale("log")
    ax.set_ylabel("median pocket volume (A^3)")
    ax.legend(fontsize=8, frameon=False, ncol=4)
    ax.grid(axis="y", alpha=0.3)

    # 4. the independent geometric cross-check: how much more outward-open the
    # OF models' Ca bundle is than the IF ones'. The bundle never enters the
    # pocket call, so this is evidence and not a restatement of panel 1.
    ax = axes[3]
    gg = pd.to_numeric(t["geom_gap"], errors="coerce").to_numpy()
    ax.bar(x, gg, color=["#4c9f70" if g else "#c0392b" for g in t["geom_agrees"]], width=0.82, lw=0)
    ax.axhline(min_gap, color="black", lw=0.7, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Ca bundle opening\nOF - IF (A)")
    ax.text(1.002, 0.5, f"dashed = {min_gap:g} A floor\nred = fails it", transform=ax.transAxes,
            fontsize=7, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels(name, rotation=90, fontsize=7)
    for ax in axes:
        ax.margins(x=0.005)

    nt = int(t["trustworthy"].sum())
    ns = int(t["trustworthy_strict"].sum())
    fig.suptitle(f"States from the pocket (pyKVFinder), all {len(t)} NPFs: "
                 f"{nt} with OF, IF and >= 1 occluded state sampled and both consistency "
                 f"checks passed ({ns} with all {len(STATES)})",
                 fontsize=11, y=0.995)
    fig.tight_layout()
    save_fig(fig, a.fig, a.formats.split(","))

    print(f"[summary] {len(t)} proteins, {t['n_models'].sum()} models, "
          f"{100 * (t[[ncol(s) for s in STATES]].sum().sum() / t['n_models'].sum()):.1f}% "
          f"called {' / '.join(STATES)}")
    print(f"[summary] trustworthy: {nt}/{len(t)} (OF + IF + >= 1 occluded); "
          f"strict (all {len(STATES)}): {ns}/{len(t)}")
    for col, msg in [("occ_tightest", "Occ is NOT the tightest state"), ("geom_agrees", "geometry disagrees")]:
        bad = t.loc[~t[col], "protein"].tolist()
        if bad:
            print(f"[summary] {msg}: {', '.join(p.split('_')[0] for p in bad)}")
    for s in STATES:
        bad = t.loc[~t[f"{s}_sampled"], "protein"].tolist()
        if bad:
            print(f"[summary] {s} not sampled: {', '.join(p.split('_')[0] for p in bad)}")
        one_bk = t.loc[t[f"{s}_single_backend"] & t[f"{s}_sampled"], "protein"].tolist()
        if one_bk:
            print(f"[summary] {s} rests on a single backend: {', '.join(p.split('_')[0] for p in one_bk)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
