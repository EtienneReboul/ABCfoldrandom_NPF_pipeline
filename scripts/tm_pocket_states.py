"""
Step 6e: tm_pocket_states: OF / Occ / IF of every fitted model from its
substrate pocket (tm_pockets), not from the PCA corners (step 5, kept
alongside for comparison; its PC1 / PC2 are only the map here).

Label of a model, from the pocket call:
  extra-open -> OF, intra-open -> IF
  occluded   -> Occ if the pocket is also small: volume <= max_vol_ratio x the
                smaller of the protein's OF and IF median volumes (an open
                pocket's volume includes its vestibule). Larger closed pockets
                -> "occluded-large", not a state. With no OF and no IF model
                there is no reference and the label is Occ, vol_ratio = NaN.
  both-open / lateral-only -> "other"; no pocket / error -> "no pocket"

With --sides (scripts/tm_occluded_sides.py) the occluded models are resolved
further, and this changes two things. The thresholds are applied here, not in
that script, so changing them costs a re-label and not the (CAIUS) measurement.

First, a correction. An occluded call only means the pocket has no opening of
its own; when a single side chain is all that separates it from a vestibule
that does open, the model is a pinched OF or IF, not an occluded state
(`thin-extra` / `thin-intra`: gap <= tm_occluded_sides.thin_gap). Those are
relabelled OF / IF *before* the median volumes are taken, so the reference the
occluded-large cut is measured against is itself corrected. Family-wide this
moves about a quarter of the occluded models, and nearly half of the
occluded-large ones.

Second, a split. What remains genuinely sealed may be sealed *towards* one
side -- the outward- / inward-occluded distinction of the alternating-access
cycle -- but only when the two sides are far enough apart to tell:

  margin = |gap_extra - gap_intra| >= min_margin  ->  Occ-OF / Occ-IF
  otherwise                                       ->  Occ, sealed from both

The margin, not the distance, is what decides. A pocket walled off by more
than 6 A on both sides still carries a usable side signal if one wall is
clearly thinner (AUC 0.675), whereas a near-tie does not, however close the
vestibules are. Validated against the Ca bundle opening, which the pocket call
never sees, as the AUC within each protein (pooling proteins is confounded:
they differ in baseline opening). Per margin band: 0.52 below 0.5 A and 0.56
from 0.5-1 A -- chance -- then 0.70, 0.76, 0.82 and 0.94 above. The break at
1 A is sharp, which is where min_margin is set; it labels 81 % of the sealed
models at AUC 0.88 and leaves the rest as Occ. Occ is a state in its own
right: a symmetrically buried pocket, the true occluded intermediate.
A state is "sampled" with >= min_models models from >= min_seeds distinct
(backend, seed) runs; "single backend" flags a state where one backend gives
>= backend_dominance of the models (possible predictor bias, not excluded).

Export: n models per sampled state, the most typical (z-scored distance to the
state's medians of log volume and the two Ca bundle openings), at most
max_per_run per (backend, seed), as pdb.gz pool + symlinks + view.cxc like
step 5. Outputs: tm_pocket_states/{states.parquet,states.json,structures/}.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gemmi  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from abcstore import Store  # noqa: E402
from common import save_fig  # noqa: E402
from tm_states import kabsch  # noqa: E402

BASE = {"extra-open": "OF", "intra-open": "IF", "occluded": "Occ", "both-open": "other", "lateral-only": "other",
        "no pocket": "no pocket", "error": "no pocket"}
# the transport axis as a colour ramp: outward red -> inward blue
STATE_COLORS = {"OF": "#d62728", "Occ-OF": "#f0a30a", "Occ-IF": "#17a398", "IF": "#2457c5", "Occ": "#f0a30a"}
GREY = {"occluded-large": "#9467bd", "other": "#8c8c8c", "no pocket": "#d0d0d0", "Occ": "#c7a76c"}
# Occ keeps the amber of the old three-state scheme; Occ-OF / Occ-IF flank it
STATE_COLORS["Occ"] = "#c7a76c"


def classify(ge, gi, thin_gap, min_margin):
    """Label an occluded model from its two gaps (NaN = no vestibule on that side).

    A gap at or below thin_gap is one side chain: the model is a pinched OF / IF.
    Otherwise a decisive margin gives the side it faces; a near-tie leaves it Occ,
    sealed from both sides.
    """
    e, i = ge.fillna(np.inf), gi.fillna(np.inf)
    near_e = e <= i
    mn, margin = np.minimum(e, i), (e - i).abs()
    out = pd.Series("Occ", index=ge.index, dtype=object)
    out = out.mask(margin >= min_margin, pd.Series(np.where(near_e, "Occ-OF", "Occ-IF"), index=ge.index))
    out = out.mask(mn <= thin_gap, pd.Series(np.where(near_e, "OF", "IF"), index=ge.index))
    return out.mask(~np.isfinite(mn), "Occ")          # no vestibule at all within max_gap


def coarse(lab):
    """Occ-OF / Occ-IF -> Occ, to compare with step 5, which has only three states."""
    return lab.replace({"Occ-OF": "Occ", "Occ-IF": "Occ"})


def agree(lab, old, states):
    """Fraction of models step 5 labelled the same way, over those both gave a state."""
    m = lab.isin(states) & old.isin(["OF", "Occ", "IF"])
    return round(float((coarse(lab) == old)[m].mean()), 3) if m.any() else None


def states_for(sides) -> list[str]:
    """The states that are exported: Occ gains a side-facing pair once the sides are known."""
    return ["OF", "Occ-OF", "Occ", "Occ-IF", "IF"] if sides is not None else ["OF", "Occ", "IF"]


def assign(d, max_ratio, sides=None):
    """sides: the per-model label from classify(), aligned to d (NaN where absent)."""
    lab = d["call"].map(BASE)
    if lab.isna().any():
        raise SystemExit(f"unknown pocket call: {sorted(d.loc[lab.isna(), 'call'].unique())}")
    if sides is not None:
        # a pinched open model is not occluded: correct it BEFORE the medians are taken,
        # so the occluded-large reference below is measured against corrected OF / IF
        for k in ("OF", "IF"):
            lab = lab.mask(lab.eq("Occ") & sides.eq(k), k)
    med = [d.loc[lab == s, "volume"].median() for s in ("OF", "IF") if (lab == s).any()]
    ref = float(min(med)) if med else float("nan")
    ratio = d["volume"] / ref
    lab = lab.mask((lab == "Occ") & (ratio > max_ratio), "occluded-large")
    if sides is not None:                      # what is still sealed: sealed towards which side?
        for k in ("Occ-OF", "Occ-IF"):
            lab = lab.mask(lab.eq("Occ") & sides.eq(k), k)
    return lab, ratio, ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pockets", type=Path, required=True)
    ap.add_argument("--states", type=Path, required=True, help="tm_states.parquet (step 5): store paths, old labels")
    ap.add_argument("--model", type=Path, required=True, help="tm_pca/model.npz")
    ap.add_argument("--cdd", type=Path, required=True)
    ap.add_argument("--sides", type=Path, default=None,
                    help="tm_occluded_sides sides.parquet: splits Occ into Occ-OF / Occ-IF "
                         "and moves the pinched models back to OF / IF")
    ap.add_argument("--thin-gap", type=float, default=2.5, help="<= this: a pinched OF / IF, not occluded")
    ap.add_argument("--min-margin", type=float, default=1.0,
                    help="|gap_extra - gap_intra| below this: no side, the model stays Occ")
    ap.add_argument("--max-vol-ratio", type=float, default=0.4)
    ap.add_argument("--min-models", type=int, default=5)
    ap.add_argument("--min-seeds", type=int, default=2)
    ap.add_argument("--backend-dominance", type=float, default=0.9)
    ap.add_argument("--n-export", type=int, default=20)
    ap.add_argument("--max-per-run", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True, help="states.parquet")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--formats", default="svg")
    a = ap.parse_args()

    d = pd.read_parquet(a.pockets)
    protein = d["protein"].iloc[0]
    sides = None
    if a.sides:
        sd = pd.read_parquet(a.sides)
        sd = sd[sd["status"] == "ok"] if "status" in sd.columns else sd
        key = ["depth", "model_id"]
        m = d[key].merge(sd[key + ["gap_extra", "gap_intra"]], on=key, how="left")
        ge = pd.to_numeric(m["gap_extra"], errors="coerce")
        gi = pd.to_numeric(m["gap_intra"], errors="coerce")
        d["gap_extra"], d["gap_intra"] = ge.to_numpy(), gi.to_numpy()
        d["side_margin"] = (ge.fillna(np.inf) - gi.fillna(np.inf)).abs().replace(np.inf, np.nan).to_numpy()
        sides = classify(ge, gi, a.thin_gap, a.min_margin)
        sides = sides.mask(ge.isna() & gi.isna())
        miss = int((d["call"].eq("occluded") & sides.isna()).sum())
        if miss:
            print(f"[pocket_states] {protein}: {miss} occluded models missing from {a.sides} -> left as Occ")
    STATES = states_for(sides)
    d["pocket_state"], d["vol_ratio"], ref = assign(d, a.max_vol_ratio, sides)
    d["run"] = d["backend"] + "_" + d["seed"].astype(str)
    store = pd.read_parquet(a.states).set_index(["depth", "model_id"])["store"]
    d["exported"] = ""

    sdir = a.out.parent / "structures"
    if sdir.exists():
        shutil.rmtree(sdir)
    (sdir / "pool").mkdir(parents=True)
    z = np.load(a.model)
    tm, mean = z["tm_resids"].astype(int), z["mean"].reshape(-1, 3)
    feats = [f for f in json.loads(a.cdd.read_text())["features"] if "pocket" in (f["description"] or "")]
    show = [f"show :{','.join(str(x) for x in feats[0]['residues'])} atoms", "style stick", "color byhetero"] if feats else []
    info, cxc_all, n_open, stores = {}, ["close"], 0, {}
    for s in STATES:
        g = d[d["pocket_state"] == s]
        bk = g["backend"].value_counts()
        sampled = len(g) >= a.min_models and g["run"].nunique() >= a.min_seeds
        info[s] = {"models": len(g), "runs": int(g["run"].nunique()), "backends": {k: int(v) for k, v in bk.items()},
                   "sampled": bool(sampled),
                   "single_backend": bool(len(g) and bk.iloc[0] / len(g) >= a.backend_dominance),
                   "volume_median": None if g.empty else round(float(g["volume"].median()), 1),
                   "cdd_frac_median": None if g["cdd_frac"].isna().all() else round(float(g["cdd_frac"].median()), 2)}
        (sdir / s).mkdir()
        if not sampled:
            continue
        f = np.c_[np.log(g["volume"]), g["extra_bundle"], g["intra_bundle"]].astype(float)
        sd = f.std(0)
        dist = pd.Series(np.linalg.norm((f - np.median(f, 0)) / np.where(sd > 0, sd, 1), axis=1), index=g.index).sort_values()
        per = g.loc[dist.index].groupby("run").cumcount()
        pick = [k for k in dist.index if per[k] < a.max_per_run][:a.n_export]
        cxc, first = ["close"], n_open + 1
        for rank, k in enumerate(pick, 1):
            r = d.loc[k]
            path = store.loc[(r["depth"], r["model_id"])]
            st = stores.setdefault(path, Store(path))
            res, ca = st.ca(r["model_id"])
            R, t = kabsch(ca[np.isin(res, tm)], mean)
            m = st.structure(r["model_id"])
            m[0].transform_pos_and_adp(gemmi.Transform(gemmi.Mat33(R.tolist()), gemmi.Vec3(*t.tolist())))
            base = f"{r['depth']}__{r['model_id']}.pdb.gz"
            with gzip.open(sdir / "pool" / base, "wt", compresslevel=6) as fh:
                fh.write(m.make_pdb_string())
            link = f"{rank:02d}_v{r['volume']:.0f}__{base}"
            os.symlink(Path("..") / "pool" / base, sdir / s / link)
            d.loc[k, "exported"] = f"{s}/{link}"
            cxc.append(f"open {link} name {s}_{rank:02d}")
            cxc_all.append(f"open {s}/{link} name {s}_{rank:02d}")
        n_open += len(pick)
        info[s]["exported"] = len(pick)
        col = STATE_COLORS[s]
        (sdir / s / f"view_{s}.cxc").write_text(
            "\n".join(cxc + [f"color #1-{len(pick)} {col}", "cartoon", "hide atoms", *show, "view"]) + "\n")
        cxc_all.append(f"color #{first}-{n_open} {col}")
    (sdir / "view.cxc").write_text("\n".join(cxc_all + ["cartoon", "hide atoms", *show, "view"]) + "\n")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(a.out, index=False)
    lab = d["pocket_state"]
    summ = {"protein": protein, "n": len(d), "weak": bool(d["weak"].any()), "volume_ref": None if np.isnan(ref) else round(ref, 1),
            "counts": {k: int(v) for k, v in lab.value_counts().items()}, "states": info,
            "sampled": [s for s in STATES if info[s]["sampled"]],
            "same_as_tm_states": agree(lab, d["state"], STATES)}
    (a.out.parent / "states.json").write_text(json.dumps(summ, indent=1))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    palette = {**{s: STATE_COLORS[s] for s in STATES}, **{k: v for k, v in GREY.items() if k not in STATES}}
    for k, c in palette.items():
        g = d[lab == k]
        if len(g):
            a1.scatter(g["PC1"], g["PC2"], s=5, lw=0, alpha=0.7, c=c, label=f"{k} ({len(g)})", rasterized=True)
            a2.scatter(g["extra_bundle"] - g["intra_bundle"], g["volume"], s=5, lw=0, alpha=0.7, c=c, rasterized=True)
    a1.set_xlabel("PC1")
    a1.set_ylabel("PC2")
    a1.legend(fontsize=8, markerscale=3, frameon=False)
    a2.set_yscale("log")
    a2.set_xlabel("Ca bundle opening, outside - inside (A)")
    a2.set_ylabel("pocket volume (A^3)")
    if not np.isnan(ref):
        a2.axhline(a.max_vol_ratio * ref, color="black", lw=0.8, ls="--")
    fig.suptitle(f"{protein}: states from the pocket; sampled: {', '.join(summ['sampled']) or 'none'}"
                 + (" (no CDD site)" if summ["weak"] else ""), fontsize=11)
    fig.tight_layout()
    save_fig(fig, a.fig, a.formats.split(","))
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
