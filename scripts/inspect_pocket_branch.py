#!/usr/bin/env python
"""
Inspect the models of one pocket state that sit at the far ends of the two
branches of the TM-PCA arch -- the ones most likely to be a wrong call.

The arch (step 4) runs OF arm -> apex -> IF arm. A state that belongs at the
apex, Occ above all, is suspect when it is called far out on either arm: there
the helix bundle is wide open, so a pocket with no opening is either a genuine
occluded pocket that the geometry does not reflect, or a pyKVFinder artefact
(a site broken into pieces, the opening too narrow for the 1.4 A probe, or an
opening below --min-area).

Stage 1 (this script, needs gemmi): pick the N most extreme models of --state
on each branch, write each as mmCIF **and** PDB in the mean TM frame of step 4
(so the models superpose and the membrane normal is +z), and write
selection.csv with their pipeline metrics. Stage 2
(scripts/inspect_pocket_cavity.py, needs pyKVFinder) reads those PDBs and
exports the detected cavity and its openings, then writes the ChimeraX script.

The apex is the median position of the models in the top --apex-pct of PC2;
a model's branch is the sign of PC1 - PC1(apex) and its rank the distance
from the apex in the (PC1, PC2) plane.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

from abcstore import Store
from tm_geometry import kabsch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True, help="tm_pocket_states/states.parquet")
    ap.add_argument("--tm-states", type=Path, required=True, help="tm_states/tm_states.parquet (store paths)")
    ap.add_argument("--model", type=Path, required=True, help="tm_pca/model.npz")
    ap.add_argument("--state", default="Occ")
    ap.add_argument("--n-per-branch", type=int, default=5)
    ap.add_argument("--apex-pct", type=float, default=1.0, help="%% of highest-PC2 models defining the apex")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    d = pd.read_parquet(a.states)
    protein = d["protein"].iloc[0]
    g = d[d["pocket_state"] == a.state]
    if g.empty:
        raise SystemExit(f"{protein}: no models in state {a.state}")

    apex = d.loc[d["PC2"] >= np.percentile(d["PC2"], 100 - a.apex_pct), ["PC1", "PC2"]].median()
    dist = np.hypot(g["PC1"] - apex["PC1"], g["PC2"] - apex["PC2"])
    branch = np.where(g["PC1"] < apex["PC1"], "low_PC1", "high_PC1")
    g = g.assign(branch=branch, apex_dist=dist)

    pick = (g.sort_values("apex_dist", ascending=False).groupby("branch").head(a.n_per_branch)
            .sort_values(["branch", "apex_dist"], ascending=[True, False]).reset_index(drop=True))
    print(f"[inspect] {protein}: apex at PC1 {apex['PC1']:.1f} / PC2 {apex['PC2']:.1f}; "
          f"{len(g)} {a.state} models, picked {len(pick)}")

    store = pd.read_parquet(a.tm_states).set_index(["depth", "model_id"])["store"]
    z = np.load(a.model)
    tm, mean = z["tm_resids"].astype(int), z["mean"].reshape(-1, 3)
    a.out.mkdir(parents=True, exist_ok=True)
    stores: dict = {}
    names, seen = [], {"low_PC1": 0, "high_PC1": 0}
    for _, r in pick.iterrows():
        path = store.loc[(r["depth"], r["model_id"])]
        st = stores.setdefault(path, Store(path))
        res, ca = st.ca(r["model_id"])
        R, t = kabsch(ca[np.isin(res, tm)], mean)
        m = st.structure(r["model_id"])
        m[0].transform_pos_and_adp(gemmi.Transform(gemmi.Mat33(R.tolist()), gemmi.Vec3(*t.tolist())))
        seen[r["branch"]] += 1
        tag = "A" if r["branch"] == "low_PC1" else "B"       # A = low-PC1 arm, B = high-PC1 arm
        name = (f"{tag}{seen[r['branch']]}_PC1{r['PC1']:+.0f}_v{r['volume']:.0f}"
                f"__{r['depth']}__{r['model_id']}")
        m.setup_entities()
        m.write_pdb(str(a.out / f"{name}.pdb"))
        doc = m.make_mmcif_document()
        doc.write_file(str(a.out / f"{name}.cif"))
        names.append(name)
        print(f"[inspect]   {name}  branch {r['branch']}  apex_dist {r['apex_dist']:.1f}  "
              f"call {r['call']}  cdd_frac {r['cdd_frac']:.2f}  openings '{r['openings']}'")

    cols = ["depth", "backend", "seed", "sample", "model_id", "branch", "apex_dist", "PC1", "PC2",
            "state", "pocket_state", "call", "volume", "area", "cdd_lined", "cdd_frac", "pocket_z",
            "n_cavities", "open_extra", "open_intra", "open_lateral", "openings", "tm_plddt",
            "extra_bundle", "intra_bundle"]
    out = pick[[c for c in cols if c in pick.columns]].assign(name=names)
    out.to_csv(a.out / "selection.csv", index=False)
    (a.out / "apex.json").write_text(json.dumps(
        {"protein": protein, "state": a.state, "apex_PC1": round(float(apex["PC1"]), 2),
         "apex_PC2": round(float(apex["PC2"]), 2), "n_state": int(len(g))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
