#!/usr/bin/env python
"""
Step 5: tm_geometry: the TM-bundle geometry of every fitted model.

What this used to be (tm_states.py, removed 2026-12-01) also assigned each
model to an OF / Occ / IF corner of the TM-Ca PCA cloud and exported models
per corner. That assignment is gone: the states now come from the pocket
itself (tm_pockets -> tm_pocket_states), which is measured on the structure
rather than inferred from where a model sits in a 2-D projection, and the two
agreed on only 73 % of models. The PCA is kept because it describes the
geometry of the bundle well (PC1 is ~79 % of the TM-Ca variance), not because
it labels states.

What is kept here is the part the pocket branch depends on, and in particular
the only measurement that validates it independently: the **bundle openings**.
Per model, from the Ca atoms alone, how far the TM bundle is open on each side
of the membrane:

  extra_bundle / intra_bundle   outward / inward opening of the whole bundle
  extra_gates  / intra_gates    the same for the gate helices only

These never enter the pocket call, so "Occ-OF models are more outward-open
than Occ-IF ones" is a statement one measurement makes about another.

Output (results/<protein>/tm_states/): tm_geometry.parquet -- one row per
model of tm_pca.parquet, with store path, tm_plddt, fitted, PC1 / PC2 and the
four openings. No structures are exported here; the pocket-first branch does
that for the states it finds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from abcstore import Store
from common import load_topology

# moved here from the removed tm_states.py: the geometry helpers the pocket
# branch still needs (kabsch is imported from this module by tm_pocket_states).
GATE_PAIRS = [(1, 7), (2, 11), (4, 10), (5, 8)]   # MFS gate helix pairs (1-based TM numbers)


def kabsch(P, Q):
    pm, qm = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pm).T @ (Q - qm))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qm - R @ pm


# ── geometry of the cloud ──────────────────────────────────────────────────


def leaflet_sets(topo):
    """Residue numbers per (helix, side): half (bundle) and third (gates) of each helix."""
    half, third = {}, {}
    for h in topo["helices"]:
        r = np.arange(h["start"], h["end"] + 1)
        for side in ("outside", "inside"):
            first = h["start_side"] == side
            nh, nt = max(3, len(r) // 2), max(4, len(r) // 3)
            half[h["index"], side] = r[:nh] if first else r[-nh:]
            third[h["index"], side] = r[:nt] if first else r[-nt:]
    return half, third


def openings(xyz, pos, half, third):
    def cen(res):
        return xyz[[pos[x] for x in res]].mean(0)

    o = {}
    for side, key in (("outside", "extra"), ("inside", "intra")):
        nb = cen(np.concatenate([half[h, side] for h in range(1, 7)]))
        cb = cen(np.concatenate([half[h, side] for h in range(7, 13)]))
        o[f"{key}_bundle"] = float(np.linalg.norm(nb - cb))
        o[f"{key}_gates"] = float(np.mean([np.linalg.norm(cen(third[i, side]) - cen(third[j, side]))
                                           for i, j in GATE_PAIRS]))
    return o



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pca", type=Path, required=True, help="tm_pca.parquet")
    ap.add_argument("--topology", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    topo = load_topology(a.topology)
    protein = topo["protein"]
    if len(topo["helices"]) < 12:
        raise ValueError(f"{protein}: {len(topo['helices'])} TM helices, bundles need 12")
    df = pd.read_parquet(a.pca).reset_index(drop=True)

    half, third = leaflet_sets(topo)
    stores, sel, rows = {}, {}, []
    for r in df.itertuples(index=False):
        if r.store not in stores:
            st = stores[r.store] = Store(r.store)
            at = st.atoms
            i = np.flatnonzero(((at["atom_name"] == "CA") & ~at["het"]).to_numpy())
            sel[r.store] = (i, {int(x): k for k, x in enumerate(at["res_seq"].to_numpy()[i])})
        i, pos = sel[r.store]
        rows.append(openings(stores[r.store].coords(r.model_id)[i], pos, half, third))

    keep = ["protein", "depth", "backend", "seed", "sample", "model_id", "store", "tm_plddt", "fitted",
            "PC1", "PC2"]
    out = pd.concat([df[keep].copy(), pd.DataFrame(rows)], axis=1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    f = out["fitted"].to_numpy()
    print(f"[geometry] {protein}: {len(out)} models, {int(f.sum())} fitted; "
          f"bundle opening (outside - inside) median {(out['extra_bundle'] - out['intra_bundle']).median():.2f} A")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
