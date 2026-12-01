#!/usr/bin/env python
"""
Outward-occluded vs inward-occluded: which side an occluded pocket is sealed
*towards*.

tm_pockets calls a model occluded when its substrate pocket has no opening of
its own. That hides two different things, as the NPF5.3 branch check showed
(exported/NPF5.3_*_Occ_branch_check):

  * a pocket sealed from an open vestibule by a single side chain, which
    pyKVFinder cannot pass with its 1.4 A probe although a substrate would --
    not an occluded state at all, but a pinched OF or IF model;
  * a pocket genuinely walled off, but with the vestibule it faces on one
    particular side -- the outward-occluded / inward-occluded distinction of
    the alternating-access cycle, which the pipeline has never recorded.

Both come from the same measurement. For each occluded model this script finds
every *vestibule* (a cavity with an opening of its own, above --min-area) and
reports, separately for the two sides of the membrane, the nearest one:

  gap_extra / gap_intra   shortest distance from the pocket to a vestibule that
                          opens extracellularly / intracellularly (A)
  vol_*, cdd_*, area_*    its volume, how many CDD site residues it lines, and
                          the area it opens by

`side` is the side of the smaller gap; `kind` is
  thin-<side>   the gap is <= --thin-gap: a pinched open model, not occluded
  <side>-occluded  a genuine wall, facing that side
  isolated      no vestibule within --max-gap on either side

--thin-gap defaults to 2.0 A: pyKVFinder fills with a 1.4 A probe on a 0.6 A
grid, so a gap at or below that is one side chain and below what the probe can
pass. Check the gap histogram (--out table) before trusting the default on a
new data set.

Costs about as much as tm_pockets per model, but runs only on the occluded
ones (10 % of the models), so ~2 CPU-h per protein.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyKVFinder

import tm_cavity
from abcstore import Store
from tm_cavity import PROBE_IN, REMOVAL, STEP, label, membrane_frame
from tm_pockets import kabsch, template

CARRY = ["protein", "depth", "backend", "seed", "sample", "model_id", "store", "PC1", "PC2",
         "extra_bundle", "intra_bundle"]
G: dict = {}


def init(g):
    G.update(g)
    G["vdw"] = pyKVFinder.read_vdw()
    G["store"], G["tpl"] = None, None


def min_gap(P, Q, block=2048):
    """Shortest distance between two grids, in blocks (the product can be huge)."""
    best = np.inf
    for i in range(0, len(Q), block):
        q = Q[i:i + block]
        best = min(best, float(np.sqrt(((q[:, None, :] - P[None, :, :]) ** 2).sum(-1)).min()))
    return best


def one(job):
    i, path, mid = job
    t0 = time.time()
    try:
        if G["store"] != path:
            G["st"] = Store(path)
            G["tpl"], G["store"] = template(G["st"], G["vdw"]), path
        keep, atomic = G["tpl"]
        res, ca = G["st"].ca(mid)
        R, t = kabsch(ca[np.isin(res, G["tm"])], G["mean"])
        a = atomic.copy()
        a[:, 4:7] = np.round(G["st"].coords(mid)[keep] @ R.T + t, 3)
        a = a[[not str(n).startswith("H") for n in a[:, 3]]]
        p, cdd = G["par"], G["cdd"]

        ctr, nrm, H = membrane_frame(a, G["topo"])
        verts = pyKVFinder.get_vertices(a, probe_out=p.probe_out, step=STEP)
        o = verts[0]
        ncav, cav = pyKVFinder.detect(a, verts, step=STEP, probe_in=PROBE_IN, probe_out=p.probe_out,
                                      removal_distance=REMOVAL, volume_cutoff=p.volume_cutoff, nthreads=1)
        if ncav == 0:
            return i, {"status": "no cavity", "seconds": time.time() - t0}
        _, vol, _ = pyKVFinder.spatial(cav, step=STEP, nthreads=1)
        names = sorted(vol)
        con = pyKVFinder.constitutional(cav, a, verts, step=STEP, probe_in=PROBE_IN,
                                        ignore_backbone=False, nthreads=1)
        lined = {k: {int(x[0]) for x in con.get(k, [])} & cdd for k in names}
        best = max(names, key=lambda k: (len(lined[k]), vol[k]))
        row = {"pocket": best, "volume": float(vol[best]), "cdd_frac": len(lined[best]) / len(cdd),
               "n_cavities": int(ncav)}

        depths, _, _ = pyKVFinder.depth(cav, step=STEP, nthreads=1)
        _, opg, oparea = pyKVFinder.openings(cav, depths, step=STEP, nthreads=1)
        P = o + np.argwhere(cav == label(best)) * STEP
        row["pocket_z"] = float(((P - ctr) @ nrm).mean() / H)

        # every other cavity that opens, by the side it opens to
        side_best = {}
        for k in names:
            if k == best:
                continue
            for op, ar in oparea.get(k, {}).items():
                if ar < p.min_area:
                    continue
                z = float(((o + np.argwhere(opg == label(op)) * STEP - ctr) @ nrm).mean() / H)
                s = "extra" if z > p.side_z else "intra" if z < -p.side_z else "lateral"
                if s == "lateral":
                    continue
                prev = side_best.get((k, s), 0.0)
                side_best[(k, s)] = prev + float(ar)
        gaps = {}
        for (k, s), ar in side_best.items():
            Q = o + np.argwhere(cav == label(k)) * STEP
            g = min_gap(P, Q)
            if s not in gaps or g < gaps[s][0]:
                gaps[s] = (g, float(vol[k]), len(lined[k]), ar)
        for s in ("extra", "intra"):
            g = gaps.get(s)
            row[f"gap_{s}"] = None if g is None else round(g[0], 2)
            row[f"vol_{s}"] = None if g is None else round(g[1], 1)
            row[f"cdd_{s}"] = None if g is None else g[2]
            row[f"area_{s}"] = None if g is None else round(g[3], 1)

        ge = row["gap_extra"] if row["gap_extra"] is not None else np.inf
        gi = row["gap_intra"] if row["gap_intra"] is not None else np.inf
        if min(ge, gi) > p.max_gap:
            row.update(side="none", kind="isolated", gap=None)
        else:
            s = "extra" if ge <= gi else "intra"
            g = min(ge, gi)
            row.update(side=s, gap=round(float(g), 2),
                       kind=f"thin-{s}" if g <= p.thin_gap else f"{s}-occluded")
        row["status"] = "ok"
        return i, {**row, "seconds": time.time() - t0}
    except Exception as e:  # noqa: BLE001
        return i, {"status": f"{type(e).__name__}: {e}", "seconds": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pockets", type=Path, required=True, help="tm_pockets/pockets.parquet")
    ap.add_argument("--tm-states", type=Path, required=True, help="tm_states.parquet (store paths)")
    ap.add_argument("--model", type=Path, required=True, help="tm_pca/model.npz")
    ap.add_argument("--topology", type=Path, required=True)
    ap.add_argument("--cdd", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=0, help="test: this many models, spread over the arch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--volume-cutoff", type=float, default=100.0)
    ap.add_argument("--probe-out", type=float, default=8.0)
    ap.add_argument("--min-area", type=float, default=20.0)
    ap.add_argument("--side-z", type=float, default=0.5)
    ap.add_argument("--thin-gap", type=float, default=2.0)
    ap.add_argument("--max-gap", type=float, default=15.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    topo = json.loads(a.topology.read_text())
    feats = [f for f in json.loads(a.cdd.read_text())["features"] if "pocket" in (f["description"] or "")]
    if not feats:
        raise SystemExit(f"{a.cdd}: no CDD pocket feature (this analysis needs the site)")
    # the occluded models, straight from the pocket call: this is exactly the set
    # tm_pocket_states would label Occ + occluded-large, but taking it from
    # pockets.parquet keeps this step upstream of the states (no dependency cycle)
    d = pd.read_parquet(a.pockets)
    d = d[d["call"] == "occluded"].reset_index(drop=True)
    store = pd.read_parquet(a.tm_states).set_index(["depth", "model_id"])["store"]
    d["store"] = [store.loc[(x, y)] for x, y in zip(d["depth"], d["model_id"])]
    if a.sample and len(d) > a.sample:        # spread over PC1 so both arms and the apex are in
        q = pd.qcut(d["PC1"], min(a.sample, 10), labels=False, duplicates="drop")
        per = max(1, a.sample // (int(q.max()) + 1))
        idx = [i for _, g in d.groupby(q) for i in g.sample(min(len(g), per), random_state=a.seed).index]
        d = d.loc[sorted(idx)].reset_index(drop=True)
    if d.empty:
        raise SystemExit("no occluded models")
    z = np.load(a.model)
    g = {"topo": topo, "cdd": set(feats[0]["residues"]), "tm": z["tm_resids"].astype(int),
         "mean": z["mean"].reshape(-1, 3),
         "par": SimpleNamespace(volume_cutoff=a.volume_cutoff, probe_out=a.probe_out, min_area=a.min_area,
                                side_z=a.side_z, thin_gap=a.thin_gap, max_gap=a.max_gap)}
    d = d.sort_values(["store", "model_id"]).reset_index(drop=True)
    jobs = [(i, r.store, r.model_id) for i, r in enumerate(d.itertuples(index=False))]
    out, t0 = [None] * len(jobs), time.time()
    with Pool(a.threads, initializer=init, initargs=(g,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(one, jobs, chunksize=4), 1):
            out[i] = r
            if n % 50 == 0:
                print(f"[sides] {n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    t = pd.concat([d[[c for c in CARRY if c in d.columns]], pd.DataFrame(out)], axis=1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(a.out, index=False)

    ok = t["status"] == "ok"
    print(f"[sides] {int(ok.sum())}/{len(t)} ok in {time.time() - t0:.0f} s "
          f"({(time.time() - t0) / max(len(t), 1):.1f} s/model)")
    if (~ok).any():
        print("[sides] failures:", t.loc[~ok, "status"].value_counts().head(3).to_dict())
    print(t[ok]["kind"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
