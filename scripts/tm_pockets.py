"""
Step 6d: tm_pockets: the pyKVFinder substrate pocket (tm_cavity.analyse) of
EVERY fitted model of a protein, not only the exported ones: the input of the
pocket-first states (tm_pocket_states). Models are decoded from the store in
memory, superposed on the mean TM frame as the exported ones are, and rounded
to PDB precision; no structure file is written.

Raw models only (minimizing ~200k models is not worth it: it flips ~6 % of the
calls). One failed model becomes call "error" with its message; more than
--max-errors of them fails the job.

--states is tm_states.parquet (step 5), used for the list of fitted models and
their PCA / Ca openings, which are carried over; its OF / Occ / IF labels are
not used.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyKVFinder

import tm_cavity
from abcstore import Store

CARRY = ["protein", "depth", "backend", "seed", "sample", "model_id", "tm_plddt", "PC1", "PC2",
         "extra_bundle", "extra_gates", "intra_bundle", "intra_gates"]


def kabsch(P, Q):   # tm_states.kabsch (that module needs scipy + gemmi)
    pm, qm = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pm).T @ (Q - qm))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qm - R @ pm


def template(store, vdw):
    """pyKVFinder atom table of a store (coordinates are replaced per model)."""
    at = store.atoms.reset_index(drop=True)
    xyz = store.coords(store.models["model_id"].iloc[0])
    keep = np.flatnonzero(~at["het"].to_numpy())
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
        for n, i in enumerate(keep, 1):
            r = at.iloc[i]
            name = r["atom_name"] if len(r["atom_name"]) == 4 else f" {r['atom_name']:<3s}"
            x, y, z = xyz[i]
            fh.write(f"ATOM  {n % 100000:5d} {name:4s} {r['res_name']:>3s} {r['chain'][:1]}{int(r['res_seq']):4d}    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{0:6.2f}          {r['element']:>2s}\n")
    try:
        atomic = pyKVFinder.read_pdb(fh.name, vdw)
    finally:
        os.unlink(fh.name)
    if len(atomic) != len(keep):
        raise RuntimeError(f"{store.path}: read_pdb kept {len(atomic)} of {len(keep)} atoms")
    ok = all(str(a[3]) == at["atom_name"].iloc[i] and int(a[0]) == int(at["res_seq"].iloc[i])
             for a, i in zip(atomic, keep))
    if not ok:
        raise RuntimeError(f"{store.path}: atom order changed by read_pdb")
    return keep, atomic


G: dict = {}


def init(g):
    G.update(g)
    G["vdw"] = pyKVFinder.read_vdw()
    G["store"], G["tpl"] = None, None


def one(job):
    i, path, mid = job
    t0 = time.time()
    try:
        if G["store"] != path:
            G["st"] = Store(path)
            G["tpl"], G["store"] = template(G["st"], G["vdw"]), path
        keep, atomic = G["tpl"]
        res, ca = G["st"].ca(mid)
        m = np.isin(res, G["tm"])
        R, t = kabsch(ca[m], G["mean"])
        xyz = np.round(G["st"].coords(mid)[keep] @ R.T + t, 3)
        a = atomic.copy()
        a[:, 4:7] = xyz
        r = tm_cavity.analyse_atoms(a, G["topo"], G["cdd"], G["par"])
    except Exception as e:  # noqa: BLE001  one model must not lose the protein
        r = {"call": "error", "error": f"{type(e).__name__}: {e}"}
    return i, {**r, "seconds": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True, help="tm_geometry.parquet")
    ap.add_argument("--model", type=Path, required=True, help="tm_pca/model.npz")
    ap.add_argument("--topology", type=Path, required=True)
    ap.add_argument("--cdd", type=Path, required=True)
    ap.add_argument("--volume-cutoff", type=float, default=100.0)
    ap.add_argument("--probe-out", type=float, default=8.0)
    ap.add_argument("--min-area", type=float, default=20.0)
    ap.add_argument("--side-z", type=float, default=0.5)
    ap.add_argument("--min-cdd-frac", type=float, default=0.4)
    ap.add_argument("--max-errors", type=float, default=0.01, help="fraction")
    ap.add_argument("--only", type=Path, default=None, help="parquet with model_id, depth: just these (tests)")
    ap.add_argument("--threads", type=int, default=4, help="worker processes")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    topo = json.loads(a.topology.read_text())
    feats = [f for f in json.loads(a.cdd.read_text())["features"] if "pocket" in (f["description"] or "")]
    df = pd.read_parquet(a.states)
    df = df[df["fitted"].to_numpy()].reset_index(drop=True)      # was: dropna on the alpha weights
    if a.only:
        df = df.merge(pd.read_parquet(a.only)[["model_id", "depth"]].drop_duplicates(), on=["model_id", "depth"])
    df = df.sort_values(["store", "model_id"]).reset_index(drop=True)
    z = np.load(a.model)
    g = {"topo": topo, "cdd": set(feats[0]["residues"]) if feats else set(), "tm": z["tm_resids"].astype(int),
         "mean": z["mean"].reshape(-1, 3),
         "par": SimpleNamespace(volume_cutoff=a.volume_cutoff, probe_out=a.probe_out, min_area=a.min_area,
                                side_z=a.side_z, min_cdd_frac=a.min_cdd_frac, threads=1)}
    jobs = [(i, r.store, r.model_id) for i, r in enumerate(df.itertuples(index=False))]
    out, t0 = [None] * len(jobs), time.time()
    with Pool(a.threads, initializer=init, initargs=(g,), maxtasksperchild=None) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(one, jobs, chunksize=10), 1):
            out[i] = r
            if n % 200 == 0:
                print(f"[tm_pockets] {n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    d = pd.concat([df[CARRY], pd.DataFrame(out)], axis=1)
    for c in ("open_extra", "open_intra", "open_lateral"):
        d[c] = d.get(c, pd.Series(np.nan, index=d.index)).fillna(0.0)
    d["weak"] = not g["cdd"]
    bad = int((d["call"] == "error").sum())
    print(f"[tm_pockets] {topo['protein']}: {len(d)} models, {time.time() - t0:.0f} s, {d['call'].value_counts().to_dict()}")
    if bad:
        print(d.loc[d["call"] == "error", "error"].value_counts().head().to_string())
    if bad > a.max_errors * len(d):
        print(f"ERROR {bad} failed models", flush=True)
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
