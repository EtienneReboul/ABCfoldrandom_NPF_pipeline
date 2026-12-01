#!/usr/bin/env python
"""
Stage 2 of the branch inspection (stage 1: scripts/inspect_pocket_branch.py).

Re-runs pyKVFinder on the PDBs stage 1 wrote, with the pipeline's own settings
and its own code (tm_cavity.analyse_atoms), and exports what the pipeline only
ever recorded as numbers:

  <name>_cavity.pdb    the grid points of the pocket that was called, so the
                       shape and the extent of the cavity can be seen
  <name>_openings.pdb  the opening grid points, if any (an occluded call must
                       have none above --min-area: that is what makes it Occ)
  <name>_allcav.pdb    every other cavity of the model, to see whether the
                       site is really sealed or merely broken into pieces that
                       the pipeline then scores separately

The decisive number for a false positive is `gap_to_largest`: the shortest
distance between the called pocket and the largest other cavity. pyKVFinder
fills with a 1.4 A probe on a 0.6 A grid, so a gap of about 2 A or less is a
single side chain, often a single rotamer, standing between the "occluded"
pocket and whatever that neighbour is. If the neighbour is a vestibule that
opens to one side and lines much of the same CDD site, the occluded call is an
artefact of that one side chain and the model is really open. A gap of several
A is a genuine wall and the call stands.

It re-derives the call and checks it against the pipeline's (selection.csv):
a mismatch would mean the exported coordinates are not the ones that were
scored, and is reported as FAIL.

Finally it writes inspect.cxc for ChimeraX: all models superposed in the mean
TM frame, cavity points as spheres, CDD site residues as sticks, the two
branches in different colours, plus a per-model view_<name>.cxc.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyKVFinder

import tm_cavity
from tm_cavity import PROBE_IN, REMOVAL, STEP, label

BRANCH_COLOR = {"low_PC1": "#2457c5", "high_PC1": "#d62728"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True, help="output dir of inspect_pocket_branch.py")
    ap.add_argument("--topology", type=Path, required=True)
    ap.add_argument("--cdd", type=Path, required=True)
    ap.add_argument("--volume-cutoff", type=float, default=100.0)
    ap.add_argument("--probe-out", type=float, default=8.0)
    ap.add_argument("--min-area", type=float, default=20.0)
    ap.add_argument("--side-z", type=float, default=0.5)
    ap.add_argument("--min-cdd-frac", type=float, default=0.4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    topo = json.loads(a.topology.read_text())
    feats = [f for f in json.loads(a.cdd.read_text())["features"] if "pocket" in (f["description"] or "")]
    site = sorted(feats[0]["residues"]) if feats else []
    cdd = set(site)
    par = SimpleNamespace(volume_cutoff=a.volume_cutoff, probe_out=a.probe_out, min_area=a.min_area,
                          side_z=a.side_z, min_cdd_frac=a.min_cdd_frac, threads=a.threads)
    vdw = pyKVFinder.read_vdw()
    sel = pd.read_csv(a.dir / "selection.csv")

    rows = []
    for r in sel.itertuples(index=False):
        pdb = a.dir / f"{r.name}.pdb"
        atomic = pyKVFinder.read_pdb(str(pdb), vdw)
        got = tm_cavity.analyse_atoms(atomic, topo, cdd, par)

        heavy = atomic[[not str(n).startswith("H") for n in atomic[:, 3]]]
        verts = pyKVFinder.get_vertices(heavy, probe_out=a.probe_out, step=STEP)
        ncav, cav = pyKVFinder.detect(heavy, verts, step=STEP, probe_in=PROBE_IN, probe_out=a.probe_out,
                                      removal_distance=REMOVAL, volume_cutoff=a.volume_cutoff,
                                      nthreads=a.threads)
        _, vol, _ = pyKVFinder.spatial(cav, step=STEP, nthreads=a.threads)
        ctr, nrm, H = tm_cavity.membrane_frame(heavy, topo)
        best = got.get("pocket")
        if best:
            pyKVFinder.export(str(a.dir / f"{r.name}_cavity.pdb"), cav, None, verts, step=STEP, selection=[best])
            others = [k for k in sorted(vol) if k != best]
            if others:
                pyKVFinder.export(str(a.dir / f"{r.name}_allcav.pdb"), cav, None, verts, step=STEP,
                                  selection=others)
            depths, _, _ = pyKVFinder.depth(cav, step=STEP, nthreads=a.threads)
            nop, opg, oparea = pyKVFinder.openings(cav, depths, step=STEP, selection=[best], nthreads=a.threads)
            if nop:
                pyKVFinder.export_openings(str(a.dir / f"{r.name}_openings.pdb"), opg, verts, step=STEP)
        else:
            others, oparea = sorted(vol), {}

        # the largest other cavity: how far, what it lines, where it opens
        big = {"gap_to_largest": None, "largest_volume": None, "largest_cdd_lined": None,
               "largest_z": None, "largest_openings": ""}
        if best and others:
            b = max(others, key=lambda k: vol[k])
            P = verts[0] + np.argwhere(cav == label(best)) * STEP
            Q = verts[0] + np.argwhere(cav == label(b)) * STEP
            d2 = ((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1) if len(Q) * len(P) < 4e7 else None
            res = pyKVFinder.constitutional(cav, heavy, verts, step=STEP, probe_in=PROBE_IN,
                                            ignore_backbone=False, nthreads=a.threads)
            _, bopg, bopa = pyKVFinder.openings(cav, depths, step=STEP, selection=[b], nthreads=a.threads)
            sides = []
            for o, ar in bopa.get(b, {}).items():
                z = float(((verts[0] + np.argwhere(bopg == label(o)) * STEP - ctr) @ nrm).mean() / H)
                sides.append(f"{'extra' if z > a.side_z else 'intra' if z < -a.side_z else 'lateral'}:{ar:.0f}")
            big = {"gap_to_largest": None if d2 is None else round(float(np.sqrt(d2.min())), 2),
                   "largest_volume": round(float(vol[b]), 1),
                   "largest_cdd_lined": len({int(x[0]) for x in res.get(b, [])} & cdd),
                   "largest_z": round(float(((Q - ctr) @ nrm).mean() / H), 2),
                   "largest_openings": "; ".join(sides) or "none"}
        near = sorted((round(float(vol[k]), 1) for k in others), reverse=True)[:5]
        ok = got.get("call") == r.call
        rows.append({"name": r.name, "branch": r.branch, "stored_call": r.call, "recomputed_call": got.get("call"),
                     "match": ok, "volume": round(float(got.get("volume", float("nan"))), 1),
                     "cdd_frac": round(float(got.get("cdd_frac", float("nan"))), 3),
                     "n_cavities": got.get("n_cavities"),
                     "pocket_z": round(float(got.get("pocket_z", float("nan"))), 2),
                     "openings_any_area": "; ".join(f"{o}:{ar:.0f}" for o, ar in oparea.get(best, {}).items()),
                     **big, "other_cavity_volumes": ", ".join(str(x) for x in near)})
        print(f"[cavity] {r.name}: {got.get('call')} "
              f"({'OK' if ok else 'FAIL, stored ' + str(r.call)}), vol {got.get('volume', 0):.0f}, "
              f"cdd_frac {got.get('cdd_frac', float('nan')):.2f}, {got.get('n_cavities')} cavities, "
              f"openings(any area) {rows[-1]['openings_any_area'] or 'none'}\n"
              f"           largest other cavity: {big['largest_volume']} A^3 at "
              f"{big['gap_to_largest']} A, lines {big['largest_cdd_lined']} site residues, "
              f"opens {big['largest_openings']}")

    t = pd.DataFrame(rows)
    t.to_csv(a.dir / "cavity_check.csv", index=False)
    print(f"\n[cavity] call reproduced for {int(t['match'].sum())}/{len(t)} models")
    g = pd.to_numeric(t["gap_to_largest"], errors="coerce")
    thin = t[g <= 2.0]
    if len(thin):
        print(f"[cavity] SUSPECT: {len(thin)} model(s) sealed off by <= 2 A from the largest cavity "
              f"(one side chain): {', '.join(thin['name'].str.slice(0, 2))}")

    # ChimeraX: everything superposed, cavity as spheres, CDD site as sticks
    show = f"show :{','.join(str(x) for x in site)} atoms" if site else ""
    lines = [f"# {a.dir.name}: {len(sel)} models at the ends of the two PCA branches",
             "# cavity points = spheres, CDD substrate site = sticks, membrane normal = +z", "close"]
    n = 0
    per = {}
    for r in sel.itertuples(index=False):
        pieces = [(f"{r.name}.pdb", "model"), (f"{r.name}_cavity.pdb", "cavity"),
                  (f"{r.name}_openings.pdb", "openings"), (f"{r.name}_allcav.pdb", "othercav")]
        ids = []
        for f, kind in pieces:
            if not (a.dir / f).exists():
                continue
            n += 1
            ids.append((n, kind))
            lines.append(f"open {f} name {r.name}_{kind}")
        per[r.name] = ids
        col = BRANCH_COLOR.get(r.branch, "#888888")
        for i, kind in ids:
            if kind == "model":
                lines += [f"color #{i} {col}", f"cartoon #{i}", f"hide #{i} atoms"]
                if show:
                    lines.append(show.replace("show :", f"show #{i}:"))
                    lines.append(f"style #{i} stick")
            elif kind == "cavity":
                lines += [f"style #{i} sphere", f"size #{i} atomRadius 0.35", f"color #{i} #f0a30a"]
            elif kind == "openings":
                lines += [f"style #{i} sphere", f"size #{i} atomRadius 0.45", f"color #{i} #00b050"]
            else:
                lines += [f"style #{i} sphere", f"size #{i} atomRadius 0.25", f"color #{i} #d0d0d0",
                          f"hide #{i} models"]
    lines += ["set bgColor white", "lighting soft", "view",
              "# the grey 'othercav' models are hidden: `show #N models` to check fragmentation"]
    (a.dir / "inspect.cxc").write_text("\n".join(lines) + "\n")

    for r in sel.itertuples(index=False):
        one = ["close"]
        k = 0
        for f, kind in [(f"{r.name}.pdb", "model"), (f"{r.name}_cavity.pdb", "cavity"),
                        (f"{r.name}_openings.pdb", "openings"), (f"{r.name}_allcav.pdb", "othercav")]:
            if not (a.dir / f).exists():
                continue
            k += 1
            one.append(f"open {f} name {kind}")
            if kind == "model":
                one += [f"cartoon #{k}", f"hide #{k} atoms", f"color #{k} #b0b0b0",
                        f"surface #{k} enclose #{k}", f"transparency #{k} 60"]
                if show:
                    one += [show.replace("show :", f"show #{k}:"), f"style #{k} stick",
                            f"color #{k}:{','.join(str(x) for x in site)} #2457c5"]
            elif kind == "cavity":
                one += [f"style #{k} sphere", f"size #{k} atomRadius 0.35", f"color #{k} #f0a30a"]
            elif kind == "openings":
                one += [f"style #{k} sphere", f"size #{k} atomRadius 0.45", f"color #{k} #00b050"]
            else:
                one += [f"style #{k} sphere", f"size #{k} atomRadius 0.25", f"color #{k} #d0d0d0"]
        one += ["set bgColor white", "lighting soft", "view"]
        (a.dir / f"view_{r.name}.cxc").write_text("\n".join(one) + "\n")
    print(f"[cavity] wrote {a.dir / 'inspect.cxc'} and {len(sel)} per-model scripts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
