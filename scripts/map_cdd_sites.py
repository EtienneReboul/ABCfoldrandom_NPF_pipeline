"""
map_cdd_sites: substrate-pocket site of the NPFs without a CDD site (NPF4.1,
4.2, 5.5, 5.9, 8.5), transferred from the other 48. Run by hand (repo root);
the result, resources/cdd_mapped/<protein>.json, is tracked and replaces
data/inputs/<protein>/cdd_sites.json in tm_pockets / tm_pocket_states only.

Two mappings, each residue kept when >= 50 % of the donors vote for it:
  sequence : MAFFT L-INS-i of all 53 (--mafft, envs/mafft.yaml)
  structure: TM-align of one inward-open model per protein on every donor
             (--pdb, <protein>_IF.pdb: first exported model of tm_pocket_states)
The structural one is written; residues the two disagree on go to "ambiguous".
Leave-one-out on the 48 known sites is printed (and must exceed --min-loo).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

INP = Path("data/inputs")


def fasta(text):
    out, k = {}, None
    for ln in text.splitlines():
        if ln.startswith(">"):
            k = ln[1:].split()[0]
            out[k] = ""
        else:
            out[k] += ln.strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mafft", required=True)
    ap.add_argument("--tmalign", default="TMalign")
    ap.add_argument("--pdb", type=Path, required=True)
    ap.add_argument("--min-loo", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=Path("resources/cdd_mapped"))
    a = ap.parse_args()
    seqs = fasta("\n".join(f.read_text() for f in sorted(INP.glob("*/sequence.fasta"))))
    site = {}
    for p, s in seqs.items():
        f = [x for x in json.loads((INP / p / "cdd_sites.json").read_text())["features"] if "pocket" in (x["description"] or "")]
        site[p] = f[0]["residues"] if f else []
    donors = [p for p in seqs if site[p]]
    targets = [p for p in seqs if not site[p]]
    with tempfile.NamedTemporaryFile("w", suffix=".fa") as fh:
        fh.write("".join(f">{p}\n{s}\n" for p, s in seqs.items()))
        fh.flush()
        aln = fasta(subprocess.run([a.mafft, "--localpair", "--maxiterate", "1000", "--quiet", fh.name],
                                   capture_output=True, text=True, check=True).stdout)
    col = {p: [i for i, c in enumerate(x) if c != "-"] for p, x in aln.items()}
    inv = {p: {c: i + 1 for i, c in enumerate(v)} for p, v in col.items()}

    def by_seq(t):
        D = [p for p in donors if p != t]
        v = Counter(col[p][r - 1] for p in D for r in site[p])
        return {inv[t][c] for c, n in v.items() if 2 * n >= len(D) and c in inv[t]}

    pdb = {p: a.pdb / f"{p}_IF.pdb" for p in seqs}
    first = {p: next(int(x[22:26]) for x in f.read_text().splitlines() if x.startswith("ATOM")) for p, f in pdb.items()}

    def pairs(t, d):
        ls = subprocess.run([a.tmalign, str(pdb[t]), str(pdb[d])], capture_output=True, text=True, check=True).stdout.split("\n")
        i = next(n for n, x in enumerate(ls) if x.startswith('(":"'))
        m, x, y = {}, first[t] - 1, first[d] - 1
        for p, q in zip(ls[i + 1], ls[i + 3]):
            x += p != "-"
            y += q != "-"
            if p != "-" and q != "-":
                m[y] = x
        return m

    jobs = [(t, d) for t in seqs for d in donors if t != d]
    with ThreadPoolExecutor(10) as ex:
        res = dict(zip(jobs, ex.map(lambda j: pairs(*j), jobs)))

    def by_str(t):
        D = [p for p in donors if p != t]
        v = Counter(res[t, d][r] for d in D for r in site[d] if r in res[t, d])
        return {r for r, n in v.items() if 2 * n >= len(D)}

    for name, f in (("sequence", by_seq), ("structure", by_str)):
        s = np.array([(len(f(t) & set(site[t])) / len(f(t)), len(f(t) & set(site[t])) / len(site[t])) for t in donors])
        print(f"[map_cdd] leave-one-out {name}: precision {s[:, 0].mean():.4f} recall {s[:, 1].mean():.4f} (min {s.min():.3f})")
        if s.mean() < a.min_loo:
            raise SystemExit("leave-one-out too low")
    a.out.mkdir(parents=True, exist_ok=True)
    for t in targets:
        q, s = by_seq(t), by_str(t)
        r = sorted(s)
        (a.out / f"{t}.json").write_text(json.dumps({
            "protein": t, "source": "mapped from the 48 NPFs with a CDD site (scripts/map_cdd_sites.py)",
            "ambiguous": {"structure_only": sorted(s - q), "sequence_only": sorted(q - s)},
            "features": [{"cdd": "mapped", "name": "mapped by homology",
                          "description": "putative chemical substrate binding pocket (mapped)",
                          "residues": r, "aa": "".join(seqs[t][x - 1] for x in r)}]}, indent=1) + "\n")
        print(f"[map_cdd] {t}: {len(r)} residues, structure only {sorted(s - q)}, sequence only {sorted(q - s)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
