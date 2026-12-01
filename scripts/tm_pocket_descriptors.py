#!/usr/bin/env python
"""
Step 7: tm_pocket_descriptors: physico-chemical descriptors of the substrate
pocket of every exported pocket-first model (step 6b), with fpocket 4.0.

fpocket's own pocket ranking cannot be used here: on these transporters its
top-ranked pocket has zero overlap with the CDD substrate site, and the
pocket that does match it comes out anywhere between rank 2 and rank 54, so
its volume correlates with the pyKVFinder one at only r = 0.10. Instead the
site is imposed: `fpocket -P <res>:-:<chain>. ...` with the CDD
"chemical substrate binding pocket" residues (the InterPro set, or the
homology-mapped one from scripts/map_cdd_sites.py) builds the alpha-sphere
cluster around those residues alone. That matches pyKVFinder's volume at
r = 0.88 and runs on every model.

Read the volume and the opening pattern (the OF / Occ / IF call) from
pyKVFinder (step 6): fpocket's alpha spheres cannot leave the protein, so
its volume is compressed for the wide-open states. Take from fpocket what
pyKVFinder does not give: hydrophobicity, polarity, alpha-sphere density and
local hydrophobic density, solvent accessibility, and the residue
composition of the lining.

`charge_score` is fpocket's own coarse integer (nearly always 0 or -1 here);
use the residue counts instead -- net_charge = (Lys + Arg) - (Asp + Glu),
with His counted separately since its protonation at pH 7 is ambiguous.

Runs on the minimized models (step 6b) by default: the descriptors depend on
side-chain placement. Point --structures at structures/ for the raw ones.

Outputs (results/<protein>/tm_pocket_states/): descriptors.parquet, one row
per exported model, and a figure: the main descriptors by state.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import save_fig  # noqa: E402

STATES = ["OF", "Occ-OF", "Occ-IF", "IF"]
STATE_COLORS = {"OF": "#d62728", "Occ-OF": "#f0a30a", "Occ-IF": "#17a398", "IF": "#2457c5",
                "Occ": "#c7a76c"}

# what the figure shows, and the short names used in the parquet
PANELS = [("volume", "fpocket volume (A^3)"), ("as_density", "alpha-sphere density"),
          ("mean_loc_hyd_dens", "local hydrophobic density"), ("hydrophobicity_score", "hydrophobicity score"),
          ("polarity_score", "polarity score"), ("apol_asph_proportion", "apolar alpha-sphere fraction"),
          ("mean_asph_solv_acc", "mean alpha-sphere solvent acc."), ("net_charge", "net charge (K+R) - (D+E)")]
AA = ["ala", "cys", "asp", "glu", "phe", "gly", "his", "ile", "lys", "leu",
      "met", "asn", "pro", "gln", "arg", "ser", "thr", "val", "trp", "tyr"]
APOLAR = ["ala", "cys", "phe", "gly", "ile", "leu", "met", "pro", "val", "trp"]


def site_residues(cdd: Path) -> list[int]:
    feats = [f for f in json.loads(cdd.read_text())["features"] if "pocket" in (f["description"] or "")]
    if not feats:
        raise SystemExit(f"{cdd}: no 'chemical substrate binding pocket' feature")
    return list(feats[0]["residues"])


def one(job):
    """fpocket -P on one model. Returns the descriptor dict (or an error row)."""
    path, residues, fpocket = job
    row = {}
    td = tempfile.mkdtemp()
    try:
        txt = gzip.open(path, "rt").read()
        pdb = Path(td) / "m.pdb"
        pdb.write_text(txt)
        chain = next(l[21] for l in txt.splitlines() if l.startswith("ATOM"))
        sel = ".".join(f"{r}:-:{chain}" for r in residues)
        p = subprocess.run([fpocket, "-f", str(pdb), "-P", sel, "-d"], capture_output=True, text=True)
        lines = [l for l in p.stdout.splitlines() if l.strip()]
        if len(lines) < 2:
            err = (p.stderr or p.stdout or "no descriptor row").splitlines()
            return {"ok": False, "error": (err[-1] if err else "")[:300]}
        d = pd.read_csv(io.StringIO("\n".join(lines[:2])), sep=r"\s+").iloc[0].to_dict()
        row = {k: v for k, v in d.items() if k != "cav_id"}
        row["ok"] = True
        n_aa = sum(row.get(a, 0) for a in AA)
        row["n_lining"] = n_aa
        row["net_charge"] = (row.get("lys", 0) + row.get("arg", 0)) - (row.get("asp", 0) + row.get("glu", 0))
        row["frac_apolar"] = (sum(row.get(a, 0) for a in APOLAR) / n_aa) if n_aa else float("nan")
        return row
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e).splitlines()[0][:300]}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True, help="tm_pocket_states/states.parquet")
    ap.add_argument("--structures", type=Path, help="default: minimized/ next to --states")
    ap.add_argument("--cdd", type=Path, required=True)
    ap.add_argument("--fpocket", default="fpocket")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--formats", default="svg")
    a = ap.parse_args()

    res = site_residues(a.cdd)
    st = pd.read_parquet(a.states)
    st = st[st["exported"] != ""].reset_index(drop=True)
    if st.empty:
        raise SystemExit(f"{a.states}: no exported models")
    src = a.structures or (a.states.parent / "minimized")
    protein = st["protein"].iloc[0]

    keep = ["protein", "depth", "model_id", "backend", "seed", "pocket_state", "call", "exported",
            "volume", "cdd_frac"]
    meta = st[[c for c in keep if c in st.columns]].rename(columns={"volume": "kv_volume", "cdd_frac": "kv_cdd_frac"})
    paths, missing = [], []
    for e in st["exported"]:
        f = src / e
        if not f.exists():                      # minimization failed for this model
            missing.append(e)
        paths.append(f)
    jobs = [(p, res, a.fpocket) for p in paths]
    with ProcessPoolExecutor(max_workers=a.threads) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    d = pd.concat([meta, pd.DataFrame(rows)], axis=1)
    if "error" not in d.columns:
        d["error"] = ""
    d["source"] = src.name
    d.to_parquet(a.out, index=False)

    ok = d["ok"].fillna(False)
    print(f"[descriptors] {protein}: {int(ok.sum())}/{len(d)} models, {len(res)} site residues, "
          f"source {src.name}" + (f", {len(missing)} structures missing" if missing else ""))
    if (~ok).any():
        print("[descriptors] failures:", d.loc[~ok, "error"].value_counts().head(3).to_dict())

    g = d[ok]
    if not g.empty:
        print(g.groupby("pocket_state")[[c for c, _ in PANELS]].median().round(2).to_string())

    n = len(PANELS)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.1 * ((n + 1) // 2), 6.4))
    order = [s for s in STATES if (g["pocket_state"] == s).any()]
    order += sorted(set(g["pocket_state"].dropna()) - set(STATES))   # e.g. plain Occ (isolated)
    for ax, (col, lab) in zip(axes.ravel(), PANELS):
        vals = [g.loc[g["pocket_state"] == s, col].dropna().values for s in order]
        if any(len(v) for v in vals):
            bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False)
            for patch, s in zip(bp["boxes"], order):
                patch.set_facecolor(STATE_COLORS.get(s, "#999999"))
                patch.set_alpha(0.65)
            for med in bp["medians"]:
                med.set_color("black")
            ax.set_xticks(range(1, len(order) + 1))      # not boxplot(labels=): renamed in mpl 3.9
            ax.set_xticklabels(order)
        ax.set_title(lab, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle(f"{protein}: pocket descriptors (fpocket -P, CDD site)"
                 + (f" -- {a.label}" if a.label else f" -- {src.name} models"), fontsize=10)
    fig.tight_layout()
    save_fig(fig, a.fig, a.formats.split(","))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
