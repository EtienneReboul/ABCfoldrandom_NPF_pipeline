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
from tm_states import STATE_COLORS, STATES, kabsch  # noqa: E402

BASE = {"extra-open": "OF", "intra-open": "IF", "occluded": "Occ", "both-open": "other", "lateral-only": "other",
        "no pocket": "no pocket", "error": "no pocket"}
GREY = {"occluded-large": "#9467bd", "other": "#8c8c8c", "no pocket": "#d0d0d0"}


def assign(d, max_ratio):
    lab = d["call"].map(BASE)
    if lab.isna().any():
        raise SystemExit(f"unknown pocket call: {sorted(d.loc[lab.isna(), 'call'].unique())}")
    med = [d.loc[lab == s, "volume"].median() for s in ("OF", "IF") if (lab == s).any()]
    ref = float(min(med)) if med else float("nan")
    ratio = d["volume"] / ref
    lab = lab.mask((lab == "Occ") & (ratio > max_ratio), "occluded-large")
    return lab, ratio, ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pockets", type=Path, required=True)
    ap.add_argument("--states", type=Path, required=True, help="tm_states.parquet (step 5): store paths, old labels")
    ap.add_argument("--model", type=Path, required=True, help="tm_pca/model.npz")
    ap.add_argument("--cdd", type=Path, required=True)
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
    d["pocket_state"], d["vol_ratio"], ref = assign(d, a.max_vol_ratio)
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
            "same_as_tm_states": round(float((lab == d["state"])[lab.isin(STATES)].mean()), 3) if lab.isin(STATES).any() else None}
    (a.out.parent / "states.json").write_text(json.dumps(summ, indent=1))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for k, c in {**GREY, **STATE_COLORS}.items():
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
