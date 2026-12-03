#!/usr/bin/env python
"""
Step 7: tm_conformers: the representative conformers of each state.

The endpoint of the pipeline. For every protein and every *sampled* state
(OF / Occ-OF / Occ / Occ-IF / IF from tm_pocket_states), ask whether the
models of that state are one conformation or several, and return the medoid
of each one -- the actual structures to take forward.

Feature space: the TM-helix Ca coordinates, superposed to the same mean frame
the whole pipeline uses, then a PCA *within the state*. The global PCs of
step 4 are not used: PC1 alone is ~79 % of the variance and is the OF <-> IF
axis itself, so inside one state it carries almost no signal. Because the
models share one frame and PCA is a rotation, Euclidean distance in this space
is exactly the Ca RMSD of that superposition (x sqrt(n_atoms)), so the medoid
below is the true RMSD medoid, not an approximation.

How many conformations: k-means for k = 1..max_k, scored by silhouette. k > 1
is accepted only if ALL of

  * silhouette >= min_silhouette -- the split is actually separated;
  * every cluster holds >= min_cluster_frac of the state's models -- not a
    handful of outliers;
  * every cluster is seen in >= min_runs distinct (backend, seed) runs;
  * and the split is not an artefact of the predictors. This is the guard that
    matters most here, because the backends differ systematically: on NPF1.1
    the IF models split cleanly into a RosettaFold3 cluster and a Chai-1 one,
    which is a statement about the predictors, not the protein. Two signals,
    either of which is enough:
      - `backends_reproducing`: re-cluster the models of ONE backend on their
        own; the split is real if >= min_backends_reproduce backends each
        recover it at silhouette >= min_silhouette;
      - `backend_ami`: the mutual information between cluster and backend. At
        or below max_backend_ami the split simply does not follow backend
        identity (NPF1.1 Occ-IF: 0.08, against 0.32 for the IF split above).

  * and the cloud is really two groups rather than one elongated blob.
    k-means always returns k clusters, and a stretched but unimodal cloud cut
    in half can reach a respectable silhouette, so the score is compared with
    a null: null_reps samples of the same size drawn from a single Gaussian
    with the same covariance, clustered the same way. The split must beat the
    null's 95th percentile by null_margin. Reproducibility does not help here
    -- every backend's cloud is elongated too, so they all get cut alike.

Otherwise the state is one conformation (k = 1) and gets one medoid. A cluster
whose models are >= backend_dominance from one backend is still exported, but
flagged `single_backend`: real enough to look at, not evidence on its own.

Outputs (results/<protein>/tm_conformers/): conformers.parquet (one row per
selected conformer, with its cluster's size, spread, backend mix and flags),
structures/ with the medoids as pdb.gz in the mean TM frame, and a figure: the
within-state PCA of each state, coloured by cluster, medoids marked.

structures/ follows the layout scripts/tm_minimize.py expects -- pool/ holds
the files and <state>/ symlinks into it, with an `exported` column naming each
-- so the medoids are minimized by the tm_conformers_minimize rule exactly as
the per-state exports are. The medoid is chosen from the raw models (the whole
cluster, not the handful that were exported) and only then minimized, so the
choice is unaffected by it; minimization moves the backbone ~0.3 A, far below
the cluster spread.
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
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score  # noqa: E402

from abcstore import Store  # noqa: E402
from common import save_fig  # noqa: E402
from tm_geometry import kabsch  # noqa: E402

STATES = ["OF", "Occ-OF", "Occ", "Occ-IF", "IF"]
STATE_COLORS = {"OF": "#d62728", "Occ-OF": "#f0a30a", "Occ": "#c7a76c",
                "Occ-IF": "#17a398", "IF": "#2457c5"}
CLUSTER_COLORS = ["#4878d0", "#ee854a", "#6acc64", "#d65f5f", "#956cb4", "#8c613c"]


def coords(df, stores, tm, mean):
    """TM-Ca coordinates of every model, superposed to the mean frame, flattened."""
    out = np.empty((len(df), mean.size), dtype=np.float32)
    for n, r in enumerate(df.itertuples(index=False)):
        st = stores.setdefault(r.store, Store(r.store))
        res, ca = st.ca(r.model_id)
        m = np.isin(res, tm)
        R, t = kabsch(ca[m], mean)
        out[n] = (ca[m] @ R.T + t).ravel()
    return out


def null_silhouette(X, k, a, rng):
    """95th percentile silhouette for k clusters in a unimodal cloud of the same shape."""
    mu, cov = X.mean(0), np.cov(X, rowvar=False)
    out = []
    for _ in range(a.null_reps):
        Z = rng.multivariate_normal(mu, cov, size=len(X), method="cholesky")
        lb = KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(Z)
        if len(np.unique(lb)) == k:
            out.append(float(silhouette_score(Z, lb)))
    return float(np.percentile(out, 95)) if out else -1.0


def reproduces(X, backend, k, a):
    """How many backends recover the same k-way split on their own models alone."""
    n_ok = 0
    for b, m in pd.Series(backend).groupby(backend).groups.items():
        idx = np.asarray(m)
        if len(idx) < max(a.min_models, k * a.min_models_per_cluster):
            continue                       # too few models of this backend to tell
        Xb = X[idx]
        lb = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xb)
        if len(np.unique(lb)) == k and float(silhouette_score(Xb, lb)) >= a.min_silhouette:
            n_ok += 1
    return n_ok


def choose_k(X, runs, backend, a):
    """(k, labels, silhouette, backends_reproducing, backend_ami, null_silhouette)."""
    n = len(X)
    none = (1, np.zeros(n, dtype=int), float("nan"), 0, float("nan"), float("nan"))
    if n < max(2 * a.min_models_per_cluster, a.min_models):
        return none
    cand = []
    for k in range(2, min(a.max_k, n // a.min_models_per_cluster) + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        if len(np.unique(lab)) < k:
            continue
        sizes = np.bincount(lab, minlength=k)
        if (sizes < max(a.min_models_per_cluster, a.min_cluster_frac * n)).any():
            continue
        if any(len(set(runs[lab == c])) < a.min_runs for c in range(k)):
            continue                       # a cluster from too few independent runs
        s = float(silhouette_score(X, lab))
        if s >= a.min_silhouette:
            cand.append((s, k, lab))
    rng = np.random.default_rng(0)
    for s, k, lab in sorted(cand, reverse=True, key=lambda c: c[0]):
        nul = null_silhouette(X, k, a, rng)
        if s < nul + a.null_margin:
            continue                       # one elongated cloud cut into k, not k groups
        rep = reproduces(X, backend, k, a)
        am = float(adjusted_mutual_info_score(lab, backend))
        if rep >= a.min_backends_reproduce or am <= a.max_backend_ami:
            return k, lab, s, rep, am, nul
    return none


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True, help="tm_pocket_states/states.parquet")
    ap.add_argument("--geometry", type=Path, required=True, help="tm_geometry.parquet (store paths)")
    ap.add_argument("--model", type=Path, required=True, help="tm_pca/model.npz")
    ap.add_argument("--cdd", type=Path, default=None)
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--min-silhouette", type=float, default=0.25)
    ap.add_argument("--min-cluster-frac", type=float, default=0.10)
    ap.add_argument("--min-models-per-cluster", type=int, default=15)
    ap.add_argument("--min-runs", type=int, default=5, help="distinct (backend, seed) runs per cluster")
    ap.add_argument("--min-backends-reproduce", type=int, default=2,
                    help="backends that must recover the split on their own models alone")
    ap.add_argument("--max-backend-ami", type=float, default=0.15,
                    help="... unless the split is this unrelated to backend identity anyway")
    ap.add_argument("--null-reps", type=int, default=12, help="unimodal null samples per candidate k")
    ap.add_argument("--null-margin", type=float, default=0.05,
                    help="silhouette must beat the null's 95th percentile by this")
    ap.add_argument("--min-models", type=int, default=30, help="a state below this is not split")
    ap.add_argument("--backend-dominance", type=float, default=0.9)
    ap.add_argument("--var-keep", type=float, default=0.99, help="PCA variance kept for the distances")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--formats", default="svg")
    a = ap.parse_args()

    d = pd.read_parquet(a.states)
    protein = d["protein"].iloc[0]
    geo = pd.read_parquet(a.geometry).set_index(["depth", "model_id"])["store"]
    d["store"] = [geo.loc[(x, y)] for x, y in zip(d["depth"], d["model_id"])]
    d["run"] = d["backend"] + "_" + d["seed"].astype(str)
    js = a.states.parent / "states.json"
    sampled = set(json.loads(js.read_text())["sampled"]) if js.exists() else set(STATES)

    z = np.load(a.model)
    tm, mean = z["tm_resids"].astype(int), z["mean"].reshape(-1, 3)
    sdir = a.out.parent / "structures"
    if sdir.exists():
        shutil.rmtree(sdir)
    (sdir / "pool").mkdir(parents=True)

    stores: dict = {}
    rows, panels, cxc_all = [], [], ["close"]
    for s in STATES:
        g = d[d["pocket_state"] == s].reset_index(drop=True)
        if s not in sampled or g.empty:
            continue
        X = coords(g, stores, tm, mean)
        p = PCA(n_components=min(len(g), X.shape[1], 50), random_state=0).fit(X)
        ncomp = int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), a.var_keep) + 1)
        Y = p.transform(X)[:, :ncomp]
        k, lab, sil, rep, am, nul = choose_k(Y, g["run"].to_numpy(), g["backend"].to_numpy(), a)
        panels.append((s, Y, lab, k, sil))

        (sdir / s).mkdir()
        cxc = ["close"]
        for c in range(k):
            m = lab == c
            Z = Y[m]
            dist = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))   # = Ca RMSD x sqrt(n)
            med = int(np.flatnonzero(m)[int(dist.sum(1).argmin())])
            r = g.iloc[med]
            rmsd = dist[int(dist.sum(1).argmin())] / np.sqrt(len(tm))
            bk = g.loc[m, "backend"].value_counts()
            name = f"{s}_c{c + 1}__{r['depth']}__{r['model_id']}"
            st = stores.setdefault(r["store"], Store(r["store"]))
            res, ca = st.ca(r["model_id"])
            R, t = kabsch(ca[np.isin(res, tm)], mean)
            mol = st.structure(r["model_id"])
            mol[0].transform_pos_and_adp(gemmi.Transform(gemmi.Mat33(R.tolist()), gemmi.Vec3(*t.tolist())))
            with gzip.open(sdir / "pool" / f"{name}.pdb.gz", "wt", compresslevel=6) as fh:
                fh.write(mol.make_pdb_string())
            os.symlink(Path("..") / "pool" / f"{name}.pdb.gz", sdir / s / f"{name}.pdb.gz")
            cxc.append(f"open {name}.pdb.gz name {name}")
            cxc_all.append(f"open {s}/{name}.pdb.gz name {name}")
            rows.append({"protein": protein, "state": s, "cluster": c + 1, "n_clusters": k,
                         "n_models": int(m.sum()), "frac_of_state": round(float(m.mean()), 3),
                         "silhouette": None if np.isnan(sil) else round(sil, 3),
                         "backends_reproducing": int(rep),
                         "backend_ami": None if np.isnan(am) else round(am, 3),
                         "null_silhouette": None if np.isnan(nul) else round(nul, 3),
                         "runs": int(g.loc[m, "run"].nunique()),
                         "top_backend": bk.index[0], "top_backend_frac": round(float(bk.iloc[0] / m.sum()), 2),
                         "single_backend": bool(bk.iloc[0] / m.sum() >= a.backend_dominance),
                         "rmsd_to_members_mean": round(float(rmsd.mean()), 2),
                         "rmsd_to_members_max": round(float(rmsd.max()), 2),
                         "depth": r["depth"], "backend": r["backend"], "seed": int(r["seed"]),
                         "model_id": r["model_id"], "volume": float(r["volume"]),
                         "exported": f"{s}/{name}.pdb.gz",
                         "cdd_frac": float(r["cdd_frac"]), "tm_plddt": float(r["tm_plddt"]),
                         "file": f"structures/{s}/{name}.pdb.gz"})
        (sdir / s / f"view_{s}.cxc").write_text("\n".join(
            cxc + [f"color #1-{k} {STATE_COLORS.get(s, '#888888')}", "cartoon", "hide atoms", "view"]) + "\n")

    show = []
    if a.cdd is not None and Path(a.cdd).exists():
        feats = [f for f in json.loads(Path(a.cdd).read_text())["features"] if "pocket" in (f["description"] or "")]
        if feats:
            show = [f"show :{','.join(str(x) for x in feats[0]['residues'])} atoms", "style stick",
                    "color byhetero"]
    (sdir / "view.cxc").write_text("\n".join(cxc_all + ["cartoon", "hide atoms", *show, "view"]) + "\n")

    t = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(a.out, index=False)

    n = max(len(panels), 1)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.6), squeeze=False)
    for ax, (s, Y, lab, k, sil) in zip(axes[0], panels):
        for c in range(k):
            m = lab == c
            ax.scatter(Y[m, 0], Y[m, 1], s=5, lw=0, alpha=0.55, rasterized=True,
                       color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], label=f"c{c + 1} ({m.sum()})")
            Z = Y[m]
            dist = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
            j = int(dist.sum(1).argmin())
            ax.scatter(Z[j, 0], Z[j, 1], s=90, marker="*", color="black", zorder=5)
        ax.set_title(f"{s}: k={k}" + (f", sil {sil:.2f}" if k > 1 else ""), fontsize=9,
                     color=STATE_COLORS.get(s, "#333"))
        ax.set_xlabel("within-state PC1", fontsize=7)
        ax.set_ylabel("within-state PC2", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, frameon=False, markerscale=2)
    for ax in axes[0][len(panels):]:
        ax.set_visible(False)
    fig.suptitle(f"{protein}: conformers per state (black star = medoid)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, a.fig, a.formats.split(","))

    split = t[t.n_clusters > 1]["state"].nunique() if len(t) else 0
    print(f"[conformers] {protein}: {len(t)} conformers from {t['state'].nunique() if len(t) else 0} states; "
          f"{split} state(s) split into sub-conformations")
    if len(t):
        print(t[["state", "cluster", "n_models", "frac_of_state", "silhouette", "null_silhouette",
                 "backends_reproducing", "backend_ami", "top_backend", "single_backend",
                 "rmsd_to_members_mean"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
