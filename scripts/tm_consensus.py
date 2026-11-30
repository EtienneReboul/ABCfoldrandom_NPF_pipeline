"""
Step 6c: tm_consensus: combine the PCA-extremity corners (step 5, Ca geometry)
with the pyKVFinder pocket of their exported models (step 6, raw and
minimized). The geometry proposes three corners; the pocket is a second
opinion on the name of each. One grade per CORNER, not one verdict per protein.

Pocket vote of a corner: extra-open -> OF, occluded -> Occ, intra-open -> IF.
both-open and lateral-only count in the total but vote for no state; "no
pocket" and "not minimized" are missing evidence and are left out. The vote is
  clear      >= min_informative usable models and >= min_frac of them for one
             state, the SAME state on the raw and on the minimized models
  missing    too few usable models in either set
  ambiguous  otherwise

Grades:
  confirmed          clear vote = the geometric label
  conflict           clear vote for another state: label kept, the pocket's
                     proposal is in "proposed" (override off, the default)
  pocket-relabelled  same, label replaced (override on)
  geometry only      no clear vote, protein resolved in step 5
  unsupported        no clear vote, protein unresolved
Without a CDD site the pocket was itself picked by geometry ("weak"): such
corners are graded but never relabelled.

openings_ok (conflicts only): do the Ca bundle openings (extra - intra) order
this corner against the other clearly voted ones as the proposal implies
(OF > Occ > IF)? Empty = nothing to compare with.

Hold-out: the vote names corners, so agreement with it validates nothing. The
seeds are split in two; labels are decided on one half and scored on the raw
calls of the other, both ways. This measures consistency, not correctness.
chance = the mean agreement over all 6 ways of naming the three corners.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import save_fig  # noqa: E402

STATES = ["OF", "Occ", "IF"]
VOTE = {"extra-open": "OF", "occluded": "Occ", "intra-open": "IF"}
MISSING = {"no pocket", "not minimized"}
GRADES = {"confirmed": "#4daf4a", "pocket-relabelled": "#377eb8", "conflict": "#e41a1c",
          "geometry only": "#d9d9d9", "unsupported": "#969696"}


def fractions(calls):
    """(usable models, fraction voting for each state)"""
    use = calls[~calls.isin(MISSING)]
    v = use.map(VOTE)
    return len(use), {s: float((v == s).sum() / len(use)) if len(use) else 0.0 for s in STATES}


def vote(raw, mini, min_n, min_frac):
    """(status, state or None) from the raw and minimized calls of one corner"""
    top = []
    for calls in (raw, mini):
        n, f = fractions(calls)
        if n < min_n:
            return "missing", None
        s = max(f, key=f.get)
        top.append(s if f[s] >= min_frac else None)
    return ("clear", top[0]) if top[0] and top[0] == top[1] else ("ambiguous", None)


def openings_ok(state, label, asym, votes):
    """Ca openings order `state`'s corner (named `label`) against the other clear corners?"""
    rank = {"OF": 2, "Occ": 1, "IF": 0}
    ok = [(asym[state] > asym[o]) == (rank[label] > rank[v])
          for o, v in votes.items() if o != state and v and v != label]
    return all(ok) if ok else None


def natural(p):
    return [int(x) for x in p.split("_")[0][3:].split(".")]


def holdout(raw, mini, min_n, min_frac):
    """per decided corner and direction: geometric vs pocket label scored on the other half"""
    seeds = sorted(set(raw["seed"]), key=int)
    half = {s: i % 2 for i, s in enumerate(seeds)}
    rows = []
    for fold, state in itertools.product((0, 1), STATES):
        pick = lambda d, f: d.loc[(d["state"] == state) & (d["seed"].map(half) == f), "call"]
        status, v = vote(pick(raw, fold), pick(mini, fold), min_n, min_frac)
        if status != "clear":
            continue
        n, f = fractions(pick(raw, 1 - fold))
        if n:
            rows.append({"state": state, "fold": fold, "label": v, "n": n,
                         "hit_pocket": f[v] * n, "hit_geometry": f[state] * n})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, nargs="+", required=True, help="cavity.parquet (tm_states.json next to it)")
    ap.add_argument("--minimized", type=Path, nargs="+", required=True, help="cavity_minimized.parquet, same order")
    ap.add_argument("--min-frac", type=float, default=0.7)
    ap.add_argument("--min-informative", type=int, default=10)
    ap.add_argument("--override", action="store_true", help="relabel conflicts instead of flagging them")
    ap.add_argument("--out", type=Path, required=True, help="per corner csv")
    ap.add_argument("--proteins", type=Path, required=True, help="per protein csv")
    ap.add_argument("--holdout", type=Path, required=True, help="json: hold-out and chance agreement")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--formats", default="svg")
    a = ap.parse_args()

    rows, prots, ho, agree, chance, weight = [], [], [], [], [], []
    for fr, fm in zip(a.raw, a.minimized, strict=True):
        js = json.loads((fr.parent / "tm_states.json").read_text())
        raw, mini = pd.read_parquet(fr), pd.read_parquet(fm)
        if fr.parent != fm.parent:
            raise SystemExit(f"--raw / --minimized order differs: {fr} {fm}")
        for d in (raw, mini):
            d["seed"] = d["model_id"].str.extract(r"_s(\d+)_m", expand=False)
            if d["seed"].isna().any():
                raise SystemExit(f"{fr.parent}: model_id without a seed")
        p = js["protein"]
        src = raw["pocket_source"].dropna().unique()
        weak = "CDD" not in src
        calls = {s: (raw.loc[raw["state"] == s, "call"], mini.loc[mini["state"] == s, "call"]) for s in STATES}
        res = {s: vote(*calls[s], a.min_informative, a.min_frac) for s in STATES}
        votes = {s: res[s][1] for s in STATES}
        asym = {s: js["corners"][s]["extra_bundle"] - js["corners"][s]["intra_bundle"] for s in STATES}
        mine = []
        for s in STATES:
            status, v = res[s]
            if status != "clear":
                grade = "geometry only" if js["verdict"] == "resolved" else "unsupported"
            elif v == s:
                grade = "confirmed"
            else:
                grade = "pocket-relabelled" if a.override and not weak else "conflict"
            r = {"protein": p, "corner": s, "verdict": js["verdict"], "pocket": status, "proposed": v or "",
                 "grade": grade, "label": v if grade == "pocket-relabelled" else s, "weak": weak,
                 "openings_ok": openings_ok(s, v, asym, votes) if grade in ("conflict", "pocket-relabelled") else None,
                 "asym_bundle": round(asym[s], 2)}
            for k, c in zip(("raw", "min"), calls[s]):
                n, f = fractions(c)
                r[f"n_{k}"] = n
                r.update({f"{t}_{k}": round(f[t], 3) for t in STATES})
            r["cxc"] = str(fr.parent / "structures" / s / f"view_{s}.cxc")
            mine.append(r)
        rows += mine
        sup = sorted({r["proposed"] for r in mine if r["proposed"]}, key=STATES.index)
        g = [r["grade"] for r in mine]
        prots.append({"protein": p, "verdict": js["verdict"], "weak": weak,
                      "n_confirmed": g.count("confirmed"), "n_conflict": sum(x in ("conflict", "pocket-relabelled") for x in g),
                      "states_supported": " ".join(sup), "states_without_support": " ".join(s for s in STATES if s not in sup),
                      "conflicts": "; ".join(f"{r['corner']} -> {r['proposed']}" for r in mine
                                             if r["grade"] in ("conflict", "pocket-relabelled"))})
        ho += [{"protein": p, "verdict": js["verdict"], **h}
               for h in holdout(raw, mini, max(1, a.min_informative // 2), a.min_frac)]
        M = np.array([[(raw.loc[raw["state"] == s, "call"].map(VOTE) == t).mean() for t in STATES] for s in STATES])
        agree.append(np.trace(M) / 3)
        chance.append(np.mean([np.mean([M[i, q[i]] for i in range(3)]) for q in itertools.permutations(range(3))]))
        weight.append(js["verdict"])

    t = pd.DataFrame(rows)
    pp = pd.DataFrame(prots)
    pp = pp.iloc[sorted(range(len(pp)), key=lambda i: natural(pp["protein"].iloc[i]))]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    pp.to_csv(a.proteins, index=False)
    h = pd.DataFrame(ho, columns=["protein", "verdict", "state", "fold", "label", "n", "hit_pocket", "hit_geometry"])
    w = pd.DataFrame({"verdict": weight, "agree": agree, "chance": chance}).groupby("verdict").mean()
    summ = {"params": {"min_frac": a.min_frac, "min_informative": a.min_informative, "override": a.override},
            "grades": {v: g["grade"].value_counts().to_dict() for v, g in t.groupby("verdict")}, "agreement": {}, "holdout": {}}
    for v in w.index:
        x = h[h["verdict"] == v]
        summ["agreement"][v] = {"geometry": round(float(w.loc[v, "agree"]), 3), "chance": round(float(w.loc[v, "chance"]), 3)}
        summ["holdout"][v] = {"decisions": len(x), "models": int(x["n"].sum()),
                              "pocket_label": round(float(x["hit_pocket"].sum() / x["n"].sum()), 3) if len(x) else None,
                              "geometry_label": round(float(x["hit_geometry"].sum() / x["n"].sum()), 3) if len(x) else None,
                              "relabelled_decisions": int((x["label"] != x["state"]).sum())}
    a.holdout.write_text(json.dumps(summ, indent=1))

    g = t.set_index(["protein", "corner"])
    fig, ax = plt.subplots(figsize=(7, 0.23 * len(pp) + 1.6))
    for i, (p, v, weak) in enumerate(zip(pp["protein"], pp["verdict"], pp["weak"])):
        for j, s in enumerate(STATES):
            r = g.loc[(p, s)]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=GRADES[r["grade"]], ec="white", lw=1.5))
            txt = f"-> {r['proposed']}" if r["grade"] in ("conflict", "pocket-relabelled") else \
                "" if r["grade"] == "confirmed" else r["pocket"]
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=7,
                    color="white" if r["grade"] in ("conflict", "pocket-relabelled") else "black")
    ax.set_xlim(0, 3)
    ax.set_ylim(len(pp), 0)
    ax.set_xticks([0.5, 1.5, 2.5], STATES)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(pp)) + 0.5,
                  [p.split("_")[0] + (" *" if v != "resolved" else "") + (" (geom)" if k else "")
                   for p, v, k in zip(pp["protein"], pp["verdict"], pp["weak"])], fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, label=f"{k} ({(t['grade'] == k).sum()})") for k, c in GRADES.items()
                       if (t["grade"] == k).any()], loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    ax.set_title("PCA corner vs pocket vote (* unresolved, geom = no CDD site)", fontsize=10, pad=18)
    fig.tight_layout()
    save_fig(fig, a.fig, a.formats.split(","))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
