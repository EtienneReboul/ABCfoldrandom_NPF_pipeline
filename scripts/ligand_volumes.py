"""Van der Waals volumes of the NPF substrates, from PubChem (env: envs/ligands.yaml).

For each ligand (by name): CID, formula, SMILES and, where PubChem has a 3D
conformer, its steric volume (Volume3D). RDKit: vdW volume (grid, hydrogens
included) of PubChem's 3D conformer and of an ETKDG + MMFF ensemble built from
the SMILES (median, min, max). Monatomic ions: sphere of the Shannon radius
(6-coordinate), not from PubChem. Writes data/ligands/{ligand_volumes.csv,sdf/}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

B = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
# name used at PubChem -> (class, expected formula); the formula guards against
# a wrong synonym hit (charge signs ignored)
LIG = {
    "nitrate": ("nitrate", "NO3"), "nitrite": ("nitrite", "NO2"), "chlorate": ("chlorate", "ClO3"),
    "abscisic acid": ("ABA", "C15H20O4"),
    "gibberellin A1": ("GA", "C19H24O6"), "gibberellic acid": ("GA", "C19H22O6"), "gibberellin A4": ("GA", "C19H24O5"),
    "jasmonic acid": ("JA", "C12H18O3"), "(-)-jasmonoyl-L-isoleucine": ("JA-Ile", "C18H29NO4"),
    "indole-3-acetic acid": ("IAA", "C10H9NO2"), "indole-3-butyric acid": ("IBA", "C12H13NO2"),
    "sinigrin": ("GSL", "C10H17NO9S2"), "glucoerucin": ("GSL", "C12H23NO9S3"),
    "glucoraphanin": ("GSL", "C12H23NO10S3"), "glucobrassicin": ("GSL", "C16H20N2O9S2"),
    "nicotianamine": ("nicotianamine", "C12H21N3O6"),
    "kaempferol": ("flavonoid", "C15H10O6"), "quercetin": ("flavonoid", "C15H10O7"),
    "kaempferol 3-O-sophoroside": ("flavonoid", "C27H30O16"), "quercetin 3-O-sophoroside": ("flavonoid", "C27H30O17"),
    "glycylglycine": ("dipeptide", "C4H8N2O3"), "alanylalanine": ("dipeptide", "C6H12N2O3"),
    "phenylalanylphenylalanine": ("dipeptide", "C18H20N2O3"), "Ala-Ala-Ala": ("tripeptide", "C9H17N3O4"),
    "cacodylic acid": ("dimethylarsenate", "C2H7AsO2"), "glyceric acid": ("glycerate", "C3H6O4"),
}
IONS = {"chloride": ("Cl-", 1.81), "potassium": ("K+", 1.38), "sodium": ("Na+", 1.02), "lithium": ("Li+", 0.76)}


def get(url):
    for k in range(4):
        try:
            time.sleep(0.3)   # PubChem: <= 5 requests / s
            return urllib.request.urlopen(url, timeout=60).read().decode()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return None
            time.sleep(2 ** k)
    raise SystemExit(f"PubChem keeps failing: {url}")


def vol(mol, conf):
    return AllChem.ComputeMolVolume(mol, confId=conf, gridSpacing=0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/ligands"))
    ap.add_argument("--confs", type=int, default=30)
    a = ap.parse_args()
    (a.out / "sdf").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (cls, want) in LIG.items():
        q = urllib.parse.quote(name)
        t = get(f"{B}/name/{q}/property/MolecularFormula,MolecularWeight,SMILES,Volume3D,Charge/JSON")
        if t is None:
            print("NOT FOUND", name)
            rows.append({"ligand": name, "class": cls, "note": "not found in PubChem"})
            continue
        p = json.loads(t)["PropertyTable"]["Properties"][0]
        f = p["MolecularFormula"].split("+")[0].split("-")[0]
        r = {"ligand": name, "class": cls, "cid": p["CID"], "formula": p["MolecularFormula"],
             "formula_ok": f == want, "mw": float(p["MolecularWeight"]), "smiles": p.get("SMILES"),
             "pubchem_volume": p.get("Volume3D")}
        sdf = get(f"{B}/cid/{p['CID']}/SDF?record_type=3d")
        if sdf:
            (a.out / "sdf" / f"{p['CID']}.sdf").write_text(sdf)
            m = Chem.MolFromMolBlock(sdf.split("$$$$")[0], removeHs=False)
            if m is not None:
                r["rdkit_vdw_pubchem_conf"] = vol(m, -1)
        m = Chem.AddHs(Chem.MolFromSmiles(r["smiles"]))
        ids = list(AllChem.EmbedMultipleConfs(m, a.confs, randomSeed=1))
        if ids and AllChem.MMFFHasAllMoleculeParams(m):
            AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
        v = pd.Series([vol(m, i) for i in ids], dtype=float)
        r.update(rdkit_vdw=v.median(), rdkit_min=v.min(), rdkit_max=v.max(), n_conf=len(v))
        rows.append(r)
    for n, (cls, rad) in IONS.items():
        rows.append({"ligand": n, "class": cls, "rdkit_vdw": 4 / 3 * math.pi * rad ** 3, "note": "Shannon radius sphere"})
    d = pd.DataFrame(rows)
    d.round(1).to_csv(a.out / "ligand_volumes.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(d.drop(columns="smiles").round(1).to_string())


if __name__ == "__main__":
    main()
