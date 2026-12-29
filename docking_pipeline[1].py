"""
Reproducible AutoDock Vina docking with seed repeats, size-corrected scores and control compounds.

For each protein: download the structure from the PDB, keep one chain, prepare a rigid receptor,
define a documented search box, and dock every ligand with several random seeds. Reports mean and
spread of the best score, ligand efficiency (score per heavy atom), and how each ligand compares
with a panel of unrelated control drugs docked the same way.

Run in Colab or Linux with the `vina` binary in the working folder and Open Babel (`obabel`) installed.
Edit the CONFIG block, then:   python docking_pipeline.py
"""
import argparse
import re
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ----------------------------- CONFIG ---------------------------------
PROTEINS = {
    "AQP4": {"pdb": "3GD8", "chain": "A"},
    # "GS":    {"pdb": "XXXX", "chain": "A"},   # add once the PDB ID is confirmed
    # "EAAT2": {"pdb": "XXXX", "chain": "A"},
}
LIGANDS = ["curcumin", "quercetin", "resveratrol", "N-acetylcysteine",
           "ceftriaxone", "riluzole", "L-tyrosine", "L-glutamic acid"]
CONTROLS = ["aspirin", "caffeine", "ibuprofen", "acetaminophen", "metformin", "naproxen",
            "diazepam", "propranolol", "warfarin", "atenolol", "lidocaine", "theophylline"]
SEEDS = [1, 2, 3]
EXHAUSTIVENESS = 8
NUM_MODES = 9
BOX_MARGIN = 8.0          # Angstrom added around the protein chain for the search box
VINA = "./vina"
WORK = Path("docking_work")
OUT = Path("results_docking")
# -----------------------------------------------------------------------


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fetch_pdb(pdb_id, folder):
    path = folder / f"{pdb_id}.pdb"
    if not path.exists():
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=60)
        r.raise_for_status()
        path.write_text(r.text)
    return path


def chain_only(pdb_path, chain, out_path):
    """Keep protein atoms (ATOM records) of one chain; drops waters, ligands and other chains."""
    lines = [l for l in pdb_path.read_text().splitlines() if l.startswith("ATOM") and l[21] == chain]
    if not lines:
        raise SystemExit(f"No ATOM records for chain {chain} in {pdb_path.name}")
    out_path.write_text("\n".join(lines) + "\nEND\n")
    xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])
    return xyz


def prep_receptor(pdb_path, chain, folder, name):
    clean = folder / f"{name}_chain{chain}.pdb"
    xyz = chain_only(pdb_path, chain, clean)
    pdbqt = folder / f"{name}_receptor.pdbqt"
    if not pdbqt.exists():
        r = run(["obabel", "-ipdb", str(clean), "-opdbqt", "-xr", "-p", "7.4", "-O", str(pdbqt)])
        if not pdbqt.exists():
            raise SystemExit("Receptor conversion failed:\n" + r.stderr[-800:])
    lo, hi = xyz.min(axis=0) - BOX_MARGIN, xyz.max(axis=0) + BOX_MARGIN
    return pdbqt, (lo + hi) / 2, hi - lo, len(xyz)


def pubchem_smiles(name):
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{requests.utils.quote(name)}/property/IsomericSMILES,MolecularWeight/JSON"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    p = r.json()["PropertyTable"]["Properties"][0]
    smi = p.get("IsomericSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES")
    return smi, float(p["MolecularWeight"])


def prep_ligand(name, smiles, folder):
    safe = re.sub(r"[^A-Za-z0-9]+", "_", name)
    pdbqt = folder / f"lig_{safe}.pdbqt"
    if not pdbqt.exists():
        run(["obabel", f"-:{smiles}", "-opdbqt", "-O", str(pdbqt), "--gen3d", "-p", "7.4"])
        if not pdbqt.exists():
            raise SystemExit(f"Ligand preparation failed for {name}")
    heavy = sum(1 for l in pdbqt.read_text().splitlines()
                if l.startswith(("ATOM", "HETATM")) and l.split()[-1] not in ("HD", "H"))
    return pdbqt, heavy


def dock(receptor, ligand, center, size, seed, out_path):
    if not out_path.exists():
        cmd = [VINA, "--receptor", str(receptor), "--ligand", str(ligand),
               "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
               "--size_x", f"{size[0]:.1f}", "--size_y", f"{size[1]:.1f}", "--size_z", f"{size[2]:.1f}",
               "--exhaustiveness", str(EXHAUSTIVENESS), "--num_modes", str(NUM_MODES),
               "--seed", str(seed), "--out", str(out_path)]
        r = run(cmd)
        if not out_path.exists():
            raise SystemExit("Vina failed:\n" + (r.stdout + r.stderr)[-800:])
    for line in out_path.read_text().splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            return float(line.split()[3])
    raise SystemExit(f"No Vina result in {out_path}")


def main():
    global SEEDS, EXHAUSTIVENESS, CONTROLS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fast test: 1 seed, exhaustiveness 4, 4 controls")
    args = ap.parse_args()
    if args.quick:
        SEEDS, EXHAUSTIVENESS, CONTROLS = [1], 4, CONTROLS[:4]
        print("QUICK MODE: 1 seed, exhaustiveness 4, 4 controls (not for final results)\n")
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    ligs, meta = {}, []
    for name in LIGANDS + CONTROLS:
        smi, mw = pubchem_smiles(name)
        pdbqt, heavy = prep_ligand(name, smi, WORK)
        ligs[name] = (pdbqt, heavy)
        meta.append({"ligand": name, "group": "study ligand" if name in LIGANDS else "control", "mol_weight": mw, "heavy_atoms": heavy})
        print(f"prepared {name:20s} MW {mw:7.1f}  heavy atoms {heavy}")
    pd.DataFrame(meta).to_csv(OUT / "ligand_properties.csv", index=False)

    rows, boxes = [], []
    for pname, info in PROTEINS.items():
        pdb = fetch_pdb(info["pdb"], WORK)
        rec, center, size, n_atoms = prep_receptor(pdb, info["chain"], WORK, pname)
        boxes.append({"protein": pname, "pdb": info["pdb"], "chain": info["chain"], "n_atoms": n_atoms,
                      "center_x": center[0], "center_y": center[1], "center_z": center[2],
                      "size_x": size[0], "size_y": size[1], "size_z": size[2]})
        print(f"\n{pname} ({info['pdb']} chain {info['chain']}): box centre {np.round(center, 1)}, size {np.round(size, 1)}")
        for lname, (lp, heavy) in ligs.items():
            for seed in SEEDS:
                t0 = time.time()
                score = dock(rec, lp, center, size, seed, WORK / f"{pname}_{re.sub(r'[^A-Za-z0-9]+', '_', lname)}_s{seed}_out.pdbqt")
                rows.append({"protein": pname, "ligand": lname, "seed": seed, "affinity": score, "heavy_atoms": heavy})
                print(f"  {lname:20s} seed {seed}: {score:6.2f} kcal/mol ({time.time() - t0:.0f}s)")
            pd.DataFrame(rows).to_csv(OUT / "all_runs.csv", index=False)
    pd.DataFrame(boxes).to_csv(OUT / "search_boxes.csv", index=False)

    df = pd.DataFrame(rows).merge(pd.DataFrame(meta)[["ligand", "group"]], on="ligand")
    agg = (df.groupby(["protein", "ligand", "group", "heavy_atoms"])["affinity"].agg(["mean", "std", "min", "max"]).reset_index())
    agg["ligand_efficiency"] = -agg["mean"] / agg["heavy_atoms"]
    ctrl = agg[agg["group"] == "control"].groupby("protein")["mean"].agg(["mean", "std"]).rename(columns={"mean": "ctrl_mean", "std": "ctrl_sd"})
    agg = agg.merge(ctrl, on="protein")
    agg["z_vs_controls"] = (agg["mean"] - agg["ctrl_mean"]) / agg["ctrl_sd"]
    agg = agg.sort_values(["protein", "mean"])
    agg.to_csv(OUT / "docking_summary.csv", index=False)
    print("\n", agg[["protein", "ligand", "group", "mean", "std", "ligand_efficiency", "z_vs_controls"]].round(2).to_string(index=False))

    for pname in agg["protein"].unique():
        sub = agg[agg["protein"] == pname]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        s = sub.sort_values("mean", ascending=False)
        colours = ["tab:red" if g == "study ligand" else "tab:grey" for g in s["group"]]
        axes[0].barh(s["ligand"], s["mean"], xerr=s["std"].fillna(0), color=colours)
        axes[0].set_xlabel("Best Vina score, mean of seeds (kcal/mol)")
        axes[0].set_title(f"{pname}: study ligands (red) vs controls (grey)")
        for g, c in [("control", "tab:grey"), ("study ligand", "tab:red")]:
            d = sub[sub["group"] == g]
            axes[1].scatter(d["heavy_atoms"], d["mean"], c=c, label=g)
        for _, r in sub[sub["group"] == "study ligand"].iterrows():
            axes[1].annotate(r["ligand"], (r["heavy_atoms"], r["mean"]), fontsize=7)
        axes[1].set_xlabel("Heavy atoms")
        axes[1].set_ylabel("Mean Vina score (kcal/mol)")
        axes[1].set_title("Score versus ligand size")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUT / f"{pname}_scores.png", dpi=200)
        plt.close(fig)
    print(f"\nSaved results to {OUT}/")


if __name__ == "__main__":
    main()
