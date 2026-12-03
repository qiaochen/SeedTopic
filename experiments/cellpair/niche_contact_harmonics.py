"""Pre-registered real-data sensitivity of niche_contact_v3: Harmonics niches (Liu et al.,
bioRxiv 2026.10.12.758505) instead of the original authors' CNiche / TNiche labels.

WHY
  CNiche and TNiche come from the dataset authors. Harmonics is an independent niche caller
  that separates niches shared with control lungs (basic) from condition-specific niches (CSN)
  and was itself applied to this dataset. If SeedTopic contact calls are a property of the
  biology rather than of one niche definition, they should reappear under Harmonics niches.

STEP 1: LABELS (--label, harmonics environment, CPU)
  The authors' xenium PF pipeline verbatim (Harmonics_reproducibility/Xenium_PF_Vannan2025/
  runHarmonics.ipynb, Zenodo 21900499): cell types final_CT; control slides THD0008,
  VUHD038, VUHD049, VUHD069, VUHD090, VUHD095, VUHD113, VUHD116A, VUHD116B (THD0011 excluded
  by the authors: 20% pathology); all 35 disease slides; Harmonics_Model(seed 1234,
  light_mode True, which the package documents as giving identical results), preprocess
  (method joint, n_step 2, n_neighbors 20, cut_percentage 99), package defaults elsewhere,
  automatic niche numbers (jsd_v2, threshold 0.1). Label per cell: R<k> for a CSN, B<label>
  for a basic niche; THD0011 cells 'excluded'.

STEP 2: CONTACT CONTRAST (--run, seededntm, GPU)
  niche_contact_v3 unchanged (seedtopic canonical fit and model_free; one-sample t over the
  26 disease patients; BH per estimator; call at q < 0.05; C_nc control), with Harmonics roles:
  disease niches = every CSN (R<k>); reference = all basic niches pooled (the condition-
  agnostic tissue of the same slides). Both estimators passed v3 stage 1, so their C calls are
  interpreted. Reported: all calls with niche, sender, receiver, program; overlap with the v3
  TNiche and CNiche calls (same sender, receiver, program).

Outputs: results_niche_contact_harmonics/{harmonics_labels.csv.gz, harmonics_labels.json,
real_xenium_pf_HNiche/, summary/STAGE2.md}

Usage:
  python experiments/cellpair/niche_contact_harmonics.py --label --input <xenium_pf h5ad>
  python experiments/cellpair/niche_contact_harmonics.py --run --device cuda:0
  python experiments/cellpair/niche_contact_harmonics.py --summary
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_niche_contact_harmonics"
LABELS = OUT / "harmonics_labels.csv.gz"
NICHE_COLUMN = "HNiche"
CT_KEY = "final_CT"
CONTROLS = ("THD0008", "VUHD038", "VUHD049", "VUHD069", "VUHD090", "VUHD095", "VUHD113",
            "VUHD116A", "VUHD116B")
EXCLUDED = ("THD0011",)
CASES = ("TILD028LA", "TILD049MA", "TILD080LA", "TILD111LA", "TILD113LA", "TILD117LA",
         "TILD117MA1", "TILD117MA2", "TILD130LA", "TILD167LA", "TILD175MA", "TILD299MA",
         "TILD315MA", "VUILD102LA", "VUILD102MA", "VUILD104MA1", "VUILD104MA2", "VUILD105MA1",
         "VUILD105MA2", "VUILD106MA", "VUILD107MA", "VUILD110LA", "VUILD115MA", "VUILD141MA",
         "VUILD142MA", "VUILD48LA1", "VUILD48LA2", "VUILD49LA", "VUILD58MA", "VUILD78LA",
         "VUILD78MA", "VUILD91LA", "VUILD91MA", "VUILD96LA", "VUILD96MA")
HARMONICS = {"seed": 1234, "light_mode": True, "method": "joint", "n_step": 2,
             "n_neighbors": 20, "cut_percentage": 99, "Qmax": 20, "Rmax": 10,
             "metric": "jsd_v2", "threshold": 0.1, "min_cell_per_niche": 100}
logger = logging.getLogger("niche_contact_harmonics")


# ----------------------------------------------------------------------------- step 1
def label(input_path: Path):
    import anndata as ad
    from Harmonics.model import Harmonics_Model

    a = ad.read_h5ad(input_path, backed="r")
    obs = a.obs[["sample", CT_KEY]].copy()
    obs["sample"] = obs["sample"].astype(str)
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    found = set(obs["sample"])
    expected = set(CONTROLS) | set(EXCLUDED) | set(CASES)
    if found != expected:
        raise ValueError(f"slides differ from the authors' list: {sorted(found ^ expected)}")

    def slices(names):
        out = []
        for n in names:
            m = (obs["sample"] == n).to_numpy()
            b = ad.AnnData(obs=pd.DataFrame({CT_KEY: obs.loc[m, CT_KEY].astype(str).to_numpy()},
                                            index=obs.index[m]))
            b.obsm["spatial"] = xy[m]
            out.append(b)
        return out

    h = HARMONICS
    model = Harmonics_Model(slices(CONTROLS), list(CONTROLS), cond_list=slices(CASES),
                            cond_name_list=list(CASES), concat_label="slice_name", seed=h["seed"],
                            parallel=True, verbose=True, light_mode=h["light_mode"])
    model.preprocess(ct_key=CT_KEY, spatial_key="spatial", method=h["method"],
                     n_step=h["n_step"], n_neighbors=h["n_neighbors"],
                     cut_percentage=h["cut_percentage"])
    model.initialize_clusters(Qmax=h["Qmax"])
    model.hier_dist_match()
    ctr_list, ctr = model.select_solution(auto=True, metric=h["metric"],
                                          threshold=h["threshold"], return_adata=True,
                                          plot=False, save=False)
    model.initialize_clusters_cond(threshold=h["threshold"],
                                   min_cell_per_niche=h["min_cell_per_niche"], Rmax=h["Rmax"])
    model.hier_dist_match_cond()
    cond_list, cond = model.select_solution_cond(auto=True, metric=h["metric"],
                                                 threshold=h["threshold"], return_adata=True,
                                                 plot=False, save=False)
    lab = pd.Series("excluded", index=obs.index, dtype=object)
    for b in ctr_list:
        lab.loc[b.obs_names] = "B" + b.obs["niche_label"].astype(str)
    for b in cond_list:
        csn = b.obs["csn_label"].astype(str)
        lab.loc[b.obs_names] = np.where(csn == "basic", "B" + b.obs["niche_label"].astype(str),
                                        csn)
    if (lab[~obs["sample"].isin(EXCLUDED)] == "excluded").any():
        raise ValueError("cells without a Harmonics label")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"obs_name": obs.index, "sample": obs["sample"].to_numpy(),
                       NICHE_COLUMN: lab.to_numpy()})
    df.to_csv(LABELS, index=False)
    counts = df.groupby([NICHE_COLUMN, df["sample"].isin(CONTROLS)]).size()
    (OUT / "harmonics_labels.json").write_text(json.dumps({
        "input": str(input_path), "params": h, "controls": CONTROLS, "excluded": EXCLUDED,
        "n_basic": int(len(ctr.uns["niche_label_summary"])),
        "csns": sorted(x for x in df[NICHE_COLUMN].unique() if x.startswith("R")),
        "counts": {f"{k[0]}|{'control' if k[1] else 'case'}": int(v) for k, v in counts.items()},
        "versions": {p: version(p) for p in ("harmonics_bio", "numpy", "anndata")},
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    logger.info("labels written: %s", df[NICHE_COLUMN].value_counts().to_dict())


# ----------------------------------------------------------------------------- step 2
def real_data_harmonics():
    """niche_study.real_data with Harmonics labels and Harmonics roles (CSN vs basic)."""
    import anndata as ad

    import condition_study as cs
    import niche_study as ns

    data = cs.real_data(ns.TAG)
    a = ad.read_h5ad(data.input_path, backed="r")
    obs = a.obs[["percent_pathology", "condition", "patient", "sample"]].copy()
    names = np.asarray(a.obs_names, dtype=str)
    if not np.array_equal(names, np.asarray(np.load(data.edges_path,
                                                    allow_pickle=False)["obs_names"])):
        raise ValueError("cell order differs")
    lab = pd.read_csv(LABELS)
    if not np.array_equal(lab["obs_name"].astype(str).to_numpy(), names):
        raise ValueError("Harmonics labels are not in the cell order of the input")
    niche = lab[NICHE_COLUMN].astype(str).to_numpy()
    dis = sorted(n for n in set(niche) if n.startswith("R"))
    ref = sorted(n for n in set(niche) if n.startswith("B"))
    if not dis or not ref:
        raise ValueError(f"Harmonics: CSNs {dis}, basic {ref}")
    gid = {n: i for i, n in enumerate(dis)}
    G = len(dis) + 2
    data.group = np.array([gid.get(n, len(dis) if n in ref else len(dis) + 1) for n in niche])
    data.n_groups, data.niches, data.ref = G, list(range(len(dis))), len(dis)
    data.unit_mask = np.array([nm.split("|")[1] == ns.DISEASE for nm in data.unit_names])
    slide_path = obs.groupby("sample", observed=True).agg(
        patient=("patient", "first"), path=("percent_pathology", "first"))
    pat_path = slide_path.groupby("patient", observed=True)["path"].mean()
    units = [nm.split("|")[0] for nm, m in zip(data.unit_names, data.unit_mask) if m]
    data.pathology = pat_path.loc[units].to_numpy(dtype=float) / 100.0
    roles = pd.crosstab(pd.Series(niche, name="niche"),
                        pd.Series(obs["condition"].astype(str).to_numpy(), name="condition"))
    info = {"niche_column": NICHE_COLUMN, "roles": roles.reset_index().to_dict("records"),
            "role_rule": "Harmonics: disease = CSN (R*), reference = basic (B*) pooled",
            "disease_niches": dis, "reference_niches": ref, "units": units,
            "pathology": data.pathology.tolist(), "type_names": data.type_names,
            "program_names": data.program_names,
            "labels": json.loads((OUT / "harmonics_labels.json").read_text())}
    return data, info


def run(device: str):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parents[1]))
    import condition_study as cs
    import niche_contact_study as ncs
    import niche_contact_v3 as v3
    import seedtopic_ccc as st

    v3.install()
    data, info = real_data_harmonics()
    ncs.run(f"real_xenium_pf_{NICHE_COLUMN}", data, info, list(cs.ESTIMATORS), OUT, device,
            st.CANONICAL["n_epochs"])


def summary():
    sys.path.insert(0, str(HERE))
    import niche_contact_v3 as v3
    import summarize_niche_contact_study as snc
    from summarize_condition_study import md

    out = OUT / "summary"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(v3.OUT / "summary" / "stage1_verdicts.json", out / "stage1_verdicts.json")
    snc.RES = OUT
    snc.stage2(out)
    f = out / "STAGE2.md"
    text = f.read_text().replace(
        "# Contact-only niche study, stage 2: xenium_pf",
        f"# Contact-only niche study v3, Harmonics niches: xenium_pf (calls at BH q < "
        f"{v3.FDR_CALL})", 1)
    mine = pd.read_csv(out / "stage2_calls.csv") if (out / "stage2_calls.csv").exists() \
        else pd.DataFrame()
    prev = v3.OUT / "summary" / "stage2_calls.csv"
    lines = ["", "## Overlap with v3 CNiche / TNiche calls (same estimator, component C, "
             "sender, receiver, program)", ""]
    if len(mine) and prev.exists():
        p = pd.read_csv(prev)
        key = ["estimator", "component", "sender", "receiver", "program"]
        m = mine[mine.component == "C"].merge(
            p[p.component == "C"][key + ["niche_column", "niche_name"]], on=key, how="left",
            suffixes=("", "_v3"))
        lines.append(md(m[key + ["niche_name", "effect", "q", "niche_column_v3",
                                 "niche_name_v3"]]))
    else:
        lines.append("no Harmonics-niche calls" if not len(mine) else "no v3 calls file")
    f.write_text(text + "\n".join(lines) + "\n")
    print(f.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--label", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--summary", action="store_true")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.label:
        if args.input is None:
            ap.error("--label needs --input")
        label(args.input)
    elif args.run:
        run(args.device)
    else:
        summary()


if __name__ == "__main__":
    main()
