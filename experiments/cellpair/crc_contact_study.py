"""Pre-registered study: the both-ends contact rule (bothends_contact_study.py, unchanged) on
CosMx whole-transcriptome colorectal cancer (crc_wtx), with patients as units; simulation
matched to that design first, real data only for an estimator that passes.

WHY
  Both earlier real datasets were limited by the data, not by the rule: xenium_pf barely
  measures the ligands, cosmx_nsclc has 5 patients (tiles as units, about 12 tiles per test).
  crc_wtx (Crowell et al. 2025, Zenodo 15574384) measures the whole transcriptome at single-cell
  resolution (1,314 measured ligand-receptor pairs after the 1% detection filter) in 8 sections
  from 7 treatment-naive patients, each with pathologist domains: normal mucosa (REF), adenoma
  (TVA) and carcinoma (CRC; absent in the patient of section 222). A call is a patient-level
  claim: units = patients, no slide splitting.

DECISION RULE (fixed now, before any crc_wtx score is computed)
  This is the decisive test of differential contact communication with the both-ends rule.
  Stage 2 with no both-rule C call: the direction is underpowered at current cohort sizes; it
  is stopped (no further datasets for it). Stage 2 with calls: they are reported with the
  patient check and the known-biology table below.

REAL DATA (stage 2)
  crc_wtx: data/processed/crc_wtx/cells.h5ad (prepare_ccc_data.py, git dfa825b: author QC,
  43 author subtypes grouped into 20 classes, whole FOVs sampled to about 25,000 cells per
  domain per section); edges, look-alike receivers (null_local) and the canonical 20 pathway
  seeds (seeds_F1.json) from results_ccc/edges/crc_wtx (built 2026-12-06, job 5998611).
  Unit = patient (sections 231 and 232 pooled). Reference niche REF_NICHE = "REF"; tested
  niches TESTED = CRC, TVA; cells outside annotated domains ("none") are in no tested group.
  An edge belongs to its sender's niche. Everything else as bothends_contact_study (via
  cosmx_contact_study: the same run, rules and leave-one-patient-out check):
  one canonical seedtopic fit (early stopping by size), model_free likewise, ns.niche_tests
  (Delta = niche - reference per patient, one-sample t over patients, MIN_UNITS 6, MIN_EDGES
  50), primary rule "both" (BH, q < 0.05), descriptive rules v3 and sender.
  Testable from labels and edge counts only: 46 CRC and 113 TVA (sender, receiver) cells
  (x 20 programs = 3,180 tests); eligible patients per cell: 6 (83 cells) or 7 (76).
  Known-biology table (descriptive, fixed now): a both-rule call is listed as matching prior
  knowledge if it is one of
    ECM      COLLAGEN, LAMININ, FN1, THBS from CAF / fibroblast / SMC_myofib / pericyte,
             higher in CRC or TVA than REF (desmoplastic stroma);
    MIF      from an epithelial class to macrophage / DC / B / T, higher than REF;
    CHEMO    CXCL or CCL to T_CD4 / T_CD8 / B / neutrophil / macrophage / DC, either sign;
    MHC-II   from DC / macrophage / B to T_CD4, either sign.
  Every call is reported regardless.

SIMULATION (stage 1): PatientSim = cosmx_contact_study.TileSim (NicheSim layout, profiles,
programs, scenarios, truth and look-alikes unchanged) with one tile per patient. Anchored to
crc_wtx labels and edge counts only (no expression), over the 159 testable cells:
  N_UNITS = 6          median eligible patients per testable cell (6: 83 cells, 7: 76)
  NICHE_SHARE = 0.38   median per-patient share of a tested domain (CRC and TVA pooled)
  REF_SHARE = 0.263    median per-patient share of REF
  UNIT_CELLS = 20000   per-unit crop of the layout (60,000 cells) at which the planted-pair
                       edges match the real medians per eligible patient (niche 290, reference
                       sender edges 324): label-only calibration, 30 crops per size, at 20,000
                       median 350 and 288, every crop with >= 50 in both (10,000: 50% of crops;
                       12,000: niche 419 but reference 93)
  Expression as TileSim: patient effect (lognormal sd cs.PATIENT_SD) x tile effect (sd
  cosmx TILE_SD); with one tile per patient both act per unit (unit sd 0.34; assumed, not
  anchored). Library likewise. Every effect at full strength. Scenarios null, expr, comp,
  depth, contact_4/16/64 and the one-end traps recvonly_16 / sendonly_16.
  Fresh SEEDS 70-74; SMOKE_SEED 98 (plumbing only, separate output root).
CRITERIA (rule "both", per estimator; identical to bothends_contact_study):
  V1  null, expr, comp, depth: at most 1 of 5 seeds with any C call; contact_4/16/64: mean FDP
      <= 0.10.
  V2  contact_16: the contact cell called in >= 3 of 5 seeds.
  V3  recvonly_16 and sendonly_16: at most 1 of 5 seeds with any C call.
  V4  every scenario: at most 1 of 5 seeds with any C_nc call.
  Usable on real data: V1-V4 all pass. Early stop for futility after every run
  (run_crc_contact_sim.sh, summarize_bothends_contact.py --study crc --futility).

REVISION LOG
  2026-12-07 smoke (seed 98, 30 epochs, job 5998932, git 219b84a): plumbing OK (120,000 cells,
    720,000 edges, 6 units, 232 C tests, about 280 s per seedtopic fit). contact_16: seedtopic
    both-rule t 5.93 (v3 t 9.31), not called; recvonly_16: v3 false call (t 17.97), both rule
    none. Stage 1 NOT launched: with 6 units (df 5) a lone call needs |t| >= 9.5 on both sides
    at 232 tests and >= 16.3 at the 3,180 real tests (df 6: 7.9 / 12.5; cosmx_nsclc stage 1
    passed at df 11 with 40 tests, bar 4.3). The simulation also has 14x fewer tests than the
    real family, so its power would overstate real power. Held for a design decision.

Outputs: results_crc_contact/{sim_<scenario>_s<seed>,real_crc_wtx_niche}/
         {tests.csv.gz, summary.json[, patient_check.csv]}

Usage:
  python experiments/cellpair/crc_contact_study.py --sim --scenario contact_16 --seed 70
  python experiments/cellpair/crc_contact_study.py --real
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import cosmx_contact_study as cx  # noqa: E402
import explore_bothends as eb  # noqa: E402

OUT = HERE / "results_crc_contact"
TAG = "crc_wtx"
REAL_NAME = f"real_{TAG}_niche"
SEEDS = (70, 71, 72, 73, 74)
SMOKE_SEED = 98
ESTIMATORS = bcs.ESTIMATORS
SCENARIOS = bcs.SCENARIOS
NO_TRUTH, CONTACT, TRAPS = bcs.NO_TRUTH, bcs.CONTACT, bcs.TRAPS
POWER_SCENARIO = bcs.POWER_SCENARIO
MIN_SEEDS_CALLED = bcs.MIN_SEEDS_CALLED
MAX_SEEDS_WITH_CALLS = bcs.MAX_SEEDS_WITH_CALLS
FDP_BAR = bcs.FDP_BAR
RULES = bcs.RULES
REF_NICHE = "REF"
TESTED = ("CRC", "TVA")
N_UNITS = 6
UNIT_CELLS = 20000
NICHE_SHARE = 0.38
REF_SHARE = 0.263
KNOWN_BIOLOGY = {
    "ECM": {"programs": ("COLLAGEN", "LAMININ", "FN1", "THBS"),
            "senders": ("CAF", "fibroblast", "SMC_myofib", "pericyte"), "receivers": None,
            "sign": 1},
    "MIF": {"programs": ("MIF",),
            "senders": ("epi_stem", "epi_prolif", "epi_fetal", "epi_secretory", "epi_entero",
                        "epi_EE"),
            "receivers": ("macrophage", "DC", "B", "T_CD4", "T_CD8"), "sign": 1},
    "CHEMO": {"programs": ("CXCL", "CCL"), "senders": None,
              "receivers": ("T_CD4", "T_CD8", "B", "neutrophil", "macrophage", "DC"),
              "sign": 0},
    "MHC-II": {"programs": ("MHC-II",), "senders": ("DC", "macrophage", "B"),
               "receivers": ("T_CD4",), "sign": 0},
}
logger = logging.getLogger("crc_contact_study")


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "SCENARIOS": SCENARIOS,
            "REF_NICHE": REF_NICHE, "TESTED": TESTED, "N_UNITS": N_UNITS,
            "UNIT_CELLS": UNIT_CELLS, "NICHE_SHARE": NICHE_SHARE, "REF_SHARE": REF_SHARE,
            "TILE_SD": cx.TILE_SD, "TILE_LIB_SD": cx.TILE_LIB_SD, "LOPO_P": cx.LOPO_P,
            "KNOWN_BIOLOGY": KNOWN_BIOLOGY, "bothends_contact_study": cx.BCS_CONSTANTS()}


# ----------------------------------------------------------------------------- simulation
class PatientSim(cx.TileSim):
    """TileSim with one tile per patient and the crc_wtx shares (docstring SIMULATION)."""

    def __init__(self, scenario: str, seed: int, n_units: int = N_UNITS,
                 unit_cells: int = UNIT_CELLS):
        super().__init__(scenario, seed, n_tiles=n_units, n_patients=n_units,
                         tile_cells=unit_cells)

    def _regions(self, coords, ct, src, dst, s_c, r_c, rng):
        cand = np.flatnonzero((ct[src] == s_c) & (ct[dst] == r_c))
        n_niche, n_ref = int(round(NICHE_SHARE * len(ct))), int(round(REF_SHARE * len(ct)))
        for _ in range(200):
            if not len(cand):
                return None
            e = rng.choice(cand)
            c = 0.5 * (coords[src[e]] + coords[dst[e]])
            near = np.argsort(np.linalg.norm(coords - c, axis=1), kind="stable")
            niche = np.zeros(len(ct), bool)
            niche[near[:n_niche]] = True
            if ((ct[src] == s_c) & (ct[dst] == r_c) & niche[src] & niche[dst]).sum() \
                    < cs.MIN_EDGES:
                continue
            o = np.argsort(np.linalg.norm(coords - coords[near[-1]], axis=1), kind="stable")
            ref = np.zeros(len(ct), bool)
            ref[o[~niche[o]][:n_ref]] = True
            if ((ct[src] == s_c) & (ct[dst] == r_c) & ref[src]).sum() >= cs.MIN_EDGES:
                return niche, ref
        return None


class PatientOneEndSim(eb.OneEndSim, PatientSim):
    """PatientSim contact_<rate> with the contact program added to one end only."""


def make_sim(scenario: str, seed: int, **kw):
    if scenario.split("_")[0] in eb.ONE_END:
        return PatientOneEndSim(scenario, seed, **kw)
    sim = PatientSim(scenario, seed, **kw)
    sim.contact_cell = sim.truth()["N"]["C"] if scenario.startswith("contact_") else (set(), set())
    return sim


# ----------------------------------------------------------------------------- real data
def patient_groups(niche: np.ndarray, patient: np.ndarray, ref: str = REF_NICHE,
                   tested=TESTED):
    """Units (patients) and groups per cell: tested niches 0..K-1, reference K, other K+1."""
    niche = np.asarray(niche, dtype=str)
    for n in (ref, *tested):
        if n not in set(niche):
            raise ValueError(f"niche {n!r} absent")
    gid = {n: i for i, n in enumerate(tested)}
    gid[ref] = len(tested)
    group = np.array([gid.get(n, len(tested) + 1) for n in niche])
    unit_names, unit = np.unique(np.asarray(patient, dtype=str), return_inverse=True)
    return unit, list(unit_names), group, list(tested)


def real_data() -> tuple[SimpleNamespace, dict]:
    import anndata as ad

    import run_directions_real as rdr

    d = rdr.Data(TAG)
    z = d.z
    prov = json.loads((cs.RES / "edges" / TAG / "provenance.json").read_text())
    a = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")
    X = sparse.csr_matrix(a.X, dtype=np.float32)
    if not np.allclose(X.data[:10000], np.round(X.data[:10000])):
        raise ValueError(f"{TAG}: cells.h5ad X is not raw counts")
    lib = np.asarray(X.sum(1)).ravel()
    del X
    obs = a.obs
    if obs["niche"].isna().any():
        raise ValueError("cells without a niche label")
    unit, unit_names, group, tested = patient_groups(obs["niche"].astype(str).to_numpy(),
                                                     obs["patient"].astype(str).to_numpy())
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in d.topic_names]
    nl2, nl2_info = d.contrast_dst("real")
    K = len(tested)
    data = SimpleNamespace(
        L=d.L, R=d.R, lib=lib, src=d.src, dst=z["dst"], nl_dst=z["null_local_dst"],
        nl2_dst=nl2, nl2_info=nl2_info, ct=d.ct, n_types=len(z["celltype_names"]), unit=unit,
        n_units=len(unit_names), unit_names=unit_names, unit_mask=np.ones(len(unit_names), bool),
        tile_patient=np.asarray(unit_names, dtype=str), is_real=True, group=group,
        n_groups=K + 2, niches=list(range(K)), ref=K, case=np.ones(len(unit_names), bool),
        lig=d.lig, rec=d.rec, programs=programs, feats=d.gene_feats, seeds=d.seeds,
        type_names=[str(x) for x in z["celltype_names"]], program_names=list(d.topic_names),
        seeds_path=str(d.seeds_path), edges_path=str(d.path), input_path=prov["input_path"])
    info = {"dataset": TAG, "niche_column": "niche", "reference_niche": REF_NICHE,
            "disease_niches": tested, "units": unit_names, "type_names": data.type_names,
            "program_names": data.program_names, "nl2": nl2_info,
            "n_cells": int(len(d.ct)), "n_edges": int(len(d.src)),
            "cells_per_group": {g: int((group == i).sum()) for i, g in
                                enumerate([*tested, REF_NICHE, "other"])}}
    return data, info


def known_biology(program: str, sender: str, receiver: str, t: float) -> str:
    """Name of the KNOWN_BIOLOGY entry a both-rule call matches, else ''."""
    for name, k in KNOWN_BIOLOGY.items():
        if program not in k["programs"]:
            continue
        if k["senders"] is not None and sender not in k["senders"]:
            continue
        if k["receivers"] is not None and receiver not in k["receivers"]:
            continue
        if k["sign"] and np.sign(t) != k["sign"]:
            continue
        return name
    return ""


def install():
    cx.install()
    bcs.constants = constants


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    ap.add_argument("--unit_cells", type=int, default=None, help="smoke only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    smoke = args.sim and args.seed == SMOKE_SEED
    if (n_epochs != st.CANONICAL["n_epochs"] or args.unit_cells) and not smoke:
        ap.error("non-canonical epochs / size are for smoke runs only")
    if smoke and args.out_root.resolve() == OUT.resolve():
        ap.error("smoke runs must use a separate --out_root")
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        if args.seed not in SEEDS and not smoke:
            ap.error(f"seed {args.seed} is neither a validation seed {SEEDS} nor the smoke seed")
        if args.seed in SEEDS and tuple(args.estimators) != ESTIMATORS:
            ap.error("validation runs use both estimators")
        kw = {"unit_cells": args.unit_cells} if args.unit_cells else {}
        sim = make_sim(args.scenario, args.seed, **kw)
        sd = eb.receiver_kept_sender_draws(sim, args.seed)
        bcs.check_sender_draws(sd, sim.src, sim.dst, sim.ct)
        install()
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "n_edges": int(len(sim.src)), "n_units": int(sim.n_units),
                "crop_tries": sim.crop_tries, "niche_frac": sim.niche_frac,
                "ref_frac": sim.ref_frac, "type_names": sim.ct_names,
                "type_pairs": sim.type_pairs, "contact_cell": sorted(sim.contact_cell[0])}
        bcs.run(bcs.run_name(args.scenario, args.seed), sim, info, args.estimators,
                args.out_root, args.device, n_epochs, sd, truth=sim.truth()["N"]["C"],
                contact_cell=sim.contact_cell)
    else:
        ok = bcs.stage1_passing(args.out_root)
        est = [e for e in args.estimators if e in ok]
        if not est:
            ap.error(f"no requested estimator passed stage 1 (passing: {ok})")
        data, info = real_data()
        run_real(data, info, est, args.out_root, args.device, n_epochs,
                 bcs.real_sender_draws(data))


def run_real(data, info, estimators, out_root: Path, device: str, n_epochs: int, sd,
             name: str = REAL_NAME):
    import pandas as pd

    cx.PATIENT_ROWS.clear()
    install()
    bcs.run(name, data, info, estimators, out_root, device, n_epochs, sd)
    pc = [p for p in cx.PATIENT_ROWS if len(p)]
    df = pd.concat(pc, ignore_index=True) if pc else pd.DataFrame(
        columns=["estimator", "niche", "s", "r", "d", "lopo_holds", "known_biology"])
    if len(df):
        df["known_biology"] = [
            known_biology(data.program_names[int(r.d)], data.type_names[int(r.s)],
                          data.type_names[int(r.r)], r.t_R) for r in df.itertuples()]
    df.to_csv(out_root / name / "patient_check.csv", index=False)


if __name__ == "__main__":
    main()
