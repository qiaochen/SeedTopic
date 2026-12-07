"""Pre-registered study: the both-ends contact rule (bothends_contact_study.py, unchanged) on
CosMx NSCLC, with field-of-view tiles as units; simulation matched to that design first, real
data only for an estimator that passes.

WHY
  bothends_contact_study passed stage 1 (seeds 50-54) but made no call on xenium_pf: its panel
  barely measures the ligands of the pathways the receiver side flagged (CXCL: 2 ligand genes,
  detected in 5.1% of cells; 24 pathways with a ligand and a receptor). Among the prepared
  datasets only cosmx_nsclc combines ligand coverage (97 pathways; CXCL 12 ligands detected in
  62.1% of cells, CCL 17 in 66.0%) with niche labels (the original authors' 9 niches). Its
  limitation: 5 patients, below MIN_UNITS (6), so units are tiles (sample x FOV, 223) and a call
  describes these 5 tumours, not a patient population.

REAL DATA (stage 2)
  cosmx_nsclc, all cells; edges, look-alike receivers (null_local) and pathway seeds
  (seeds_F1.json, 20 programs) from results_ccc/edges/cosmx_nsclc (built 2026-11-26).
  Unit = tile (sample|fov). Reference niche REF_NICHE = "tumor interior" (the most frequent);
  tested niches = the other 8. An edge belongs to its sender's niche (as before).
  Look-alike senders: bothends_contact_study.real_sender_draws (unchanged).
  Everything else as bothends_contact_study: one canonical seedtopic fit on the real documents
  scores every edge set (early stopping by size), model_free likewise, cs.components,
  ns.niche_tests (Delta = niche - reference per tile, one-sample t over tiles, MIN_UNITS 6,
  MIN_EDGES 50), primary rule "both" (intersection-union of receiver and sender sides, BH,
  q < 0.05), descriptive rules v3 and sender.
  Patient check (descriptive, fixed now): for every both-rule call, per patient the number of
  tiles and mean Delta of each side; leave-one-patient-out: both sides one-sample p < 0.05 with
  the call's sign on the remaining tiles, for every left-out patient
  (patient_check.csv).

SIMULATION (stage 1): TileSim = NicheSim (CosMx Lung5_Rep1 layout, profiles, programs,
scenarios and truth unchanged) with the CosMx tile design. Anchored to cosmx_nsclc labels only
(for the 8 tested niches: tiles where the niche and the reference both have >= 100 cells):
  N_TILES = 12        median number of tiles in which a testable real cell is eligible: edge
                      counts only (no expression), MIN_EDGES 50 in the niche and in the
                      reference per tile, testable = >= MIN_UNITS tiles: 40 (niche, sender,
                      receiver) cells (x 20 programs), median 12 tiles. (Tiles where niche and
                      reference both have >= 100 cells: 12, 14, 21, 23, 26, 35, 45, 94.)
  N_PATIENTS_SIM = 3  median number of patients those tiles come from (2, 3, 3, 3, 3, 4, 5, 5);
                      tile u belongs to patient u mod 3
  TILE_CELLS = 2191   median cells per tile (223 tiles)
  NICHE_SHARE = 0.155 median share of the tested niche in those tiles
  REF_SHARE = 0.27    median share of the reference in those tiles
  Per tile: niche = the NICHE_SHARE cells nearest the midpoint of a random CONTACT_PROGRAM
  type-pair edge; reference = the REF_SHARE non-niche cells nearest the cell farthest from that
  midpoint; other cells are not analysed. A tile is accepted when the niche holds >=
  cs.MIN_EDGES planted-pair edges and the reference >= cs.MIN_EDGES edges from planted-type
  senders to planted-type receivers, so the planted cell is eligible in every tile (smoke seed
  97 without the reference condition: eligible in 8 of 24 tiles, mostly a test of the layout).
  V2 therefore measures power for a cell eligible in N_TILES tiles, the real median; real cells
  eligible in fewer tiles have less (stage 2 reports tiles per test). Expression: type rates x patient effect (lognormal sd cs.PATIENT_SD) x tile
  effect (lognormal sd TILE_SD = cs.PATIENT_SD / 2; assumed, not anchored); library: patient
  factor (sd cs.PATIENT_LIB_SD) x tile factor (sd TILE_LIB_SD = cs.PATIENT_LIB_SD / 2). No
  pathology in CosMx: every effect at full strength (p = 1). Scenarios null, expr, comp,
  depth, contact_4/16/64 and the one-end traps recvonly_16 / sendonly_16 as
  bothends_contact_study. Look-alikes as bothends_contact_study (per tile).
  Fresh SEEDS 60-64; SMOKE_SEED 97 (plumbing only, separate output root).
CRITERIA (rule "both", per estimator; identical to bothends_contact_study):
  V1  null, expr, comp, depth: at most 1 of 5 seeds with any C call; contact_4/16/64: mean FDP
      <= 0.10.
  V2  contact_16: the contact cell called in >= 3 of 5 seeds.
  V3  recvonly_16 and sendonly_16: at most 1 of 5 seeds with any C call.
  V4  every scenario: at most 1 of 5 seeds with any C_nc call.
  Usable on real data: V1-V4 all pass. Early stop for futility after every run
  (run_cosmx_contact_sim.sh, summarize_bothends_contact.py --study cosmx --futility).

REVISION LOG
  2026-12-06 smoke (seed 97, 30 epochs, contact_16 and recvonly_16; job 5994377): plumbing OK.
  2026-12-06 stage 1: seedtopic PASSED, model_free FAILED V2 (45 of 45 runs, jobs 5994378-82,
    git 5ab4e04). seedtopic, rule both: no call in null / expr / comp / depth or either trap
    (0 of 5 seeds each); contact FDP 0; contact_16 called 5 of 5 (mean t 5.78), contact_4 1 of
    5, contact_64 5 of 5; no C_nc call. Same runs, v3 rule: recvonly_16 false calls in 5 of 5
    seeds. model_free, rule both: calibrated (no call anywhere) but contact_16 0 of 5 (mean t
    2.65). Stage 2 (job 5994383) for seedtopic only.
  2026-12-06 stage 2 done (job 5994383, code git 5ab4e04; fit early-stopped at 255 of 800
    epochs on 1,000,000 training documents). 800 C tests (40 niche x sender x receiver cells x
    20 programs). Rule both: 0 calls; C_nc 0. v3 rule: 2 calls, both with a flat sender side:
    neutrophils neutrophil -> tumor CCL (receiver t -4.56, sender t -0.71, p_both 0.485) and
    stroma fibroblast -> tumor CCL (receiver t 9.37, sender t 0.61, p_both 0.566). Sender rule
    alone: 0 calls (xenium_pf TNiche: 328).

Outputs: results_cosmx_contact/{sim_<scenario>_s<seed>,real_cosmx_nsclc_niche}/
         {tests.csv.gz, summary.json[, patient_check.csv]}

Usage:
  python experiments/cellpair/cosmx_contact_study.py --sim --scenario contact_16 --seed 60
  python experiments/cellpair/cosmx_contact_study.py --real
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import explore_bothends as eb  # noqa: E402
import niche_study as ns  # noqa: E402

OUT = HERE / "results_cosmx_contact"
TAG = "cosmx_nsclc"
REAL_NAME = f"real_{TAG}_niche"
SEEDS = (60, 61, 62, 63, 64)
SMOKE_SEED = 97
ESTIMATORS = bcs.ESTIMATORS
SCENARIOS = bcs.SCENARIOS
NO_TRUTH, CONTACT, TRAPS = bcs.NO_TRUTH, bcs.CONTACT, bcs.TRAPS
POWER_SCENARIO = bcs.POWER_SCENARIO
MIN_SEEDS_CALLED = bcs.MIN_SEEDS_CALLED
MAX_SEEDS_WITH_CALLS = bcs.MAX_SEEDS_WITH_CALLS
FDP_BAR = bcs.FDP_BAR
RULES = bcs.RULES
REF_NICHE = "tumor interior"
N_TILES = 12
N_PATIENTS_SIM = 3
TILE_CELLS = 2191
NICHE_SHARE = 0.155
REF_SHARE = 0.27
TILE_SD = cs.PATIENT_SD / 2
TILE_LIB_SD = cs.PATIENT_LIB_SD / 2
LOPO_P = 0.05
logger = logging.getLogger("cosmx_contact_study")
BCS_CONSTANTS, BCS_RULE_TABLES = bcs.constants, bcs.rule_tables


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "SCENARIOS": SCENARIOS,
            "REF_NICHE": REF_NICHE, "N_TILES": N_TILES, "N_PATIENTS_SIM": N_PATIENTS_SIM,
            "TILE_CELLS": TILE_CELLS, "NICHE_SHARE": NICHE_SHARE, "REF_SHARE": REF_SHARE,
            "TILE_SD": TILE_SD, "TILE_LIB_SD": TILE_LIB_SD, "LOPO_P": LOPO_P,
            "bothends_contact_study": BCS_CONSTANTS()}


# ----------------------------------------------------------------------------- simulation
class TileSim(ns.NicheSim):
    """NicheSim with CosMx tiles as units: N_TILES crops nested in N_PATIENTS_SIM patients,
    each with a niche and a reference region (docstring SIMULATION)."""

    def __init__(self, scenario: str, seed: int, n_tiles: int = N_TILES,
                 n_patients: int = N_PATIENTS_SIM, tile_cells: int = TILE_CELLS):
        import anndata as ad
        from scipy.spatial import cKDTree

        import seedtopic_ccc as st
        from build_edges import knn_edges
        from simulate_ccc import BASE_RATE, LAYOUT_PATH, LAYOUT_SAMPLE, TYPE_PAIRS, make_db
        from simulate_seedtopic_ccc import simulation_seeds

        if scenario not in cs.SCENARIOS:
            raise ValueError(scenario)
        self.scenario, self.seed = scenario, seed
        a = ad.read_h5ad(LAYOUT_PATH, backed="r")
        m = (a.obs["sample"].astype(str) == LAYOUT_SAMPLE).to_numpy()
        xy = np.asarray(a.obsm["spatial"][np.flatnonzero(m)], dtype=np.float64)
        labels = a.obs["cell_type"].astype(str).to_numpy()[m]
        names, ct_all = np.unique(labels, return_inverse=True)
        self.ct_names = list(names)
        S = self.n_types = len(names)
        tid = {n: i for i, n in enumerate(names)}
        self.type_pairs = [(tid[s], tid[r]) for s, r in TYPE_PAIRS]
        self.comp_types = (tid[cs.COMP_DONOR], tid[cs.COMP_TARGET])
        rng_db = np.random.default_rng([seed, 9])
        self.A_L, self.A_R, self.member, self.mask = make_db(rng_db)
        self.lig, self.rec = self.A_L.argmax(0), self.A_R.argmax(0)
        n_l, n_r = self.A_L.shape[0], self.A_R.shape[0]
        self.programs = [np.flatnonzero(self.mask[d]) for d in range(self.mask.shape[0])]
        self.seeds, lu, ru = simulation_seeds(self.A_L, self.A_R, self.mask)
        self.feats = st.feature_names(lu, ru)
        st.check_seeds(self.seeds, self.feats)
        type_L0 = rng_db.gamma(2.0, BASE_RATE / 2.0, (S, n_l))
        type_R0 = rng_db.gamma(2.0, BASE_RATE / 2.0, (S, n_r))
        planted_l = self.A_L[:, self.member[:4].any(0)].sum(1) > 0
        self.raised_ligands = np.flatnonzero((self.A_L @ self.member[cs.EXPR_PROGRAM] > 0)
                                             & ~planted_l)
        if not len(self.raised_ligands):
            raise ValueError("expression program has no ligand outside programs 0-3")
        s_c, r_c = self.type_pairs[cs.CONTACT_PROGRAM]
        s_e = self.type_pairs[cs.EXPR_PROGRAM][0]

        self.tile_patient = np.arange(n_tiles) % n_patients
        pat = []
        for q in range(n_patients):
            rng_p = np.random.default_rng([seed, 13, q])
            pat.append((type_L0 * rng_p.lognormal(0.0, cs.PATIENT_SD, type_L0.shape),
                        type_R0 * rng_p.lognormal(0.0, cs.PATIENT_SD, type_R0.shape),
                        rng_p.lognormal(0.0, cs.PATIENT_LIB_SD)))
        tree = cKDTree(xy)
        parts, off, self.crop_tries, self.niche_frac, self.ref_frac = [], 0, [], [], []
        for u in range(n_tiles):
            rng = np.random.default_rng([seed, 11, u])
            for tries in range(1, cs.MAX_CROP_TRIES + 1):
                idx = tree.query(xy[rng.integers(len(xy))], k=tile_cells)[1]
                coords, ct = xy[idx], ct_all[idx].copy()
                src, dst, _ = knn_edges(coords, 6)
                act = self._placements(coords, ct, src, dst, rng)
                reg = self._regions(coords, ct, src, dst, s_c, r_c, rng) if act else None
                if act is not None and reg is not None:
                    break
            else:
                raise RuntimeError(f"tile {u}: no feasible crop")
            niche, ref = reg
            self.crop_tries.append(tries)
            self.niche_frac.append(float(niche.mean()))
            self.ref_frac.append(float(ref.mean()))
            rng_e = np.random.default_rng([seed, 12, u])
            if scenario == "comp":
                donor = np.flatnonzero((ct == self.comp_types[0]) & niche)
                ct[rng_e.choice(donor, int(round(cs.COMP_FRAC * len(donor))),
                                replace=False)] = self.comp_types[1]
            pL, pR, plib = pat[self.tile_patient[u]]
            type_L = pL * rng_e.lognormal(0.0, TILE_SD, pL.shape)
            type_R = pR * rng_e.lognormal(0.0, TILE_SD, pR.shape)
            base_L, base_R = type_L[ct], type_R[ct]
            if scenario == "expr":
                cells = np.flatnonzero((ct == s_e) & niche)
                base_L[np.ix_(cells, self.raised_ligands)] *= cs.EXPR_FOLD
            lib = rng_e.gamma(5.0, cs.LIB_MEAN * plib * rng_e.lognormal(0.0, TILE_LIB_SD) / 5.0,
                              len(ct))
            if scenario == "depth":
                lib[niche] *= cs.DEPTH_FOLD
            rates = {d: (cs.BASE_PROG_RATE, act[d]) for d in cs.BASE_PROGRAMS}
            if scenario.startswith("contact_"):
                in_n = (ct[src] == s_c) & (ct[dst] == r_c) & niche[src] & niche[dst]
                rates[cs.CONTACT_PROGRAM] = (float(scenario.split("_")[1]), in_n)
            L, R = self._counts_cells(src, dst, rates, base_L, base_R, lib, rng_e)
            nl, nl2 = cs.null_edges(coords, ct, src, dst, seed * 1000 + u)
            group = np.full(len(ct), 2)
            group[niche], group[ref] = 0, 1
            parts.append((coords, ct, src + off, dst + off, nl + off, nl2 + off, L, R,
                          np.full(len(ct), u), group))
            off += len(ct)
        cat = lambda i: np.concatenate([q[i] for q in parts])  # noqa: E731
        self.coords, self.ct, self.src, self.dst = cat(0), cat(1), cat(2), cat(3)
        self.nl_dst, self.nl2_dst, self.L, self.R, self.unit = cat(4), cat(5), cat(6), cat(7), cat(8)
        self.group = cat(9)
        self.lib = self.L.sum(1) + self.R.sum(1)
        self.n_units = n_tiles
        self.pathology = np.ones(n_tiles)
        self.case = np.ones(n_tiles, bool)
        self.unit_mask = np.ones(n_tiles, bool)
        self.n_groups, self.niches, self.ref = 3, [0], 1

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


class TileOneEndSim(eb.OneEndSim, TileSim):
    """TileSim contact_<rate> with the contact program added to one end only."""


def make_sim(scenario: str, seed: int, **kw):
    if scenario.split("_")[0] in eb.ONE_END:
        return TileOneEndSim(scenario, seed, **kw)
    sim = TileSim(scenario, seed, **kw)
    sim.contact_cell = sim.truth()["N"]["C"] if scenario.startswith("contact_") else (set(), set())
    return sim


# ----------------------------------------------------------------------------- real data
def tile_groups(niche: np.ndarray, sample: np.ndarray, fov: np.ndarray, ref: str = REF_NICHE):
    """Units (tiles) and groups (tested niches 0..K-1, reference K) per cell."""
    niche = np.asarray(niche, dtype=str)
    if ref not in set(niche):
        raise ValueError(f"reference niche {ref!r} absent")
    tested = sorted(str(n) for n in set(niche) - {ref})
    gid = {n: i for i, n in enumerate(tested)}
    group = np.array([gid.get(n, len(tested)) for n in niche])
    tiles = np.char.add(np.char.add(np.asarray(sample, dtype=str), "|"),
                        np.asarray(fov, dtype=str))
    unit_names, unit = np.unique(tiles, return_inverse=True)
    return unit, list(unit_names), group, tested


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
    unit, unit_names, group, tested = tile_groups(obs["niche"].astype(str).to_numpy(),
                                                  obs["sample"].astype(str).to_numpy(),
                                                  obs["fov"].astype(str).to_numpy())
    tile_patient = obs["patient"].astype(str).groupby(unit).agg(
        lambda x: x.iloc[0] if x.nunique() == 1 else None)
    if tile_patient.isna().any():
        raise ValueError("a tile spans patients")
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in d.topic_names]
    nl2, nl2_info = d.contrast_dst("real")
    G = len(tested) + 1
    data = SimpleNamespace(
        L=d.L, R=d.R, lib=lib, src=d.src, dst=z["dst"], nl_dst=z["null_local_dst"],
        nl2_dst=nl2, nl2_info=nl2_info, ct=d.ct, n_types=len(z["celltype_names"]), unit=unit,
        n_units=len(unit_names), unit_names=unit_names, unit_mask=np.ones(len(unit_names), bool),
        tile_patient=tile_patient.to_numpy(dtype=str), is_real=True, group=group, n_groups=G,
        niches=list(range(len(tested))), ref=len(tested), case=np.ones(len(unit_names), bool),
        lig=d.lig, rec=d.rec, programs=programs, feats=d.gene_feats, seeds=d.seeds,
        type_names=[str(x) for x in z["celltype_names"]], program_names=list(d.topic_names),
        seeds_path=str(d.seeds_path), edges_path=str(d.path), input_path=prov["input_path"])
    info = {"dataset": TAG, "niche_column": "niche", "reference_niche": REF_NICHE,
            "disease_niches": tested, "units": unit_names,
            "tile_patient": data.tile_patient.tolist(), "type_names": data.type_names,
            "program_names": data.program_names, "nl2": nl2_info,
            "n_cells": int(len(d.ct)), "n_edges": int(len(d.src))}
    return data, info


# ----------------------------------------------------------------------------- patient check
def side_contrast(data, sc: dict, den: str, nc: str) -> np.ndarray:
    """Per-tile C [U, G, S, S, D] for one side (as eb.side_table, before the tests)."""
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    keep = data.unit_mask[data.unit[data.src]]
    src, dst = data.src[keep], data.dst[keep]
    S_ = {k: v[keep] for k, v in sc.items()}
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    unit = np.where(data.unit_mask[data.unit], remap[data.unit], 0)
    U, G = int(data.unit_mask.sum()), data.n_groups
    comp = cs.components(S_["real"], S_[den], S_[nc], src, dst, data.ct, unit * G + data.group,
                         data.n_types, U * G, eps)
    return comp["C"].reshape((U, G) + comp["C"].shape[1:])


def patient_check(data, sc: dict, both: pd.DataFrame) -> pd.DataFrame:
    calls = both[(both.component == "C") & both.call]
    if calls.empty:
        return pd.DataFrame()
    C = {side: side_contrast(data, sc, den, nc) for side, (den, nc) in eb.SIDES.items()}
    pat = np.asarray(data.tile_patient)[data.unit_mask]
    rows = []
    for _, c in calls.iterrows():
        k, s, r, d = int(c.niche), int(c.s), int(c.r), int(c.d)
        D = {side: v[:, k, s, r, d] - v[:, data.ref, s, r, d] for side, v in C.items()}
        ok = np.isfinite(D["R"]) & np.isfinite(D["S"])
        sign = np.sign(c.t_R)
        per, holds, worst = [], True, 0.0
        for p in np.unique(pat[ok]):
            m = ok & (pat == p)
            per.append(f"{p}: n {int(m.sum())}, R {D['R'][m].mean():.3g}, S {D['S'][m].mean():.3g}")
            rest = ok & (pat != p)
            ps = []
            for side in ("R", "S"):
                t = ns.one_sample(D[side][rest][:, None], 2)
                same = np.sign(t["effect"][0]) == sign
                ps.append(float(t["p"][0]) if same and np.isfinite(t["p"][0]) else 1.0)
            worst = max(worst, max(ps))
            holds &= max(ps) < LOPO_P
        rows.append({"estimator": c.estimator, "niche": k, "s": s, "r": r, "d": d,
                     "t_R": c.t_R, "t_S": c.t_S, "q_both": c.q, "n_tiles": int(ok.sum()),
                     "n_patients": int(len(np.unique(pat[ok]))), "per_patient": "; ".join(per),
                     "lopo_worst_p": worst, "lopo_holds": bool(holds)})
    return pd.DataFrame(rows)


PATIENT_ROWS: list = []


def install():
    """Route bothends_contact_study.run through this study's constants; collect the patient
    check for real data."""
    def rule_tables(data, sc, est):
        tabs = BCS_RULE_TABLES(data, sc, est)
        if getattr(data, "is_real", False):
            pc = patient_check(data, {k: v.astype(np.float64) for k, v in sc.items()},
                               tabs["both"])
            PATIENT_ROWS.append(pc)
        return tabs

    bcs.rule_tables = rule_tables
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
    ap.add_argument("--n_tiles", type=int, default=None, help="smoke only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    smoke = args.sim and args.seed == SMOKE_SEED
    if (n_epochs != st.CANONICAL["n_epochs"] or args.n_tiles) and not smoke:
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
        kw = {"n_tiles": args.n_tiles} if args.n_tiles else {}
        sim = make_sim(args.scenario, args.seed, **kw)
        sd = eb.receiver_kept_sender_draws(sim, args.seed)
        bcs.check_sender_draws(sd, sim.src, sim.dst, sim.ct)
        install()
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "n_edges": int(len(sim.src)), "n_tiles": int(sim.n_units),
                "tile_patient": sim.tile_patient.tolist(), "crop_tries": sim.crop_tries,
                "niche_frac": sim.niche_frac, "ref_frac": sim.ref_frac,
                "type_names": sim.ct_names, "type_pairs": sim.type_pairs,
                "contact_cell": sorted(sim.contact_cell[0])}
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
    PATIENT_ROWS.clear()
    install()
    bcs.run(name, data, info, estimators, out_root, device, n_epochs, sd)
    pc = [p for p in PATIENT_ROWS if len(p)]
    (pd.concat(pc, ignore_index=True) if pc else pd.DataFrame(
        columns=["estimator", "niche", "s", "r", "d", "lopo_holds"])).to_csv(
        out_root / name / "patient_check.csv", index=False)


if __name__ == "__main__":
    main()
