"""Pre-registered study: the both-ends contact rule on crc_wtx with fields of view (FOVs) as
units inside patients (patient fixed effects); simulation matched to that design first, real
data only for an estimator that passes.

WHY
  crc_contact_study (patients as units) was held after its smoke: with 6-7 patients (df 5-6)
  a lone call needs |t| >= 12.5-16.3 on both sides among the 3,180 real tests. Here a unit is
  one FOV x domain of one patient; the niche effect is estimated inside each patient (patient
  fixed effects), so the residual df is the number of FOVs (median 77-97 per testable cell)
  minus the patients. A call then describes these 7 patients (as cosmx_nsclc's tiles described
  its 5), and must hold in all informative patients but at most one (CONSISTENCY).

DECISION RULE (fixed now, before any crc_wtx score is computed)
  Stage 2 with no both-rule C call: differential contact communication is stopped (no further
  datasets for it). With calls: reported with the leave-one-patient-out check and the
  known-biology table of crc_contact_study.

TEST (replaces ns.niche_tests; everything else as bothends_contact_study)
  Per side (receiver: real vs look-alike receivers; sender: real vs look-alike senders), per
  FOV unit u and cell (s, r, program d): C_u as cs.components (NaN below MIN_EDGES 50 sender
  edges in the unit). For tested niche k: rows = units of niche k or REF with finite C; model
  C = patient + beta * [niche k] (OLS, patient fixed effects); t = beta / se, df = rows -
  patients with rows - 1; two-sided p. Informative patient: >= 1 finite niche-k row and >= 1
  finite REF row. Tested when >= MIN_PATIENTS (6) informative patients. CONSISTENCY: per
  informative patient the mean difference (niche k - REF) has beta's sign in all but at most
  MAX_DISCORDANT (1); otherwise p = 1. Rule "both" (primary): intersection-union of the two
  sides as bothends_contact_study (BH, q < 0.05); v3 and sender descriptive. C_nc likewise.
  Patient check (descriptive): for every both-rule call, the same model refitted without each
  patient in turn: both sides p < 0.05 with the call's sign (patient_check.csv).

REAL DATA (stage 2)
  As crc_contact_study (crc_wtx cells.h5ad, git dfa825b; edges, null_local and seeds_F1.json
  from results_ccc/edges/crc_wtx), unit = patient x FOV x domain (cells outside REF / TVA / CRC
  in no tested group). Testable from labels and edge counts only: 5 CRC and 25 TVA (sender,
  receiver) cells (x 20 programs = 600 tests); eligible FOVs per informative patient: median 6
  (niche) and 7 (REF).

SIMULATION (stage 1): FovSim = cosmx_contact_study.TileSim (layout, profiles, programs,
scenarios, truth unchanged) with one crop per patient, split into FOV blocks. Anchored to
crc_wtx labels and edge counts only:
  N_PATIENTS = 6        median informative patients per testable cell (CRC 6, TVA 6-7)
  FOV_CELLS = 1709      median cells per real FOV x domain unit (units >= 500 cells; 295)
  N_BLOCKS = 8          FOV blocks per domain per patient: label-only calibration, 12 crops:
                        planted-pair eligible blocks median 7.5 (niche) and 6.5 (reference)
                        vs real 6 and 7 (10 blocks: 8.5 / 7; 12: 9.5 / 7.5)
  CROP_CELLS = 40000    cells per patient crop (niche + reference = 27,344 cells)
  Niche = the N_BLOCKS * FOV_CELLS cells nearest the midpoint of a random planted-pair edge;
  reference = as many non-niche cells nearest the midpoint of a random planted-pair edge with
  both ends outside the niche (eligible REF FOVs in real data are those where the pair occurs;
  the farthest-point reference of TileSim gave median 1-3 eligible blocks). Each region is
  split into N_BLOCKS spatial k-means blocks; other cells form one unit per patient (in no
  tested group). A crop is accepted when the niche holds >= MIN_EDGES planted-pair edges and
  at least one block of each region is eligible for the planted cell. Expression and library
  as TileSim (patient x crop effects); look-alike receivers and senders per crop (patient). Scenarios as bothends_contact_study. Fresh SEEDS 80-84; SMOKE_SEED 96 (separate root).
CRITERIA (rule "both", per estimator; identical to bothends_contact_study): V1 null, expr,
  comp, depth at most 1 of 5 seeds with any C call, contact FDP <= 0.10; V2 contact_16 called
  in >= 3 of 5 seeds; V3 traps at most 1 of 5 seeds; V4 C_nc at most 1 of 5 seeds. Futility
  stop after every run (run_crc_fov_sim.sh, summarize_bothends_contact.py --study crcfov).

REVISION LOG
  2026-12-07 smoke (seed 96, 30 epochs, job 5999179, git a9684b1): plumbing OK (240,000 cells,
    1,440,000 edges, 102 units, 368 C tests, about 450 s per seedtopic fit). contact_16:
    seedtopic both rule 4 calls, 0 false, contact cell called (t 12.34); model_free 1 call
    (contact cell, t 4.58). recvonly_16: both rule 0 calls (seedtopic and model_free); v3 6
    false calls. Stage 1 chained: seeds 80-84 jobs 5999180-84 (each afterok the previous),
    stage 2 job 5999185 (afterok all).
  2026-12-07 stage 1: seedtopic PASSED, model_free FAILED V2 (45 of 45 runs, jobs 5999180-84,
    git a9684b1 / 3445f91; seeds 81-84 moved to parallel and 250G while queued, no code
    change). seedtopic, rule both: no call in null / expr / comp / depth or either trap (0 of 5
    seeds each); contact FDP 0; contact_4 / 16 / 64 called 5 of 5 each (mean t 5.62 / 11.38 /
    16.05); no C_nc call. Same runs, v3 rule: recvonly_16 false calls in 5 of 5 seeds; sender
    rule: sendonly_16 in 5 of 5. model_free, rule both: contact_16 2 of 5 (mean t 4.65), expr
    1 of 5. Stage 2 job 5999185 killed out of memory at 300G (after the real sender draws,
    before the fit); resubmitted unchanged with --mem=1000G (job 6002806).
  2026-12-07 stage 2 (job 6002806, git 55f02d6, seedtopic, early stop at 168 of 800 epochs,
    2903 s): rule both 0 of 600 C calls and 0 of 600 C_nc calls. Descriptive only: v3 4 C
    calls, all CRC epi_prolif -> epi_prolif (CCL t 3.95, FGF 3.97, NECTIN 5.25, THBS 3.98;
    sender side t -0.84 / -1.71 / -2.28 / -2.84, opposite sign); sender 2 C calls (CRC
    epi_entero -> epi_entero CCL t 4.25, receiver side t -0.48; TVA epi_secretory ->
    epi_entero CXCL t 4.65, receiver side t 1.11). Under the pre-registered rule: no both-rule
    call, so the differential contact communication direction stops; no further datasets.

Outputs: results_crc_fov/{sim_<scenario>_s<seed>,real_crc_wtx_fov}/
         {tests.csv.gz, summary.json[, patient_check.csv]}

Usage:
  python experiments/cellpair/crc_fov_study.py --sim --scenario contact_16 --seed 80
  python experiments/cellpair/crc_fov_study.py --real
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
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import cosmx_contact_study as cx  # noqa: E402
import crc_contact_study as crc  # noqa: E402
import explore_bothends as eb  # noqa: E402
import niche_study as ns  # noqa: E402

OUT = HERE / "results_crc_fov"
TAG = "crc_wtx"
REAL_NAME = f"real_{TAG}_fov"
SEEDS = (80, 81, 82, 83, 84)
SMOKE_SEED = 96
ESTIMATORS = bcs.ESTIMATORS
SCENARIOS = bcs.SCENARIOS
NO_TRUTH, CONTACT, TRAPS = bcs.NO_TRUTH, bcs.CONTACT, bcs.TRAPS
POWER_SCENARIO = bcs.POWER_SCENARIO
MIN_SEEDS_CALLED = bcs.MIN_SEEDS_CALLED
MAX_SEEDS_WITH_CALLS = bcs.MAX_SEEDS_WITH_CALLS
FDP_BAR = bcs.FDP_BAR
RULES = bcs.RULES
REF_NICHE, TESTED = crc.REF_NICHE, crc.TESTED
MIN_PATIENTS = 6
MAX_DISCORDANT = 1
N_PATIENTS = 6
FOV_CELLS = 1709
N_BLOCKS = 8
CROP_CELLS = 40000
LOPO_P = 0.05
logger = logging.getLogger("crc_fov_study")
NICHE_TESTS = ns.niche_tests
UNIT_PATIENT: list = []


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "SCENARIOS": SCENARIOS,
            "REF_NICHE": REF_NICHE, "TESTED": TESTED, "MIN_PATIENTS": MIN_PATIENTS,
            "MAX_DISCORDANT": MAX_DISCORDANT, "N_PATIENTS": N_PATIENTS, "FOV_CELLS": FOV_CELLS,
            "N_BLOCKS": N_BLOCKS, "CROP_CELLS": CROP_CELLS, "LOPO_P": LOPO_P,
            "TILE_SD": cx.TILE_SD, "TILE_LIB_SD": cx.TILE_LIB_SD,
            "KNOWN_BIOLOGY": crc.KNOWN_BIOLOGY, "bothends_contact_study": cx.BCS_CONSTANTS()}


# ----------------------------------------------------------------------------- test
def fe_test(Y: np.ndarray, x: np.ndarray, pat: np.ndarray, min_patients: int | None = None,
            max_discordant: int | None = None) -> dict:
    """Y [N, J] (NaN = missing), x [N] in {0, 1}, pat [N]: OLS of Y on patient fixed effects
    and x, per column. Returns effect, t, df, p (consistency-gated), n rows, informative and
    consistent patient counts, tested mask. Defaults: MIN_PATIENTS, MAX_DISCORDANT."""
    min_patients = MIN_PATIENTS if min_patients is None else min_patients
    max_discordant = MAX_DISCORDANT if max_discordant is None else max_discordant
    fin = np.isfinite(Y)
    Y0 = np.where(fin, Y, 0.0)
    J = Y.shape[1]
    sxx, sxy, syy = np.zeros(J), np.zeros(J), np.zeros(J)
    n_rows, n_pat = np.zeros(J), np.zeros(J)
    diffs = []
    for p in np.unique(pat):
        m = pat == p
        f, y, xp = fin[m], Y0[m], x[m].astype(float)[:, None]
        n = f.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            xb = (f * xp).sum(0) / n
            yb = y.sum(0) / n
            n1 = (f * xp).sum(0)
            n0 = n - n1
            m1 = (y * xp).sum(0) / n1
            m0 = (y * (1 - xp)).sum(0) / n0
        dx = np.where(f, xp - xb, 0.0)
        dy = np.where(f, y - yb, 0.0)
        ok = n > 0
        sxx += np.where(ok, (dx ** 2).sum(0), 0.0)
        sxy += np.where(ok, (dx * dy).sum(0), 0.0)
        syy += np.where(ok, (dy ** 2).sum(0), 0.0)
        n_rows += n
        n_pat += ok
        diffs.append(np.where((n1 > 0) & (n0 > 0), m1 - m0, np.nan))
    D = np.array(diffs)
    inf = np.isfinite(D)
    n_inf = inf.sum(0)
    df = n_rows - n_pat - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = sxy / sxx
        rss = syy - beta * sxy
        se = np.sqrt(rss / df / sxx)
        t = beta / se
    n_cons = (inf & (np.sign(np.where(inf, D, 0.0)) == np.sign(beta)[None])).sum(0)
    tested = (n_inf >= min_patients) & (df >= 1) & (sxx > 0) & np.isfinite(t) & (rss > 0)
    p = np.full(J, np.nan)
    p[tested] = 2 * t_dist.sf(np.abs(t[tested]), df[tested])
    gate = tested & (n_cons < n_inf - max_discordant)
    p[gate] = 1.0
    return {"effect": beta, "t": t, "df": df, "p": p, "n": n_rows, "n_inf": n_inf,
            "n_cons": n_cons, "tested": tested}


def fov_niche_tests(comp: dict, U: int, G: int, niches: list[int], ref: int,
                    min_units: int) -> pd.DataFrame:
    """ns.niche_tests with FOV units and patient fixed effects (docstring TEST); min_units is
    the bothends MIN_UNITS and is replaced by MIN_PATIENTS."""
    pat_u = np.asarray(UNIT_PATIENT[-1])
    if len(pat_u) != U:
        raise ValueError("unit-patient map does not match the analysed units")
    frames = []
    for c in ns.ANALYSES["N"] + ("C_nc",):
        V = comp[c].reshape((U, G) + comp[c].shape[1:])
        tail = V.shape[2:]
        for k in niches:
            Y = np.concatenate([V[:, k].reshape(U, -1), V[:, ref].reshape(U, -1)])
            x = np.r_[np.ones(U), np.zeros(U)]
            r = fe_test(Y, x, np.r_[pat_u, pat_u])
            s_, r_, d_ = ns.cells_index(tail, c)
            f = pd.DataFrame({"analysis": "N", "component": c, "niche": k, "s": s_, "r": r_,
                              "d": d_, "n_units": r["n"], "n_patients": r["n_inf"],
                              "n_consistent": r["n_cons"], "effect": r["effect"],
                              "t": r["t"], "p": r["p"]})
            frames.append(f[r["tested"]])
    return ns.family(frames, ns.ANALYSES["N"])


# ----------------------------------------------------------------------------- simulation
def kmeans_blocks(coords: np.ndarray, mask: np.ndarray, k: int, seed) -> np.ndarray:
    from sklearn.cluster import KMeans

    out = np.full(len(coords), -1)
    idx = np.flatnonzero(mask)
    out[idx] = KMeans(k, n_init=3, random_state=seed).fit_predict(coords[idx])
    return out


class FovSim(cx.TileSim):
    """TileSim with one crop per patient split into FOV blocks (docstring SIMULATION)."""

    def __init__(self, scenario: str, seed: int, n_patients: int = N_PATIENTS,
                 crop_cells: int = CROP_CELLS, n_blocks: int = N_BLOCKS,
                 fov_cells: int = FOV_CELLS):
        self.n_blocks, self.fov_cells, self._blocks = n_blocks, fov_cells, []
        self._block_seed = seed
        super().__init__(scenario, seed, n_tiles=n_patients, n_patients=n_patients,
                         tile_cells=crop_cells)
        if len(self._blocks) != n_patients:
            raise RuntimeError("one accepted region per patient expected")
        crop = self.unit.copy()
        unit = np.empty(len(crop), dtype=np.int64)
        patient, kind = [], []
        nxt = 0
        for u in range(n_patients):
            idx = np.flatnonzero(crop == u)
            bn, br = self._blocks[u]
            lab = np.where(bn >= 0, bn, np.where(br >= 0, n_blocks + br, 2 * n_blocks))
            unit[idx] = nxt + lab
            patient += [u] * (2 * n_blocks + 1)
            kind += ["niche"] * n_blocks + ["ref"] * n_blocks + ["other"]
            nxt += 2 * n_blocks + 1
        self.crop, self.unit, self.n_units = crop, unit, nxt
        self.tile_patient = np.array(patient)
        self.unit_kind = np.array(kind)
        self.pathology = np.ones(nxt)
        self.case = np.ones(nxt, bool)
        self.unit_mask = np.ones(nxt, bool)

    def _regions(self, coords, ct, src, dst, s_c, r_c, rng):
        planted = (ct[src] == s_c) & (ct[dst] == r_c)
        cand = np.flatnonzero(planted)
        n_reg = self.n_blocks * self.fov_cells
        if not len(cand) or 2 * n_reg > len(ct):
            return None
        for it in range(200):
            e = rng.choice(cand)
            c = 0.5 * (coords[src[e]] + coords[dst[e]])
            near = np.argsort(np.linalg.norm(coords - c, axis=1), kind="stable")
            niche = np.zeros(len(ct), bool)
            niche[near[:n_reg]] = True
            if (planted & niche[src] & niche[dst]).sum() < cs.MIN_EDGES:
                continue
            out = np.flatnonzero(planted & ~niche[src] & ~niche[dst])
            if not len(out):
                continue
            e2 = rng.choice(out)
            c2 = 0.5 * (coords[src[e2]] + coords[dst[e2]])
            o = np.argsort(np.linalg.norm(coords - c2, axis=1), kind="stable")
            ref = np.zeros(len(ct), bool)
            ref[o[~niche[o]][:n_reg]] = True
            ks = [self._block_seed, len(self._blocks), it]
            bn = kmeans_blocks(coords, niche, self.n_blocks, np.random.default_rng(ks).integers(2**31))
            br = kmeans_blocks(coords, ref, self.n_blocks, np.random.default_rng(ks + [1]).integers(2**31))
            en = np.bincount(bn[src[planted & niche[src]]], minlength=self.n_blocks)
            er = np.bincount(br[src[planted & ref[src]]], minlength=self.n_blocks)
            if (en >= cs.MIN_EDGES).any() and (er >= cs.MIN_EDGES).any():
                self._blocks.append((bn, br))
                return niche, ref
        return None


class FovOneEndSim(eb.OneEndSim, FovSim):
    """FovSim contact_<rate> with the contact program added to one end only."""


def sim_sender_draws(sim, seed: int) -> np.ndarray:
    """Look-alike senders drawn per patient crop (as TileSim draws them per tile)."""
    fov_unit = sim.unit
    sim.unit = sim.crop
    try:
        sd = eb.receiver_kept_sender_draws(sim, seed)
    finally:
        sim.unit = fov_unit
    bcs.check_sender_draws(sd, sim.src, sim.dst, sim.ct)
    return sd


def make_sim(scenario: str, seed: int, **kw):
    if scenario.split("_")[0] in eb.ONE_END:
        return FovOneEndSim(scenario, seed, **kw)
    sim = FovSim(scenario, seed, **kw)
    sim.contact_cell = sim.truth()["N"]["C"] if scenario.startswith("contact_") else (set(), set())
    return sim


# ----------------------------------------------------------------------------- real data
def fov_units(niche: np.ndarray, patient: np.ndarray, fov: np.ndarray, ref: str = REF_NICHE,
              tested=TESTED):
    """Units (patient x FOV x domain), their patients, and groups per cell (tested niches
    0..K-1, reference K, other K+1)."""
    _, _, group, tested = crc.patient_groups(niche, patient, ref, tested)
    key = np.char.add(np.char.add(np.asarray(patient, dtype=str), "#"),
                      np.char.add(np.char.add(np.asarray(fov, dtype=str), "#"),
                                  np.asarray(niche, dtype=str)))
    unit_names, unit = np.unique(key, return_inverse=True)
    unit_patient = np.array([k.split("#", 1)[0] for k in unit_names])
    return unit, list(unit_names), unit_patient, group, tested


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
    unit, unit_names, unit_patient, group, tested = fov_units(
        obs["niche"].astype(str).to_numpy(), obs["patient"].astype(str).to_numpy(),
        obs["fov"].astype(str).to_numpy())
    programs = [np.asarray(d.seeds[n]["pairs"]) for n in d.topic_names]
    nl2, nl2_info = d.contrast_dst("real")
    K = len(tested)
    data = SimpleNamespace(
        L=d.L, R=d.R, lib=lib, src=d.src, dst=z["dst"], nl_dst=z["null_local_dst"],
        nl2_dst=nl2, nl2_info=nl2_info, ct=d.ct, n_types=len(z["celltype_names"]), unit=unit,
        n_units=len(unit_names), unit_names=unit_names, unit_mask=np.ones(len(unit_names), bool),
        tile_patient=unit_patient, is_real=True, group=group, n_groups=K + 2,
        niches=list(range(K)), ref=K, case=np.ones(len(unit_names), bool),
        lig=d.lig, rec=d.rec, programs=programs, feats=d.gene_feats, seeds=d.seeds,
        type_names=[str(x) for x in z["celltype_names"]], program_names=list(d.topic_names),
        seeds_path=str(d.seeds_path), edges_path=str(d.path), input_path=prov["input_path"])
    info = {"dataset": TAG, "niche_column": "niche", "reference_niche": REF_NICHE,
            "disease_niches": tested, "n_units": len(unit_names),
            "patients": sorted(set(unit_patient.tolist())), "type_names": data.type_names,
            "program_names": data.program_names, "nl2": nl2_info,
            "n_cells": int(len(d.ct)), "n_edges": int(len(d.src))}
    return data, info


# ----------------------------------------------------------------------------- patient check
def patient_check(data, sc: dict, both: pd.DataFrame) -> pd.DataFrame:
    calls = both[(both.component == "C") & both.call]
    if calls.empty:
        return pd.DataFrame()
    C = {side: cx.side_contrast(data, sc, den, nc) for side, (den, nc) in eb.SIDES.items()}
    pat = np.asarray(data.tile_patient)[data.unit_mask]
    U = len(pat)
    rows = []
    for _, c in calls.iterrows():
        k, s, r, d = int(c.niche), int(c.s), int(c.r), int(c.d)
        Y = {side: np.r_[v[:, k, s, r, d], v[:, data.ref, s, r, d]][:, None]
             for side, v in C.items()}
        x = np.r_[np.ones(U), np.zeros(U)]
        pp = np.r_[pat, pat]
        sign = np.sign(c.t_R)
        worst, holds = 0.0, True
        for p in np.unique(pat):
            keep = pp != p
            ps = []
            for side in ("R", "S"):
                f = fe_test(Y[side][keep], x[keep], pp[keep], min_patients=1,
                            max_discordant=10 ** 6)
                same = np.sign(f["effect"][0]) == sign
                ps.append(float(f["p"][0]) if same and np.isfinite(f["p"][0]) else 1.0)
            worst = max(worst, max(ps))
            holds &= max(ps) < LOPO_P
        rows.append({"estimator": c.estimator, "niche": k, "s": s, "r": r, "d": d,
                     "t_R": c.t_R, "t_S": c.t_S, "q_both": c.q,
                     "lopo_worst_p": worst, "lopo_holds": bool(holds)})
    return pd.DataFrame(rows)


PATIENT_ROWS: list = []


def install():
    """Route bothends_contact_study.run through this study: FOV test, constants, and the
    patient check for real data."""
    def rule_tables(data, sc, est):
        UNIT_PATIENT.append(np.asarray(data.tile_patient)[data.unit_mask])
        tabs = cx.BCS_RULE_TABLES(data, sc, est)
        if getattr(data, "is_real", False):
            PATIENT_ROWS.append(patient_check(
                data, {k: v.astype(np.float64) for k, v in sc.items()}, tabs["both"]))
        return tabs

    ns.niche_tests = fov_niche_tests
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
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    smoke = args.sim and args.seed == SMOKE_SEED
    if n_epochs != st.CANONICAL["n_epochs"] and not smoke:
        ap.error("non-canonical epochs are for smoke runs only")
    if smoke and args.out_root.resolve() == OUT.resolve():
        ap.error("smoke runs must use a separate --out_root")
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        if args.seed not in SEEDS and not smoke:
            ap.error(f"seed {args.seed} is neither a validation seed {SEEDS} nor the smoke seed")
        if args.seed in SEEDS and tuple(args.estimators) != ESTIMATORS:
            ap.error("validation runs use both estimators")
        sim = make_sim(args.scenario, args.seed)
        sd = sim_sender_draws(sim, args.seed)
        install()
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "n_edges": int(len(sim.src)), "n_units": int(sim.n_units),
                "crop_tries": sim.crop_tries, "type_names": sim.ct_names,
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
    PATIENT_ROWS.clear()
    install()
    bcs.run(name, data, info, estimators, out_root, device, n_epochs, sd)
    pc = [p for p in PATIENT_ROWS if len(p)]
    df = pd.concat(pc, ignore_index=True) if pc else pd.DataFrame(
        columns=["estimator", "niche", "s", "r", "d", "lopo_holds", "known_biology"])
    if len(df):
        df["known_biology"] = [
            crc.known_biology(data.program_names[int(r.d)], data.type_names[int(r.s)],
                              data.type_names[int(r.r)], r.t_R) for r in df.itertuples()]
    df.to_csv(out_root / name / "patient_check.csv", index=False)


if __name__ == "__main__":
    main()
