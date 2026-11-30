"""Pre-registered secondary study (xenium_pf): within-slide niche contrast and pathology
dose-response of the condition_study decomposition. Motivated by Harmonics (Liu et al.,
bioRxiv 2026.10.12.758505): disease niches compared with normal-like niches of the same
diseased slide, and slide-level association with pathologist-estimated pathology.

DATA AND UNITS
  xenium_pf disease slides only (35 slides, 26 patients); unit = patient (a patient's
  slides pooled; pathology = mean percent_pathology of the patient's slides).
  Niches: the original authors' CNiche labels (primary; composition-based); TNiche
  (transcript-based) as sensitivity. Niche roles from condition frequencies only (no
  outcome): ratio = share of Disease cells / share of Control cells in the niche;
  disease niche: ratio >= DISEASE_RATIO; reference: ratio <= REFERENCE_RATIO (pooled).
  An edge belongs to its sender's niche.

DECOMPOSITION AND ESTIMATORS
  As condition_study (A, X, C per unit and cell; C_nc negative control; seedtopic primary
  fitted on all xenium_pf edges with the condition_study pipeline, model_free reference).

ANALYSIS N: WITHIN-SLIDE NICHE CONTRAST (per disease niche k, components X, C)
  Delta_u = value(u, k) - value(u, reference) for each unit with both eligible (MIN_EDGES
  edges each); one-sample t-test of Delta over units (>= MIN_UNITS); BH over all niches,
  cells and X, C. A is not tested: niches are defined by composition (circular).
  C_nc Delta with its own BH.
ANALYSIS P: PATHOLOGY DOSE-RESPONSE (components A, X, C over the whole slide)
  OLS slope of unit values on pathology (>= MIN_UNITS units), t-test; BH over A, X, C.
  C_nc slope with its own BH.

STAGE 1: VALIDATION ON SIMULATION (known truth, same code)
  26 patients (all diseased), one SIM_CELLS_PER_PATIENT-cell CosMx crop each
  (condition_study.CondSim layout, profile, libraries, base programs 0-2 everywhere).
  Pathology p_u = SIM_PATHOLOGY / 100 (the 26 xenium_pf patient means). Each patient has a
  niche: the NICHE_SHARE fraction of cells nearest the midpoint of a random CONTACT_PROGRAM
  type-pair edge, with >= MIN_ACTIVE_PATIENT such edges inside (chosen before any effect).
  Scale anchored to xenium_pf labels (no outcomes): SIM_CELLS_PER_PATIENT = median disease
  cells per patient; NICHE_SHARE = median share of disease cells in a CNiche disease niche. Scenarios, effects inside the niche, scaled by p_u:
    null         none
    expr         raised ligands of EXPR_PROGRAM x (1 + (EXPR_FOLD - 1) p) in its sender type
    comp         COMP_FRAC p of COMP_DONOR cells relabelled COMP_TARGET
    depth        library x (1 + (DEPTH_FOLD - 1) p)
    contact_<r>  CONTACT_PROGRAM at rate r p on its type-pair edges inside the niche
  Truth (affected cells as in condition_study, compositional side effects):
    N: X true in expr, C true in contact; comp and depth have no true cells.
    P: A true in comp, X true in expr, C true in contact.
  V1 (per analysis and estimator): mean family FDP over seeds <= FDR in every non-null
     scenario; null (where any call has FDP 1): at most 1 of the seeds with any call.
  V2 (per analysis, estimator, component): X in expr and A in comp (P only): mean share of
     true cells called >= 0.5; C in contact_16: true cell called in >= 3 of 5 seeds.
  A component of an analysis is interpreted on real data only for an estimator passing
  V1 and V2 for it.

STAGE 2: xenium_pf (CNiche primary, TNiche sensitivity).

REVISION LOG (before any Stage 1 seed was run)
  Smoke test (seed 99, model_free; 3000-cell patients, niche = cells within radius 0.3):
  no true N cell reached MIN_EDGES (patients ~10x smaller than xenium_pf). Patient size and
  niche share were anchored to xenium_pf labels (above); effects, thresholds and tests
  unchanged. V1 wording clarified: the FDP criterion excludes null, where a single call gives
  FDP 1 and the seed-count criterion applies (otherwise the null allowance is vacuous).
  STAGE 1 STOPPED at 12 of 35 runs (seeds 0-1), when V1 had failed for every analysis and
  estimator whatever the remaining seeds: N depth had family FDP 1 in both seeds (seedtopic 5
  and 95 false calls, model_free 1 and 2), so the mean over 5 seeds is >= 0.4; seedtopic P
  contact_64 seed 0 had FDP 1 (mean >= 0.2); model_free P made no true call (A 0/68 in comp,
  X 0/60 and 0/45 in expr). No stage 2.

Outputs: results_niche_study/<run>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/niche_study.py --sim --scenario contact_16 --seed 0
  python experiments/cellpair/niche_study.py --real --niche CNiche
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
from build_edges import git_commit, knn_edges  # noqa: E402

logger = logging.getLogger("niche_study")
OUT = HERE / "results_niche_study"
TAG = "xenium_pf"
DISEASE = "Disease"
NICHE_COLUMNS = ("CNiche", "TNiche")
DISEASE_RATIO = 4.0
REFERENCE_RATIO = 0.5
SIM_CELLS_PER_PATIENT = 30000
NICHE_SHARE = 0.0735
SIM_PATHOLOGY = (20, 30, 45, 45, 45, 50, 55, 55, 65, 65, 65, 70, 75, 75, 78.33, 87.5, 92.5,
                 95, 95, 100, 100, 100, 100, 100, 100, 100)
N_PATIENTS = len(SIM_PATHOLOGY)
SCENARIOS = cs.SCENARIOS
ANALYSES = {"N": ("X", "C"), "P": ("A", "X", "C")}


# ----------------------------------------------------------------------------- tests
def one_sample(D: np.ndarray, min_units: int) -> dict:
    fin = np.isfinite(D)
    n = fin.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(fin, D, 0.0).sum(0) / n
        v = np.where(fin, (D - m) ** 2, 0.0).sum(0) / (n - 1)
        t = m / np.sqrt(v / n)
    tested = (n >= min_units) & np.isfinite(t) & (v > 0)
    p = np.full(D.shape[1], np.nan)
    p[tested] = 2 * t_dist.sf(np.abs(t[tested]), n[tested] - 1)
    return {"n": n, "effect": m, "t": t, "p": p, "tested": tested}


def slope(V: np.ndarray, x: np.ndarray, min_units: int) -> dict:
    fin = np.isfinite(V)
    w = fin.astype(float)
    n = w.sum(0)
    Y = np.where(fin, V, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = (w * x[:, None]).sum(0) / n
        my = Y.sum(0) / n
        dx = np.where(fin, x[:, None] - mx, 0.0)
        dy = np.where(fin, V - my, 0.0)
        sxx, sxy, syy = (dx ** 2).sum(0), (dx * dy).sum(0), (dy ** 2).sum(0)
        b = sxy / sxx
        s2 = (syy - b * sxy) / (n - 2)
        t = b / np.sqrt(s2 / sxx)
    tested = (n >= min_units) & np.isfinite(t) & (sxx > 0) & (s2 > 0)
    p = np.full(V.shape[1], np.nan)
    p[tested] = 2 * t_dist.sf(np.abs(t[tested]), n[tested] - 2)
    return {"n": n, "effect": b, "t": t, "p": p, "tested": tested}


def cells_index(shape_tail: tuple, comp: str):
    if comp == "A":
        s, r = np.unravel_index(np.arange(int(np.prod(shape_tail))), shape_tail)
        return s, r, np.full(len(s), -1)
    return np.unravel_index(np.arange(int(np.prod(shape_tail))), shape_tail)


def family(frames: list[pd.DataFrame], comps: tuple) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True)
    fam = df["component"].isin(comps).to_numpy()
    df["q"] = np.nan
    df.loc[fam, "q"] = cs.bh(df.loc[fam, "p"].to_numpy())
    df.loc[~fam, "q"] = cs.bh(df.loc[~fam, "p"].to_numpy())
    df["call"] = df["q"] < cs.FDR
    return df


def niche_tests(comp: dict, U: int, G: int, niches: list[int], ref: int,
                min_units: int) -> pd.DataFrame:
    frames = []
    for c in ANALYSES["N"] + ("C_nc",):
        V = comp[c].reshape((U, G) + comp[c].shape[1:])
        tail = V.shape[2:]
        for k in niches:
            r = one_sample((V[:, k] - V[:, ref]).reshape(U, -1), min_units)
            s_, r_, d_ = cells_index(tail, c)
            f = pd.DataFrame({"analysis": "N", "component": c, "niche": k, "s": s_, "r": r_,
                              "d": d_, "n_units": r["n"], "effect": r["effect"], "t": r["t"],
                              "p": r["p"]})
            frames.append(f[r["tested"]])
    return family(frames, ANALYSES["N"])


def pathology_tests(comp: dict, x: np.ndarray, min_units: int) -> pd.DataFrame:
    frames = []
    for c in ANALYSES["P"] + ("C_nc",):
        U = comp[c].shape[0]
        r = slope(comp[c].reshape(U, -1), x, min_units)
        s_, r_, d_ = cells_index(comp[c].shape[1:], c)
        f = pd.DataFrame({"analysis": "P", "component": c, "niche": -1, "s": s_, "r": r_,
                          "d": d_, "n_units": r["n"], "effect": r["effect"], "t": r["t"],
                          "p": r["p"]})
        frames.append(f[r["tested"]])
    return family(frames, ANALYSES["P"])


def analyse(data: SimpleNamespace, est: str, out_dir: Path, device: str, n_epochs: int):
    """data: condition_study fields plus group (per cell; an edge takes its sender's), n_groups,
    niches, ref,
    unit_mask (units analysed), pathology (per analysed unit)."""
    sc, info = cs.estimator_scores(est, data, out_dir, device, n_epochs)
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    if (eps <= 0).any():
        raise ValueError(f"{est}: program with zero mean real score")
    keep = data.unit_mask[data.unit[data.src]]
    src, dst = data.src[keep], data.dst[keep]
    S = {k: v[keep] for k, v in sc.items()}
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    unit = np.where(data.unit_mask[data.unit], remap[data.unit], 0)
    U, G = int(data.unit_mask.sum()), data.n_groups
    gu = unit * G + data.group
    comp_n = cs.components(S["real"], S["null_local"], S["null_local2"], src, dst, data.ct, gu,
                           data.n_types, U * G, eps)
    comp_p = cs.components(S["real"], S["null_local"], S["null_local2"], src, dst, data.ct,
                           unit, data.n_types, U, eps)
    df = pd.concat([niche_tests(comp_n, U, G, data.niches, data.ref, cs.MIN_UNITS),
                    pathology_tests(comp_p, data.pathology, cs.MIN_UNITS)], ignore_index=True)
    df.insert(0, "estimator", est)
    return df, {**info, "eps": eps.tolist()}


# ----------------------------------------------------------------------------- simulation
class NicheSim(cs.CondSim):
    """Patients with a niche; effects inside the niche scaled by pathology (docstring)."""

    def __init__(self, scenario: str, seed: int, pathology=SIM_PATHOLOGY,
                 cells_per_patient: int = SIM_CELLS_PER_PATIENT):
        import anndata as ad
        from scipy.spatial import cKDTree

        import seedtopic_ccc as st
        from simulate_ccc import BASE_RATE, LAYOUT_PATH, LAYOUT_SAMPLE, TYPE_PAIRS, make_db
        from simulate_seedtopic_ccc import simulation_seeds

        if scenario not in SCENARIOS:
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

        tree = cKDTree(xy)
        self.pathology = np.asarray(pathology, dtype=float) / 100.0
        parts, off, self.crop_tries, self.niche_frac = [], 0, [], []
        for u, p in enumerate(self.pathology):
            rng = np.random.default_rng([seed, 11, u])
            for tries in range(1, cs.MAX_CROP_TRIES + 1):
                idx = tree.query(xy[rng.integers(len(xy))], k=cells_per_patient)[1]
                coords, ct = xy[idx], ct_all[idx].copy()
                src, dst, _ = knn_edges(coords, 6)
                act = self._placements(coords, ct, src, dst, rng)
                niche = self._niche(coords, ct, src, dst, s_c, r_c, rng) if act else None
                if act is not None and niche is not None:
                    break
            else:
                raise RuntimeError(f"patient {u}: no feasible crop")
            self.crop_tries.append(tries)
            self.niche_frac.append(float(niche.mean()))
            rng_e = np.random.default_rng([seed, 12, u])
            if scenario == "comp":
                donor = np.flatnonzero((ct == self.comp_types[0]) & niche)
                ct[rng_e.choice(donor, int(round(cs.COMP_FRAC * p * len(donor))),
                                replace=False)] = self.comp_types[1]
            type_L = type_L0 * rng_e.lognormal(0.0, cs.PATIENT_SD, type_L0.shape)
            type_R = type_R0 * rng_e.lognormal(0.0, cs.PATIENT_SD, type_R0.shape)
            base_L, base_R = type_L[ct], type_R[ct]
            if scenario == "expr":
                cells = np.flatnonzero((ct == s_e) & niche)
                base_L[np.ix_(cells, self.raised_ligands)] *= 1 + (cs.EXPR_FOLD - 1) * p
            lib = rng_e.gamma(5.0, cs.LIB_MEAN * rng_e.lognormal(0.0, cs.PATIENT_LIB_SD) / 5.0,
                              len(ct))
            if scenario == "depth":
                lib[niche] *= 1 + (cs.DEPTH_FOLD - 1) * p
            rates = {d: (cs.BASE_PROG_RATE, act[d]) for d in cs.BASE_PROGRAMS}
            if scenario.startswith("contact_"):
                in_n = (ct[src] == s_c) & (ct[dst] == r_c) & niche[src] & niche[dst]
                rates[cs.CONTACT_PROGRAM] = (float(scenario.split("_")[1]) * p, in_n)
            L, R = self._counts_cells(src, dst, rates, base_L, base_R, lib, rng_e)
            nl, nl2 = cs.null_edges(coords, ct, src, dst, seed * 1000 + u)
            parts.append((coords, ct, src + off, dst + off, nl + off, nl2 + off, L, R,
                          np.full(len(ct), u), niche.astype(int)))
            off += len(ct)
        cat = lambda i: np.concatenate([q[i] for q in parts])  # noqa: E731
        self.coords, self.ct, self.src, self.dst = cat(0), cat(1), cat(2), cat(3)
        self.nl_dst, self.nl2_dst, self.L, self.R, self.unit = cat(4), cat(5), cat(6), cat(7), cat(8)
        self.group = np.where(cat(9) == 1, 0, 1)
        self.lib = self.L.sum(1) + self.R.sum(1)
        self.n_units = len(self.pathology)
        self.case = np.ones(self.n_units, bool)
        self.unit_mask = np.ones(self.n_units, bool)
        self.n_groups, self.niches, self.ref = 2, [0], 1

    def _niche(self, coords, ct, src, dst, s_c, r_c, rng):
        cand = np.flatnonzero((ct[src] == s_c) & (ct[dst] == r_c))
        for _ in range(200):
            if not len(cand):
                return None
            e = rng.choice(cand)
            c = 0.5 * (coords[src[e]] + coords[dst[e]])
            near = np.argsort(np.linalg.norm(coords - c, axis=1), kind="stable")
            niche = np.zeros(len(ct), bool)
            niche[near[:int(round(NICHE_SHARE * len(ct)))]] = True
            if ((ct[src] == s_c) & (ct[dst] == r_c) & niche[src] & niche[dst]).sum() \
                    >= cs.MIN_ACTIVE_PATIENT:
                return niche
        return None

    def _counts_cells(self, src, dst, rates, base_L, base_R, lib, rng):
        N, K = len(base_L), 6
        prog_L = self.member.astype(float) @ self.A_L.T
        prog_L /= np.maximum(prog_L.sum(1, keepdims=True), 1e-12)
        prog_R = self.member.astype(float) @ self.A_R.T
        prog_R /= np.maximum(prog_R.sum(1, keepdims=True), 1e-12)
        rate_L, rate_R = base_L.copy(), base_R.copy()
        for d, (rate, a) in rates.items():
            rate_L += rate * (np.bincount(src[a], minlength=N) / K)[:, None] * prog_L[d][None]
            rate_R += rate * (np.bincount(dst[a], minlength=N) / K)[:, None] * prog_R[d][None]
        mu_L = rate_L / rate_L.sum(1, keepdims=True) * lib[:, None]
        mu_R = rate_R / rate_R.sum(1, keepdims=True) * lib[:, None]
        return rng.poisson(mu_L).astype(np.float32), rng.poisson(mu_R).astype(np.float32)

    def truth(self) -> dict:
        base = super().truth()
        return {"N": {"A": (set(), set()),
                      "X": base["X"] if self.scenario != "comp" else (set(), set()),
                      "C": base["C"]},
                "P": base}


def evaluate(df: pd.DataFrame, truth: dict) -> dict:
    out = {}
    for a, comps in ANALYSES.items():
        f = df[df["analysis"] == a]
        out[a] = {}
        for c in comps:
            g = f[f["component"] == c]
            keys = list(zip(g["s"], g["r"], g["d"]))
            true, aff = truth[a][c]
            is_true = np.array([k in true for k in keys], bool)
            is_aff = np.array([k in aff for k in keys], bool)
            call = g["call"].to_numpy(bool)
            out[a][c] = {"n_tests": int(len(g)), "n_calls": int(call.sum()),
                         "n_false": int((call & ~is_true & ~is_aff).sum()), "n_true": len(true),
                         "n_true_tested": int(is_true.sum()),
                         "n_true_called": int((call & is_true).sum()),
                         "power": float((call & is_true).sum() / len(true)) if true else None}
        calls = sum(out[a][c]["n_calls"] for c in comps)
        false = sum(out[a][c]["n_false"] for c in comps)
        out[a]["family"] = {"n_calls": calls, "n_false": false, "fdp": false / max(calls, 1)}
        nc = f[f["component"] == "C_nc"]
        out[a]["C_nc"] = {"n_tests": int(len(nc)), "n_calls": int(nc["call"].sum())}
    return out


# ----------------------------------------------------------------------------- real data
def niche_roles(niche: np.ndarray, cond: np.ndarray) -> pd.DataFrame:
    tab = pd.crosstab(pd.Series(niche, name="niche"), pd.Series(cond, name="condition"))
    share = tab / tab.sum(0)
    ratio = share[DISEASE] / share.drop(columns=DISEASE).iloc[:, 0].replace(0, np.nan)
    roles = pd.DataFrame({"n_control": tab.drop(columns=DISEASE).iloc[:, 0],
                          "n_disease": tab[DISEASE], "ratio": ratio.fillna(np.inf)})
    roles["role"] = np.where(roles["ratio"] >= DISEASE_RATIO, "disease",
                             np.where(roles["ratio"] <= REFERENCE_RATIO, "reference", "other"))
    return roles


def real_data(niche_col: str) -> tuple[SimpleNamespace, dict]:
    import anndata as ad

    data = cs.real_data(TAG)
    a = ad.read_h5ad(data.input_path, backed="r")
    obs = a.obs[[niche_col, "percent_pathology", "condition", "patient"]].copy()
    if not np.array_equal(np.asarray(a.obs_names, dtype=str),
                          np.asarray(np.load(data.edges_path, allow_pickle=False)["obs_names"])):
        raise ValueError("cell order differs")
    niche = obs[niche_col].astype(str).to_numpy()
    cond = obs["condition"].astype(str).to_numpy()
    roles = niche_roles(niche, cond)
    dis = sorted(roles.index[roles.role == "disease"])
    ref = sorted(roles.index[roles.role == "reference"])
    if not dis or not ref:
        raise ValueError(f"{niche_col}: disease niches {dis}, reference {ref}")
    gid = {n: i for i, n in enumerate(dis)}
    G = len(dis) + 2
    cell_group = np.array([gid.get(n, len(dis) if n in ref else len(dis) + 1) for n in niche])
    data.group = cell_group
    data.n_groups, data.niches, data.ref = G, list(range(len(dis))), len(dis)
    data.unit_mask = np.array([nm.split("|")[1] == DISEASE for nm in data.unit_names])
    slide_path = a.obs.groupby("sample", observed=True).agg(
        patient=("patient", "first"), path=("percent_pathology", "first"))
    pat_path = slide_path.groupby("patient", observed=True)["path"].mean()
    units = [nm.split("|")[0] for nm, m in zip(data.unit_names, data.unit_mask) if m]
    data.pathology = pat_path.loc[units].to_numpy(dtype=float) / 100.0
    info = {"niche_column": niche_col, "roles": roles.reset_index().to_dict("records"),
            "disease_niches": dis, "reference_niches": ref, "units": units,
            "pathology": data.pathology.tolist(), "type_names": data.type_names,
            "program_names": data.program_names}
    return data, info


# ----------------------------------------------------------------------------- driver
def constants() -> dict:
    return {"DISEASE_RATIO": DISEASE_RATIO, "REFERENCE_RATIO": REFERENCE_RATIO,
            "SIM_CELLS_PER_PATIENT": SIM_CELLS_PER_PATIENT, "NICHE_SHARE": NICHE_SHARE, "SIM_PATHOLOGY": SIM_PATHOLOGY,
            "condition_study": cs.constants()}


def run(name: str, data, info: dict, estimators, out_root: Path, device: str, n_epochs: int,
        truth: dict | None = None):
    import seedtopic_ccc as st

    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    seeds_md5 = hashlib.md5(json.dumps(data.seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s cells=%d edges=%d units=%d analysed=%d groups=%d types=%d "
                "seeds_md5=%s canonical=%s constants=%s", name, git_commit(), len(data.ct),
                len(data.src), data.n_units, int(data.unit_mask.sum()), data.n_groups,
                data.n_types, seeds_md5, st.CANONICAL, constants())
    frames, summ = [], {}
    for est in estimators:
        t1 = time.time()
        df, est_info = analyse(data, est, out, device, n_epochs)
        frames.append(df)
        s = {"runtime_s": round(time.time() - t1, 1), **est_info,
             **{f"{a}_n_tests_{c}": int(((df.analysis == a) & (df.component == c)).sum())
                for a, cc in ANALYSES.items() for c in cc + ("C_nc",)},
             **{f"{a}_n_calls_{c}": int(df.loc[(df.analysis == a) & (df.component == c),
                                               "call"].sum())
                for a, cc in ANALYSES.items() for c in cc + ("C_nc",)}}
        if truth is not None:
            s["evaluation"] = evaluate(df, truth)
        summ[est] = s
        logger.info("%s %s done in %.0fs: %s", name, est, time.time() - t1,
                    s.get("evaluation", {k: v for k, v in s.items() if "_n_calls_" in k}))
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    (out / "summary.json").write_text(json.dumps({
        "name": name, "estimators": summ, "info": info, "constants": constants(),
        "canonical": st.CANONICAL, "n_epochs": n_epochs, "seeds_md5": seeds_md5,
        "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "packages": {p: version(p) for p in ("numpy", "scipy", "torch", "pyro-ppl")},
        "runtime_s": round(time.time() - t0, 1)}, indent=1, default=lambda o: (
            o.tolist() if isinstance(o, np.ndarray) else int(o) if isinstance(o, np.integer)
            else float(o) if isinstance(o, np.floating) else str(o))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--real", action="store_true")
    g.add_argument("--sim", action="store_true")
    ap.add_argument("--niche", choices=NICHE_COLUMNS, default="CNiche")
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--estimators", nargs="+", default=list(cs.ESTIMATORS),
                    choices=cs.ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st
    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    if n_epochs != st.CANONICAL["n_epochs"]:
        logger.warning("n_epochs %d differs from canonical (tests only)", n_epochs)
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        sim = NicheSim(args.scenario, args.seed)
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "crop_tries": sim.crop_tries, "niche_frac": sim.niche_frac,
                "type_names": sim.ct_names, "type_pairs": sim.type_pairs,
                "comp_types": list(sim.comp_types), "raised_ligands": sim.raised_ligands.tolist(),
                "pathology": sim.pathology.tolist()}
        run(f"sim_{args.scenario}_s{args.seed}", sim, info, args.estimators, args.out_root,
            args.device, n_epochs, truth=sim.truth())
    else:
        data, info = real_data(args.niche)
        run(f"real_{TAG}_{args.niche}", data, info, args.estimators, args.out_root,
            args.device, n_epochs)


if __name__ == "__main__":
    main()
