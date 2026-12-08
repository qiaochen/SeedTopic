"""Pre-registered study: paracrine downstream receiver-response CCC with SeedTopic target topics
on crc_wtx (7 patients, whole transcriptome), validated on realistic simulation first.

WHY
  Four prior contact-contrast studies (xenium_pf, cosmx_nsclc, crc_wtx FOV differential and
  presence) passed their 1-hop simulators but returned 0 both-ends calls on real tissue.
  Three structural mismatches caused this:
    1. null_local at 28.5 um (80 um block) subtracts out paracrine/ECM signalling (50-200 um).
    2. Real senders express ligands by state/niche rather than jumping on 1-hop contact;
       receivers respond by upregulating downstream target genes rather than receptors.
    3. Additive [L_i ; R_j] edge documents required a post-hoc both-ends intersection-union
       test that killed sensitivity.
  This study uses canonical SeedTopic where it excels: denoising sparse single-cell counts
  into continuous pathway-specific downstream target-response topics, then testing whether
  paracrine ligand exposure (<= 50 um) activates those targets specifically in
  receptor-expressing receivers, replicated across independent patients.

DESIGN
  Pathways: the 18 protein-ligand CellChat pathways in crc_wtx (seeds_F1.json) that have
  NicheNet v2 targets (Prostaglandin and SerotoninDopamin are enzyme-synthesised and have 0
  protein-ligand targets).
  Target vocabulary and seeds (strictly excluding ALL 926 CellChat LR genes so ligand or
  receptor spillover cannot enter the target document):
    - Restrict candidate target genes to those detected in >= MIN_DETECT (1%) of cells globally
      (label-agnostic; prevents NB dispersion overflow).
    - Rank pathway d's candidate targets by NicheNet v2 specificity:
        spec(d, g) = W[d, g] / (mean_{d' != d} W[d', g] + 0.1 * mean_nonzero(W))
      where W[d, g] is the mean top-250 NicheNet weight across pathway d's ligands.
    - Seeds for topic d: top N_SEED_TARGETS (20) specific targets (all 18 topics present with
      20 genes each; 358 unique seed targets; max pairwise overlap = 1).
    - Document vocabulary: union of top N_VOCAB_TARGETS (50) specific targets per pathway
      (870 expressed non-LR target genes on crc_wtx).
  Estimators (identical data, covariates and tests):
    seedtopic (primary)    canonical SeedTopic (seedtopic_ccc.CANONICAL, early_stop=True iff
                           n_obs >= EARLY_STOP_MIN_CELLS = 50,000) fit on raw target counts.
                           Response score y_{j,d} = log(theta_{j,d} + eps_d), eps_d = 0.05 *
                           mean(theta[:, d]), z-scored within (patient, receiver_type).
    model_free (reference) mean per-gene z-scored log1p(CP10k) over pathway d's 20 seed target
                           genes, z-scored within (patient, receiver_type).

EXPOSURE, RECEPTOR AND INTERACTION ESTIMAND (continuous; avoids binary saturation)
  For each cell j and pathway d:
    E_{j,d}       paracrine ligand exposure: mean across neighbours i != j within R_PARA
                  (50 um) of cell i's summed log1p(CP10k) over pathway d's ligand units.
    E_ring_{j,d}  spillover-proof sensitivity exposure: same over non-touching neighbours in
                  (R_RING_MIN, R_PARA] = (15, 50] um (membrane spillover is zero at > 15 um).
    R_{j,d}       receiver receptor expression: cell j's summed log1p(CP10k) over pathway d's
                  receptor units.
    Z_j           local cell-type shares of j's <= 50 um neighbours (composition covariates).
    L_j           log1p(library_size_j).
  Within each (patient p, receiver_type r) stratum (eligible if n >= MIN_STRATUM_CELLS = 200,
  R > 0 in >= MIN_REC_FRAC = 5% of cells, sd(E) > 0, sd(R) > 0):
    Standardise E and R to mean 0, SD 1 within (p, r). Demean y, E, R, E*R, L, Z within each
    FOV x domain unit (fixed effects) and fit OLS:
      y = b_E * E + b_R * R + gamma * (E * R) + b_L * L + Z' delta + FE_{FOV x domain} + e.
    gamma_{p,r,d} is the receptor-dependent paracrine response: niche/spillover main effects
    enter b_E + Z + FE; intrinsic cell-state effects enter b_R.

PATIENT-LEVEL TEST AND NEGATIVE CONTROL
  For each (receiver_type r, pathway d) eligible in >= MIN_PATIENTS (6) patients:
    Smyth (2004) / limma empirical Bayes moderated one-sample one-sided t-test of
    mean_p(gamma_{p,r,d}) > 0 over the P independent patient estimates (borrowing prior df d0
    across the parallel tests to remove the df = 5-6 tail penalty while keeping patients as
    the independent units). Benjamini-Hochberg over all eligible (r, d) tests of an estimator;
    call at q < FDR_CALL (0.05).
  Negative control (E_perm): permute E_{j,d} across cells within each (patient, cell_type)
    stratum (destroying spatial ligand-receiver alignment while preserving the marginal
    distribution of E, R, y, Z, L and all cell-intrinsic R-y confounding) and run the exact
    same regression and moderated patient-level test; BH separately within E_perm.
  Real-data validation checks on every BH call (call_checks.csv):
    1. Non-touching ring check: refit with E_ring ((15, 50] um); holds if one-sided p < RING_P
       (0.05) with positive mean gamma.
    2. Leave-one-patient-out (LOPO): drop each patient in turn; holds if worst one-sided
       p < LOPO_P (0.05) with positive mean gamma.
    A validated finding = BH call where both ring_holds and lopo_holds are True.

SIMULATION (stage 1): ResponseSim anchored on real crc_wtx spatial coordinates and cell types
  7 patients x 15,000 cells per patient crop = 105,000 cells (18 pathways, 20 seed targets per
  pathway, 500 non-LR target genes total). Constitutive cell-type-specific ligand and receptor
  baselines (realistic; no 1-hop L+R jumps), log-normal patient effects, Gamma library sizes.
  Scenarios (6 scenarios x 5 fresh SEEDS 110-114; SMOKE_SEED 94, separate root):
    null             no downstream signalling
    niche_field      smooth spatial field boosting BOTH sender ligands and receiver targets
    intrinsic_state  cell-intrinsic latent state boosting BOTH receiver receptors and targets
    spillover        15% transcript spillover between touching (< 15 um) cells (targets + LR)
    signal_med       3 planted (receiver_type, pathway) pairs with paracrine E*R target boost
                     (effect = 0.6)
    signal_strong    same 3 planted pairs with stronger paracrine E*R boost (effect = 1.2)
  CRITERIA (per estimator, stage 1):
    V1 calibration  in null, niche_field, intrinsic_state, spillover: <= 1 of 5 seeds with any
                    BH call; in signal_med and signal_strong: mean FDP <= FDP_BAR (0.10).
    V2 power        in signal_med: mean share of the 3 planted pairs called >= MIN_POWER (0.50).
    V3 neg control  in every scenario: E_perm has <= 1 of 5 seeds with any BH call.
  Usable on real data: V1-V3 all pass. Futility stop (--futility) after every finished run.

DECISION RULE (fixed before any real score is computed)
  Stage 1 fails for every estimator: stop and revise before any real run.
  Stage 2 (real crc_wtx, passing estimators only): report all calls, ring check, LOPO check,
  and E_perm calls. Validated findings (BH call + ring_holds + lopo_holds) are patient-
  replicated paracrine CCC findings.

REVISION LOG
  2026-12-08 smoke (seed 94, 30 epochs, job 6016607, git c901136): plumbing OK (105,000 cells,
    500 genes, 18 pathways, ~55s per seedtopic fit). signal_med: seedtopic 3/3 true called
    (power 1.0, FDP 0.0, perm 0), model_free 2/3 (power 0.667, FDP 0.0, perm 0). spillover:
    0 calls and 0 perm calls for both estimators.
  2026-12-08 stage 1 FUTILITY STOP at 24 of 30 runs (jobs 6016608-12, git c901136; backed up
    to _backups/crc_response_topic_stage1_partial_24runs/; stage 2 job 6016613 cancelled).
    Calibration V1 and V3 passed cleanly (seedtopic: 0 false calls in null 5/5, niche_field
    3/3, intrinsic_state 4/4, spillover 3/3, signal_med 4/4; signal_strong FDP 0.050, power
    12/15 = 0.800 vs model_free 9/15 = 0.600; 0 perm_calls across all 24 runs). Failed
    criterion: V2_power on signal_med — seedtopic 0.250 over 4 seeds (max reachable 0.400 <
    0.50), model_free 0.333 (max reachable 0.467 < 0.50). Root cause: df = 5-6 t-test tail
    penalty across 160 tests (10/12 planted pairs were positive in 100% of patients with
    t = 4.2-9.4, e.g. t = 6.36 -> q = 0.057, t = 6.46 -> q = 0.052; seedtopic mean_gamma
    exceeded model_free on 12/12 planted pairs). Stage 2 not launched.
  2026-12-08 revision 1: replaced unmoderated df=5-6 patient t-test with Smyth (2004) / limma
    empirical Bayes moderated patient t-test (keeping patients as the independent units) and
    fixed E_perm to permute within (patient, cell_type) (within-FOV permutation kept FOV-mean
    E*R intact on strong planted signals). Fresh SEEDS 120-124. Stage 1 launched.
  2026-12-08 rev 1 stage 1 PASSED for both seedtopic and model_free (30 of 30 runs, jobs
    6017008-12, git 60f0e6e): seedtopic V2_power 0.867 on signal_med (FDP 0.000), signal_strong
    FDP 0.000, null 1/5, niche_field 0/5, intrinsic_state 0/5, spillover 0/5, perm <= 1/5
    everywhere. model_free V2_power 0.933 (FDP 0.000), signal_strong FDP 0.050, spillover 1/5,
    other nulls 0/5, perm <= 1/5 everywhere.
  2026-12-08 rev 1 stage 2 (job 6017013, git 60f0e6e, real crc_wtx 554,633 cells, 7 patients,
    259 eligible tests; seedtopic early stop at 146/800 epochs, 970 s; model_free 26 s):
    0 BH calls in real, ring (15-50 um), and perm for BOTH seedtopic and model_free.
    seedtopic real t quantiles (10/50/90/99%): -1.91 / -0.37 / 1.11 / 2.12 (min p 0.011,
    min q 0.999; perm min p 0.0088). model_free real t quantiles: -1.29 / 0.28 / 1.63 / 2.66
    (min p 0.0015, min q 0.384; ring min q 0.208; top pair DC MHC-I 7/7 pos, mean_gamma 0.021).
    Real E*R effect sizes (~0.01-0.02 SD) are ~10x smaller than simulated signal_med (~0.17-0.27).
    Validated findings: 0.

Outputs: results_crc_response_topic/{sim_<scenario>_s<seed>,real_crc_wtx_response}/
         {tests.csv.gz, patient_gammas.csv.gz, summary.json[, call_checks.csv]};
         summary/{STAGE1.md, STAGE2.md, stage1_runs.csv, stage1_verdicts.json}

Usage:
  python experiments/cellpair/crc_response_topic_study.py --sim --scenario null --seed 110
  python experiments/cellpair/crc_response_topic_study.py --futility
  python experiments/cellpair/crc_response_topic_study.py --summarize 1
  python experiments/cellpair/crc_response_topic_study.py --real
  python experiments/cellpair/crc_response_topic_study.py --summarize 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import polygamma
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import condition_study as cs  # noqa: E402
import crc_fov_study as cf  # noqa: E402
import seedtopic_ccc as st  # noqa: E402

OUT = HERE / "results_crc_response_topic"
TAG = "crc_wtx"
REAL_NAME = f"real_{TAG}_response"
NICHENET_PATH = HERE / "resources" / "nichenet" / "nichenet_v2_top250_targets.csv.gz"

SEEDS = (120, 121, 122, 123, 124)
SMOKE_SEED = 94
ESTIMATORS = ("seedtopic", "model_free")
SCENARIOS = ("null", "niche_field", "intrinsic_state", "spillover", "signal_med", "signal_strong")
NULL_SCENARIOS = ("null", "niche_field", "intrinsic_state", "spillover")
SIGNAL_SCENARIOS = ("signal_med", "signal_strong")
POWER_SCENARIO = "signal_med"

MIN_DETECT = 0.01
N_SEED_TARGETS = 20
N_VOCAB_TARGETS = 50
R_PARA = 50.0
R_RING_MIN = 15.0
MIN_STRATUM_CELLS = 200
MIN_REC_FRAC = 0.05
MIN_PATIENTS = 6
FDR_CALL = 0.05
FDP_BAR = 0.10
MIN_POWER = 0.50
MAX_SEEDS_FALSE = 1
MAX_SEEDS_NC = 1
RING_P = 0.05
LOPO_P = 0.05
EPS_FRAC = 0.05
EARLY_STOP_MIN_CELLS = 50_000
PERM_SEED = 20261208

# Simulation constants
SIM_N_PATIENTS = 7
SIM_CELLS_PER_PATIENT = 15_000
SIM_N_PATHWAYS = 18
SIM_N_GENES = 500
SIM_N_PLANTED = 3
SIM_LIB_MEAN = 400.0
SIM_SIGNAL_MED = 0.6
SIM_SIGNAL_STRONG = 1.2
SIM_SPILL_FRAC = 0.15

logger = logging.getLogger("crc_response_topic_study")


def constants() -> dict:
    return {
        "SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "ESTIMATORS": ESTIMATORS,
        "SCENARIOS": SCENARIOS, "POWER_SCENARIO": POWER_SCENARIO,
        "MIN_DETECT": MIN_DETECT, "N_SEED_TARGETS": N_SEED_TARGETS,
        "N_VOCAB_TARGETS": N_VOCAB_TARGETS, "R_PARA": R_PARA, "R_RING_MIN": R_RING_MIN,
        "MIN_STRATUM_CELLS": MIN_STRATUM_CELLS, "MIN_REC_FRAC": MIN_REC_FRAC,
        "MIN_PATIENTS": MIN_PATIENTS, "FDR_CALL": FDR_CALL, "FDP_BAR": FDP_BAR,
        "MIN_POWER": MIN_POWER, "MAX_SEEDS_FALSE": MAX_SEEDS_FALSE,
        "MAX_SEEDS_NC": MAX_SEEDS_NC, "RING_P": RING_P, "LOPO_P": LOPO_P,
        "EPS_FRAC": EPS_FRAC, "EARLY_STOP_MIN_CELLS": EARLY_STOP_MIN_CELLS,
        "SIM_N_PATIENTS": SIM_N_PATIENTS, "SIM_CELLS_PER_PATIENT": SIM_CELLS_PER_PATIENT,
        "SIM_N_PATHWAYS": SIM_N_PATHWAYS, "SIM_N_GENES": SIM_N_GENES,
        "SIM_N_PLANTED": SIM_N_PLANTED, "SIM_SIGNAL_MED": SIM_SIGNAL_MED,
        "SIM_SIGNAL_STRONG": SIM_SIGNAL_STRONG, "SIM_SPILL_FRAC": SIM_SPILL_FRAC,
    }


def check_target_seeds(seeds: dict, feats: list[str], min_genes: int = 3) -> list[str]:
    """Fail loudly on missing seed genes, bad topic_index, or topic collapse (< min_genes)."""
    pos = set(feats)
    missing = {n: [f for f in r["features"] if f not in pos] for n, r in seeds.items()}
    missing = {n: m for n, m in missing.items() if m}
    if missing:
        raise ValueError(f"seed target genes missing from vocabulary: {missing}")
    idx = sorted(r["topic_index"] for r in seeds.values())
    if idx != list(range(len(seeds))):
        raise ValueError(f"topic_index values must be 0..{len(seeds) - 1}, got {idx}")
    bad = [(n, len(r["features"])) for n, r in seeds.items() if len(r["features"]) < min_genes]
    if bad:
        raise ValueError(f"Topic collapse (<{min_genes} target genes): {bad}")
    names = [None] * len(seeds)
    for n, r in seeds.items():
        names[r["topic_index"]] = n
    return names


# ----------------------------------------------------------------------------- target seeds
def build_nichenet_target_seeds(
    lr_seeds: dict,
    var_names: np.ndarray,
    det_rate: np.ndarray,
    lr_genes: set[str],
    nn_path: Path = NICHENET_PATH,
    min_detect: float = MIN_DETECT,
    n_seed: int = N_SEED_TARGETS,
    n_vocab: int = N_VOCAB_TARGETS,
) -> tuple[dict, list[str], dict]:
    """Build pathway-specific NicheNet v2 downstream target seeds (strictly non-LR, expressed).

    Returns (target_seeds_dict, vocab_genes, stats).
    """
    ok_genes = {str(g) for g, d in zip(var_names, det_rate) if d >= min_detect and str(g) not in lr_genes}
    nn = pd.read_csv(nn_path)
    nn_f = nn[nn["target"].isin(ok_genes)]

    pws, mat, pw_lig_feats, pw_rec_feats = [], {}, {}, {}
    for pw, info in sorted(lr_seeds.items(), key=lambda kv: kv[1]["topic_index"]):
        ligs = sorted({g for f in info["features"] if f.startswith("L:") for g in f[2:].split("_")})
        sub = nn_f[nn_f["ligand"].isin(ligs)]
        if sub["ligand"].nunique() == 0:
            continue
        pws.append(pw)
        mat[pw] = sub.groupby("target")["weight"].sum() / sub["ligand"].nunique()
        pw_lig_feats[pw] = [f[2:] for f in info["features"] if f.startswith("L:")]
        pw_rec_feats[pw] = [f[2:] for f in info["features"] if f.startswith("R:")]

    W = pd.DataFrame(mat).fillna(0.0)
    nz = W.values[W.values > 0]
    med_nz = float(nz.mean()) if len(nz) else 1e-6

    target_seeds = {}
    vocab_set = set()
    for idx, pw in enumerate(pws):
        other = W.drop(columns=[pw]).mean(axis=1)
        spec = W[pw] / (other + 0.1 * med_nz)
        ranked = spec[W[pw] > 0].sort_values(ascending=False).index.tolist()
        if len(ranked) < 3:
            raise ValueError(f"Topic collapse: pathway {pw} has only {len(ranked)} target seeds (<3)")
        top_seed = ranked[:n_seed]
        target_seeds[pw] = {
            "topic_index": idx,
            "seed_genes": top_seed,
            "features": top_seed,
            "ligand_units": pw_lig_feats[pw],
            "receptor_units": pw_rec_feats[pw],
        }
        vocab_set.update(ranked[:n_vocab])

    vocab_genes = sorted(vocab_set)
    # Verify no LR gene leaked and no topic collapse
    leaked = set(vocab_genes) & lr_genes
    if leaked:
        raise AssertionError(f"LR genes leaked into target vocab: {sorted(leaked)[:5]}")
    check_target_seeds(target_seeds, vocab_genes)
    ov = [len(set(target_seeds[pws[i]]["features"]) & set(target_seeds[pws[j]]["features"]))
          for i in range(len(pws)) for j in range(i + 1, len(pws))]
    stats = {
        "n_pathways": len(pws), "n_vocab_genes": len(vocab_genes),
        "n_unique_seed_genes": len(set().union(*(v["features"] for v in target_seeds.values()))),
        "max_pairwise_seed_overlap": max(ov) if ov else 0,
    }
    return target_seeds, vocab_genes, stats


# ----------------------------------------------------------------------------- spatial exposure
def build_paracrine_graphs(
    coords: np.ndarray,
    sample: np.ndarray,
    r_max: float = R_PARA,
    r_ring_min: float = R_RING_MIN,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Row-normalised sparse neighbour matrices within each sample:
      W_para: 0 < dist <= r_max
      W_ring: r_ring_min < dist <= r_max (non-touching paracrine ring)
    """
    N = len(coords)
    rows_p, cols_p = [], []
    rows_r, cols_r = [], []
    for s in np.unique(sample):
        idx = np.flatnonzero(sample == s)
        xy = np.asarray(coords[idx], dtype=np.float64)
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=r_max, output_type="ndarray")
        if len(pairs) == 0:
            continue
        i, j = pairs[:, 0], pairs[:, 1]
        d = np.linalg.norm(xy[i] - xy[j], axis=1)
        gi, gj = idx[i], idx[j]
        rows_p.append(np.concatenate([gi, gj]))
        cols_p.append(np.concatenate([gj, gi]))
        mr = d > r_ring_min
        if mr.any():
            gi_r, gj_r = gi[mr], gj[mr]
            rows_r.append(np.concatenate([gi_r, gj_r]))
            cols_r.append(np.concatenate([gj_r, gi_r]))

    def _row_norm(rows_list, cols_list):
        if not rows_list:
            return sparse.csr_matrix((N, N), dtype=np.float32)
        r = np.concatenate(rows_list)
        c = np.concatenate(cols_list)
        M = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(N, N))
        deg = np.asarray(M.sum(1)).ravel()
        inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
        return sparse.diags(inv) @ M

    return _row_norm(rows_p, cols_p), _row_norm(rows_r, cols_r)


def compute_pathway_lr_matrices(
    L_counts,
    R_counts,
    lib: np.ndarray,
    pw_lig_cols: list[np.ndarray],
    pw_rec_cols: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell [N, D] log1p(CP10k) summed pathway ligand and receptor expression."""
    N, D = len(lib), len(pw_lig_cols)
    scale = (cs.LIB_SCALE / np.maximum(np.asarray(lib, dtype=np.float64), 1.0)).astype(np.float32)
    L_csc = sparse.csc_matrix(L_counts, dtype=np.float32)
    R_csc = sparse.csc_matrix(R_counts, dtype=np.float32)
    L_pw = np.zeros((N, D), dtype=np.float32)
    R_pw = np.zeros((N, D), dtype=np.float32)
    for d in range(D):
        if len(pw_lig_cols[d]):
            s = np.asarray(L_csc[:, pw_lig_cols[d]].sum(1)).ravel()
            L_pw[:, d] = np.log1p(s * scale)
        if len(pw_rec_cols[d]):
            s = np.asarray(R_csc[:, pw_rec_cols[d]].sum(1)).ravel()
            R_pw[:, d] = np.log1p(s * scale)
    return L_pw, R_pw


# ----------------------------------------------------------------------------- estimators
def fit_seedtopic_targets(
    Y_targets: sparse.csr_matrix,
    vocab_genes: list[str],
    target_seeds: dict,
    out_dir: Path,
    device: str,
    n_epochs: int,
) -> tuple[np.ndarray, dict]:
    """Fit canonical SeedTopic on cell x target-gene raw counts. Returns [N, D] theta."""
    import anndata as ad
    import torch
    from seededntm.experiment import preprocess_ST

    names = check_target_seeds(target_seeds, vocab_genes)
    K = len(names)
    N = Y_targets.shape[0]
    compute_representation, trainer = st._canonical_modules()

    Ys = sparse.csr_matrix(Y_targets, dtype=np.float32)
    if Ys.nnz and (not np.allclose(Ys.data[:10000], np.round(Ys.data[:10000])) or (Ys.data < 0).any()):
        raise ValueError("target documents must be non-negative integer counts")

    # Handle all-zero target cells safely: train on non-zero rows, assign uniform/0 to empty rows
    row_sum = np.asarray(Ys.sum(1)).ravel()
    nz = row_sum > 0
    if not nz.all():
        logger.info("Zero-count target cells: %d of %d (excluded from fit, scored 0)", int((~nz).sum()), N)
    Y_fit = Ys[nz]
    n_fit = Y_fit.shape[0]
    early_stop = n_fit >= EARLY_STOP_MIN_CELLS

    rep = compute_representation(Y_fit, np.asarray(vocab_genes), target_seeds,
                                 st.CANONICAL["representation"], K)
    prior = st.topic_prior(Y_fit, vocab_genes, target_seeds)
    alpha = st.per_document_alpha(prior)

    adata = ad.AnnData(X=Y_fit)
    adata.var_names = list(vocab_genes)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(target_seeds, fh)
        seeds_tmp = fh.name
    try:
        exp_data = preprocess_ST(
            adata=adata, n_topics=K, input_rep=rep,
            out_counts=Y_fit.toarray().astype(np.float32),
            out_normal=None, condition_feat_path=seeds_tmp,
            topic_prior=prior.astype(np.float32),
        )
    finally:
        Path(seeds_tmp).unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    df = trainer.run_perspot_dirichlet(
        exp_data, K, str(out_dir), alpha, torch.device(device),
        early_stop=early_stop, n_epochs=n_epochs,
        batch_size=st.CANONICAL["batch_size"], seed=st.CANONICAL["seed"],
    )
    theta_fit = df.to_numpy(dtype=np.float32)
    if theta_fit.shape != (n_fit, K):
        raise RuntimeError(f"unexpected theta shape {theta_fit.shape} vs {(n_fit, K)}")
    theta = np.zeros((N, K), dtype=np.float32)
    theta[nz] = theta_fit
    # Log-transform with pathway-level epsilon (as in condition_study)
    eps = EPS_FRAC * np.maximum(theta_fit.mean(0), 1e-6)
    score = np.log(theta + eps[None, :]).astype(np.float32)
    return score, {"n_fit": int(n_fit), "n_zero": int((~nz).sum()), "early_stop": bool(early_stop)}


def score_model_free_targets(
    Y_targets: sparse.csr_matrix,
    lib: np.ndarray,
    vocab_genes: list[str],
    target_seeds: dict,
) -> np.ndarray:
    """Mean per-gene z-scored log1p(CP10k) over each pathway's seed target genes [N, D]."""
    g2i = {g: i for i, g in enumerate(vocab_genes)}
    names = check_target_seeds(target_seeds, vocab_genes)
    D = len(names)
    scale = (cs.LIB_SCALE / np.maximum(np.asarray(lib, dtype=np.float64), 1.0)).astype(np.float32)
    X = sparse.diags(scale) @ sparse.csr_matrix(Y_targets, dtype=np.float32)
    X.data = np.log1p(X.data)
    X = sparse.csc_matrix(X)
    mu = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    sd = np.sqrt(np.maximum(sq - mu ** 2, 1e-12))

    out = np.zeros((X.shape[0], D), dtype=np.float32)
    for pw, info in target_seeds.items():
        d = info["topic_index"]
        cols = np.array([g2i[g] for g in info["features"]], dtype=np.int64)
        w = (1.0 / (sd[cols] * len(cols))).astype(np.float32)
        out[:, d] = np.asarray(X[:, cols] @ w).ravel() - float((mu[cols] * w).sum())
    return out


# ----------------------------------------------------------------------------- OLS & patient test
def demean_by_group(M: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """Subtract group means from each column of M [n, p] (fixed effects via Frisch-Waugh)."""
    _, inv = np.unique(grp, return_inverse=True)
    G = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=G).astype(np.float64)
    out = np.empty_like(M, dtype=np.float64)
    for j in range(M.shape[1]):
        sums = np.bincount(inv, weights=M[:, j], minlength=G)
        out[:, j] = M[:, j] - (sums / np.maximum(cnt, 1.0))[inv]
    return out


def ols_interaction_gamma(
    y: np.ndarray,
    E: np.ndarray,
    R: np.ndarray,
    covs: np.ndarray,
    fe_grp: np.ndarray,
) -> float:
    """Fit y ~ E + R + E*R + covs + FE_{fe_grp} and return gamma (coef on E*R).
    E, R, y are z-scored inside this stratum before demeaning. Returns NaN if degenerate.
    """
    sd_E, sd_R, sd_y = float(np.std(E)), float(np.std(R)), float(np.std(y))
    if sd_E <= 1e-12 or sd_R <= 1e-12 or sd_y <= 1e-12:
        return np.nan
    ez = (E - np.mean(E)) / sd_E
    rz = (R - np.mean(R)) / sd_R
    yz = (y - np.mean(y)) / sd_y
    inter = ez * rz
    X = np.column_stack([inter, ez, rz, covs]) if covs.shape[1] else np.column_stack([inter, ez, rz])
    M = demean_by_group(np.column_stack([yz, X]), fe_grp)
    yd, Xd = M[:, 0], M[:, 1:]
    # Drop zero-variance columns (except col 0 = interaction)
    if np.dot(Xd[:, 0], Xd[:, 0]) <= 1e-12:
        return np.nan
    keep = np.ones(Xd.shape[1], dtype=bool)
    if Xd.shape[1] > 1:
        keep[1:] = (Xd[:, 1:] ** 2).sum(0) > 1e-12
    Xk = Xd[:, keep]
    try:
        beta, *_ = np.linalg.lstsq(Xk, yd, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan
    g = float(beta[0])
    return g if np.isfinite(g) else np.nan


def patient_t_test(gammas: np.ndarray, min_patients: int = MIN_PATIENTS) -> dict:
    """One-sample one-sided t-test of mean(gammas) > 0 across independent patients."""
    g = gammas[np.isfinite(gammas)]
    n = len(g)
    if n < min_patients or n < 2:
        return {"n_patients": n, "n_pos": int((g > 0).sum()), "mean": np.nan, "sd": np.nan,
                "t": np.nan, "p": np.nan, "tested": False}
    mean = float(np.mean(g))
    sd = float(np.std(g, ddof=1))
    if sd <= 1e-12:
        return {"n_patients": n, "n_pos": int((g > 0).sum()), "mean": mean, "sd": sd,
                "t": np.nan, "p": np.nan, "tested": False}
    t_val = mean / (sd / np.sqrt(n))
    p_val = float(t_dist.sf(t_val, df=n - 1))
    return {"n_patients": n, "n_pos": int((g > 0).sum()), "mean": mean, "sd": sd,
            "t": float(t_val), "p": p_val, "tested": True}


def eb_moderated_patient_t(
    means: np.ndarray,
    sds: np.ndarray,
    ns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Smyth (2004) / limma empirical Bayes variance moderation across parallel patient tests.
    Returns (t_mod, p_mod_one_sided, prior_df_d0). Falls back to unmoderated t if < 5 tests.
    """
    df = np.asarray(ns, dtype=np.float64) - 1.0
    s2 = np.maximum(np.asarray(sds, dtype=np.float64) ** 2, 1e-12)
    m = np.asarray(means, dtype=np.float64)
    if len(m) < 5:
        t_raw = m / np.sqrt(s2 / ns)
        return t_raw, t_dist.sf(t_raw, df=df), 0.0
    e = np.log(s2) - polygamma(0, df / 2.0) + np.log(df / 2.0)
    emean = float(np.mean(e))
    evar = float(np.var(e, ddof=1) - np.mean(polygamma(1, df / 2.0)))
    if evar <= 1e-6:
        d0 = 1e4
    else:
        lo, hi = 1e-3, 1e4
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(polygamma(1, mid / 2.0)) > evar:
                lo = mid
            else:
                hi = mid
        d0 = 0.5 * (lo + hi)
    s02 = float(np.exp(emean + polygamma(0, d0 / 2.0) - np.log(d0 / 2.0)))
    s2_post = (d0 * s02 + df * s2) / (d0 + df)
    t_mod = m / np.sqrt(s2_post / ns)
    p_mod = t_dist.sf(t_mod, df=d0 + df)
    return t_mod, p_mod, float(d0)


def permute_within_group(E: np.ndarray, grp: np.ndarray, seed: int) -> np.ndarray:
    """Permute rows of E [N, D] independently within each group label (same perm across cols)."""
    rng = np.random.default_rng(seed)
    out = E.copy()
    order = np.argsort(grp, kind="stable")
    g_sorted = grp[order]
    bounds = np.flatnonzero(np.diff(g_sorted)) + 1
    for idx in np.split(order, bounds):
        if len(idx) > 1:
            out[idx] = E[idx[rng.permutation(len(idx))]]
    return out


def run_response_tests(
    Y_score: np.ndarray,
    E_mat: np.ndarray,
    R_mat: np.ndarray,
    ct: np.ndarray,
    patient: np.ndarray,
    fe_unit: np.ndarray,
    covs: np.ndarray,
    type_names: list[str],
    program_names: list[str],
    estimator: str,
    arm: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate gamma_{p,r,d} per (patient, receiver_type, pathway) and test across patients."""
    pats = np.unique(patient)
    S, D = len(type_names), len(program_names)
    P = len(pats)

    gamma_rows = []
    # Pre-slice cell indices by (patient, cell_type) once
    strata = {}
    for pi, p in enumerate(pats):
        mp = (patient == p)
        for r in range(S):
            idx = np.flatnonzero(mp & (ct == r))
            if len(idx) >= MIN_STRATUM_CELLS:
                strata[(pi, r)] = idx

    G_arr = np.full((P, S, D), np.nan, dtype=np.float64)
    for (pi, r), idx in strata.items():
        fe_sub = fe_unit[idx]
        cov_sub = covs[idx]
        for d in range(D):
            rv = R_mat[idx, d]
            if float((rv > 0).mean()) < MIN_REC_FRAC:
                continue
            g = ols_interaction_gamma(Y_score[idx, d], E_mat[idx, d], rv, cov_sub, fe_sub)
            if np.isfinite(g):
                G_arr[pi, r, d] = g
                gamma_rows.append({
                    "estimator": estimator, "arm": arm, "patient": str(pats[pi]),
                    "r": r, "receiver": type_names[r], "d": d, "program": program_names[d],
                    "n_cells": int(len(idx)), "rec_frac": float((rv > 0).mean()), "gamma": g,
                })

    test_rows = []
    for r in range(S):
        for d in range(D):
            res = patient_t_test(G_arr[:, r, d], min_patients=MIN_PATIENTS)
            if res["tested"]:
                test_rows.append({
                    "estimator": estimator, "arm": arm, "r": r, "receiver": type_names[r],
                    "d": d, "program": program_names[d],
                    "n_patients": res["n_patients"], "n_pos": res["n_pos"],
                    "mean_gamma": res["mean"], "sd_gamma": res["sd"],
                    "t": res["t"], "p": res["p"],
                })

    tests = pd.DataFrame(test_rows)
    if len(tests):
        t_mod, p_mod, d0 = eb_moderated_patient_t(
            tests["mean_gamma"].to_numpy(),
            tests["sd_gamma"].to_numpy(),
            tests["n_patients"].to_numpy(),
        )
        tests["t_raw"] = tests["t"]
        tests["p_raw"] = tests["p"]
        tests["t"] = t_mod
        tests["p"] = p_mod
        tests["prior_df"] = d0
        tests["q"] = cs.bh(tests["p"].to_numpy())
        tests["call"] = tests["q"] < FDR_CALL
    else:
        tests = pd.DataFrame(columns=["estimator", "arm", "r", "receiver", "d", "program",
                                      "n_patients", "n_pos", "mean_gamma", "sd_gamma",
                                      "t_raw", "p_raw", "t", "p", "prior_df", "q", "call"])
    gammas = pd.DataFrame(gamma_rows)
    return tests, gammas


def real_call_checks(
    calls: pd.DataFrame,
    gammas_real: pd.DataFrame,
    gammas_ring: pd.DataFrame,
) -> pd.DataFrame:
    """LOPO and non-touching ring (15-50 um) checks for every BH call."""
    if calls.empty:
        return pd.DataFrame(columns=["estimator", "receiver", "program", "mean_gamma", "t", "q",
                                     "ring_mean", "ring_t", "ring_p", "ring_holds",
                                     "lopo_worst_p", "lopo_holds", "finding", "per_patient"])
    rows = []
    for _, c in calls.iterrows():
        est, r, d = c["estimator"], int(c["r"]), int(c["d"])
        sub = gammas_real[(gammas_real.estimator == est) & (gammas_real.r == r) & (gammas_real.d == d)]
        gvals = sub["gamma"].to_numpy(dtype=np.float64)
        pats = sub["patient"].to_numpy()
        worst_p, lopo_ok = 0.0, True
        for i in range(len(gvals)):
            res = patient_t_test(np.delete(gvals, i), min_patients=2)
            p_i = res["p"] if res["tested"] and res["mean"] > 0 else 1.0
            worst_p = max(worst_p, p_i)
            lopo_ok &= (p_i < LOPO_P)

        sub_r = gammas_ring[(gammas_ring.estimator == est) & (gammas_ring.r == r) & (gammas_ring.d == d)]
        rr = patient_t_test(sub_r["gamma"].to_numpy(dtype=np.float64), min_patients=MIN_PATIENTS)
        ring_ok = bool(rr["tested"] and rr["mean"] > 0 and rr["p"] < RING_P)
        per = "; ".join(f"{p}:{g:.3g}" for p, g in zip(pats, gvals))
        rows.append({
            "estimator": est, "receiver": c["receiver"], "program": c["program"],
            "n_patients": int(c["n_patients"]), "n_pos": int(c["n_pos"]),
            "mean_gamma": float(c["mean_gamma"]), "t": float(c["t"]), "q": float(c["q"]),
            "ring_mean": rr["mean"], "ring_t": rr["t"], "ring_p": rr["p"], "ring_holds": ring_ok,
            "lopo_worst_p": float(worst_p), "lopo_holds": bool(lopo_ok),
            "finding": bool(ring_ok and lopo_ok), "per_patient": per,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- real data loader
def load_real_data() -> tuple[SimpleNamespace, dict]:
    import anndata as ad

    prov = json.loads((cs.RES / "edges" / TAG / "provenance.json").read_text())
    lr_seeds = json.loads((cs.RES / "edges" / TAG / "seeds_F1.json").read_text())
    z = np.load(cs.RES / "edges" / TAG / "edges.npz", allow_pickle=False)
    a = ad.read_h5ad(prov["input_path"])
    if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
        raise ValueError("cells.h5ad and edges.npz cell order differ")

    X = sparse.csr_matrix(a.X, dtype=np.float32)
    if not np.allclose(X.data[:10000], np.round(X.data[:10000])):
        raise ValueError("cells.h5ad X is not raw counts")
    lib = np.asarray(X.sum(1)).ravel()
    det = np.asarray((X > 0).mean(0)).ravel()
    var = np.asarray(a.var_names, dtype=str)
    lr_genes = {g for u in list(z["ligand_units"]) + list(z["receptor_units"]) for g in str(u).split("_")}

    target_seeds, vocab_genes, seed_stats = build_nichenet_target_seeds(lr_seeds, var, det, lr_genes)
    g2i = {g: i for i, g in enumerate(var)}
    v_cols = np.array([g2i[g] for g in vocab_genes], dtype=np.int64)
    Y_targets = sparse.csr_matrix(X[:, v_cols], dtype=np.float32)
    del X

    obs = a.obs
    coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
    sample = obs["sample"].astype(str).to_numpy()
    patient = obs["patient"].astype(str).to_numpy()
    niche = obs["niche"].astype(str).to_numpy()
    fov = obs["fov"].astype(str).to_numpy()
    fe_key = np.char.add(np.char.add(patient, "#"), np.char.add(np.char.add(fov, "#"), niche))
    _, fe_unit = np.unique(fe_key, return_inverse=True)

    type_names = [str(x) for x in z["celltype_names"]]
    ct = z["celltype"].astype(np.int64)

    lig_map = {str(u): i for i, u in enumerate(z["ligand_units"])}
    rec_map = {str(u): i for i, u in enumerate(z["receptor_units"])}
    program_names = check_target_seeds(target_seeds, vocab_genes)
    pw_lig_cols = [np.array([lig_map[u] for u in target_seeds[pw]["ligand_units"] if u in lig_map], dtype=np.int64)
                   for pw in program_names]
    pw_rec_cols = [np.array([rec_map[u] for u in target_seeds[pw]["receptor_units"] if u in rec_map], dtype=np.int64)
                   for pw in program_names]

    L_pw, R_pw = compute_pathway_lr_matrices(z["L"], z["R"], lib, pw_lig_cols, pw_rec_cols)
    W_para, W_ring = build_paracrine_graphs(coords, sample, R_PARA, R_RING_MIN)
    E_para = (W_para @ L_pw).astype(np.float32)
    E_ring = (W_ring @ L_pw).astype(np.float32)

    # Local cell-type composition covariates (N, S-1) + log1p(lib)
    S = len(type_names)
    ct_oh = sparse.csr_matrix((np.ones(len(ct), dtype=np.float32), (np.arange(len(ct)), ct)), shape=(len(ct), S))
    Z_comp = (W_para @ ct_oh).toarray()[:, :-1]
    covs = np.column_stack([np.log1p(lib).astype(np.float32), Z_comp])

    data = SimpleNamespace(
        Y_targets=Y_targets, lib=lib, vocab_genes=vocab_genes, target_seeds=target_seeds,
        E_para=E_para, E_ring=E_ring, R_pw=R_pw, ct=ct, patient=patient, fe_unit=fe_unit,
        covs=covs, type_names=type_names, program_names=program_names, is_real=True,
        input_path=prov["input_path"],
    )
    info = {
        "dataset": TAG, "n_cells": int(len(ct)), "n_patients": int(len(np.unique(patient))),
        "patients": sorted(set(patient.tolist())), "type_names": type_names,
        "program_names": program_names, "seed_stats": seed_stats,
    }
    return data, info


# ----------------------------------------------------------------------------- realistic simulation
def make_sim_data(scenario: str, seed: int, cells_per_patient: int = SIM_CELLS_PER_PATIENT) -> tuple[SimpleNamespace, dict]:
    """Realistic paracrine receiver-response simulator anchored on real crc_wtx spatial layout."""
    import anndata as ad

    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    prov = json.loads((cs.RES / "edges" / TAG / "provenance.json").read_text())
    a = ad.read_h5ad(prov["input_path"], backed="r")
    obs = a.obs
    coords_all = np.asarray(a.obsm["spatial"], dtype=np.float64)
    ct_all_str = obs["cell_type"].astype(str).to_numpy()
    pat_all = obs["patient"].astype(str).to_numpy()
    fov_all = obs["fov"].astype(str).to_numpy()
    niche_all = obs["niche"].astype(str).to_numpy()

    type_names = sorted(np.unique(ct_all_str).tolist())
    t2i = {t: i for i, t in enumerate(type_names)}
    ct_all = np.array([t2i[t] for t in ct_all_str], dtype=np.int64)
    S = len(type_names)
    D = SIM_N_PATHWAYS
    G = SIM_N_GENES
    rng = np.random.default_rng([seed, 2026])

    # Crop one contiguous spatial region per real patient (7 patients)
    pats_uniq = sorted(np.unique(pat_all).tolist())[:SIM_N_PATIENTS]
    idx_parts = []
    for p in pats_uniq:
        p_idx = np.flatnonzero(pat_all == p)
        xy = coords_all[p_idx]
        tree = cKDTree(xy)
        k = min(cells_per_patient, len(p_idx))
        center = xy[rng.integers(len(p_idx))]
        sub = tree.query(center, k=k)[1]
        idx_parts.append(p_idx[sub])
    keep = np.concatenate(idx_parts)
    coords = coords_all[keep]
    ct = ct_all[keep]
    patient = pat_all[keep]
    fe_key = np.char.add(np.char.add(patient, "#"), np.char.add(np.char.add(fov_all[keep], "#"), niche_all[keep]))
    _, fe_unit = np.unique(fe_key, return_inverse=True)
    N = len(keep)

    # Disjoint 20 target seed genes per pathway (360 seed genes + 140 background genes = 500)
    vocab_genes = [f"T{g:03d}" for g in range(G)]
    program_names = [f"PW{d:02d}" for d in range(D)]
    target_seeds = {}
    for d in range(D):
        sg = vocab_genes[d * N_SEED_TARGETS:(d + 1) * N_SEED_TARGETS]
        target_seeds[program_names[d]] = {"topic_index": d, "seed_genes": sg, "features": sg}

    # Build paracrine graphs
    W_para, W_ring = build_paracrine_graphs(coords, patient, R_PARA, R_RING_MIN)

    # Constitutive cell-type-specific ligand & receptor rates (log-normal patient shifts)
    base_L = rng.gamma(0.5, 2.0, size=(S, D)).astype(np.float32)
    base_R = rng.gamma(0.5, 2.0, size=(S, D)).astype(np.float32)
    base_T = rng.gamma(1.0, 1.0, size=(S, G)).astype(np.float32)

    # Choose 3 abundant receiver cell types (>= 400 cells in >= 6 patients) for planted signals
    abundant = [r for r in range(S)
                if sum(((patient == p) & (ct == r)).sum() >= MIN_STRATUM_CELLS for p in pats_uniq) >= MIN_PATIENTS]
    if len(abundant) < SIM_N_PLANTED:
        raise RuntimeError(f"Only {len(abundant)} abundant types in crop")
    planted_types = rng.choice(abundant, size=SIM_N_PLANTED, replace=False).tolist()
    planted_pws = list(range(SIM_N_PLANTED))
    planted = [(int(r), int(d)) for r, d in zip(planted_types, planted_pws)]
    # Ensure planted receiver types express their planted receptor well (>= 30% detection)
    for r, d in planted:
        base_R[r, d] = max(base_R[r, d], 2.5)

    # Per-cell latent rates with patient heterogeneity
    L_rate = np.zeros((N, D), dtype=np.float32)
    R_rate = np.zeros((N, D), dtype=np.float32)
    T_rate = np.zeros((N, G), dtype=np.float32)
    lib = rng.gamma(5.0, SIM_LIB_MEAN / 5.0, size=N).astype(np.float32)

    # Smooth spatial field per patient (for niche_field scenario)
    field = np.zeros(N, dtype=np.float32)
    for p in pats_uniq:
        m = (patient == p)
        p_L = base_L * rng.lognormal(0.0, 0.25, size=base_L.shape).astype(np.float32)
        p_R = base_R * rng.lognormal(0.0, 0.25, size=base_R.shape).astype(np.float32)
        p_T = base_T * rng.lognormal(0.0, 0.25, size=base_T.shape).astype(np.float32)
        L_rate[m] = p_L[ct[m]]
        R_rate[m] = p_R[ct[m]]
        T_rate[m] = p_T[ct[m]]
        # Random Gaussian bump field (width 150 um)
        xy = coords[m]
        f = np.zeros(len(xy), dtype=np.float32)
        for _ in range(4):
            c = xy[rng.integers(len(xy))]
            f += np.exp(-0.5 * ((xy - c) ** 2).sum(1) / (150.0 ** 2)).astype(np.float32)
        field[m] = (f - f.mean()) / max(float(f.std()), 1e-6)

    # Add within-type continuous variation in ligands and receptors
    L_rate *= rng.lognormal(0.0, 0.6, size=L_rate.shape).astype(np.float32)
    R_rate *= rng.lognormal(0.0, 0.6, size=R_rate.shape).astype(np.float32)

    if scenario == "niche_field":
        # Shared spatial field boosts BOTH sender ligands AND receiver targets for pathways 0..2
        boost = np.exp(0.8 * field)[:, None]
        L_rate[:, :3] *= boost
        T_rate[:, :3 * N_SEED_TARGETS] *= boost

    if scenario == "intrinsic_state":
        # Cell-intrinsic latent state boosts BOTH receiver receptors AND targets (no neighbour dependence)
        state = rng.normal(0.0, 1.0, size=N).astype(np.float32)
        boost = np.exp(0.9 * state)[:, None]
        R_rate[:, :3] *= boost
        T_rate[:, :3 * N_SEED_TARGETS] *= boost

    # Sample ligand & receptor counts
    L_cnt = rng.poisson(L_rate * (lib[:, None] / SIM_LIB_MEAN)).astype(np.float32)
    R_cnt = rng.poisson(R_rate * (lib[:, None] / SIM_LIB_MEAN)).astype(np.float32)

    # Paracrine signal on downstream targets for signal_med / signal_strong
    if scenario in SIGNAL_SCENARIOS:
        eff = SIM_SIGNAL_MED if scenario == "signal_med" else SIM_SIGNAL_STRONG
        L_norm = np.log1p(L_cnt / np.maximum(lib[:, None], 1.0) * cs.LIB_SCALE)
        R_norm = np.log1p(R_cnt / np.maximum(lib[:, None], 1.0) * cs.LIB_SCALE)
        E_true = (W_para @ L_norm).astype(np.float32)
        for r, d in planted:
            m = (ct == r)
            ez = (E_true[m, d] - E_true[m, d].mean()) / max(float(E_true[m, d].std()), 1e-6)
            rz = (R_norm[m, d] - R_norm[m, d].mean()) / max(float(R_norm[m, d].std()), 1e-6)
            # Receptor-gated paracrine boost (only when R > 0 and E high)
            gate = np.maximum(rz, 0.0) * np.maximum(ez, 0.0)
            cols = slice(d * N_SEED_TARGETS, (d + 1) * N_SEED_TARGETS)
            T_rate[m, cols] *= np.exp(eff * gate)[:, None]

    # Sample target counts
    T_prob = T_rate / np.maximum(T_rate.sum(1, keepdims=True), 1e-12)
    Y_arr = rng.poisson(T_prob * lib[:, None]).astype(np.float32)

    if scenario == "spillover":
        # Touching (< 15 um) cells exchange 15% of transcripts (both LR and targets)
        W_touch, _ = build_paracrine_graphs(coords, patient, r_max=R_RING_MIN, r_ring_min=0.0)
        Y_arr = np.round((1.0 - SIM_SPILL_FRAC) * Y_arr + SIM_SPILL_FRAC * (W_touch @ Y_arr)).astype(np.float32)
        L_cnt = np.round((1.0 - SIM_SPILL_FRAC) * L_cnt + SIM_SPILL_FRAC * (W_touch @ L_cnt)).astype(np.float32)
        R_cnt = np.round((1.0 - SIM_SPILL_FRAC) * R_cnt + SIM_SPILL_FRAC * (W_touch @ R_cnt)).astype(np.float32)

    tot_lib = Y_arr.sum(1) + L_cnt.sum(1) + R_cnt.sum(1)
    scale = (cs.LIB_SCALE / np.maximum(tot_lib, 1.0)).astype(np.float32)
    L_pw = np.log1p(L_cnt * scale[:, None])
    R_pw = np.log1p(R_cnt * scale[:, None])
    E_para = (W_para @ L_pw).astype(np.float32)
    E_ring = (W_ring @ L_pw).astype(np.float32)

    ct_oh = sparse.csr_matrix((np.ones(N, dtype=np.float32), (np.arange(N), ct)), shape=(N, S))
    Z_comp = (W_para @ ct_oh).toarray()[:, :-1]
    covs = np.column_stack([np.log1p(tot_lib).astype(np.float32), Z_comp])

    truth = set(planted) if scenario in SIGNAL_SCENARIOS else set()
    data = SimpleNamespace(
        Y_targets=sparse.csr_matrix(Y_arr, dtype=np.float32), lib=tot_lib,
        vocab_genes=vocab_genes, target_seeds=target_seeds,
        E_para=E_para, E_ring=E_ring, R_pw=R_pw, ct=ct, patient=patient, fe_unit=fe_unit,
        covs=covs, type_names=type_names, program_names=program_names, is_real=False,
    )
    info = {
        "scenario": scenario, "seed": seed, "n_cells": int(N), "n_patients": int(len(pats_uniq)),
        "type_names": type_names, "program_names": program_names,
        "truth": sorted([list(x) for x in truth]),
    }
    return data, info


# ----------------------------------------------------------------------------- evaluation & run
def evaluate_sim(tests: pd.DataFrame, truth: set[tuple[int, int]]) -> dict:
    real = tests[tests.arm == "real"]
    perm = tests[tests.arm == "perm"]
    keys = list(zip(real.r.astype(int), real.d.astype(int))) if len(real) else []
    is_true = np.array([k in truth for k in keys], dtype=bool)
    call = real.call.to_numpy(dtype=bool) if len(real) else np.zeros(0, dtype=bool)
    n_calls = int(call.sum())
    n_false = int((call & ~is_true).sum())
    n_true_called = int((call & is_true).sum())
    return {
        "n_tests": int(len(real)), "n_calls": n_calls, "n_false": n_false,
        "fdp": n_false / max(n_calls, 1),
        "n_true": len(truth), "n_true_tested": int(is_true.sum()),
        "n_true_called": n_true_called,
        "power": float(n_true_called / len(truth)) if truth else None,
        "perm_calls": int(perm.call.sum()) if len(perm) else 0,
    }


def run_study(
    name: str,
    data: SimpleNamespace,
    info: dict,
    estimators: list[str],
    out_root: Path,
    device: str,
    n_epochs: int,
    truth: set[tuple[int, int]] | None = None,
):
    import comm_niche_study as cns

    out, work = out_root / name, out_root / "work" / name
    for p in (out, work):
        if p.exists():
            shutil.rmtree(p)
    out.mkdir(parents=True)
    work.mkdir(parents=True)
    t0 = time.time()
    seeds_md5 = hashlib.md5(json.dumps(data.target_seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s cells=%d genes=%d pathways=%d seeds_md5=%s",
                name, cns.git_commit(), len(data.ct), len(data.vocab_genes),
                len(data.program_names), seeds_md5)

    perm_key = np.char.add(np.char.add(np.asarray(data.patient, dtype=str), "#"),
                           np.asarray(data.ct, dtype=str))
    _, perm_grp = np.unique(perm_key, return_inverse=True)
    E_perm = permute_within_group(data.E_para, perm_grp, PERM_SEED + int(info.get("seed", 0)))
    all_tests, all_gammas, all_ring_gammas, summ = [], [], [], {}

    for est in estimators:
        t1 = time.time()
        if est == "seedtopic":
            Y_sc, est_info = fit_seedtopic_targets(
                data.Y_targets, data.vocab_genes, data.target_seeds,
                work / est, device, n_epochs,
            )
            shutil.rmtree(work / est, ignore_errors=True)
        else:
            Y_sc = score_model_free_targets(data.Y_targets, data.lib, data.vocab_genes, data.target_seeds)
            est_info = {}

        t_real, g_real = run_response_tests(
            Y_sc, data.E_para, data.R_pw, data.ct, data.patient, data.fe_unit,
            data.covs, data.type_names, data.program_names, est, "real",
        )
        t_perm, g_perm = run_response_tests(
            Y_sc, E_perm, data.R_pw, data.ct, data.patient, data.fe_unit,
            data.covs, data.type_names, data.program_names, est, "perm",
        )
        tb = pd.concat([t_real, t_perm], ignore_index=True)
        all_tests.append(tb)
        all_gammas.extend([g_real, g_perm])

        s = {"runtime_s": round(time.time() - t1, 1), **est_info,
             "n_tests": int(len(t_real)), "n_calls": int(t_real.call.sum()),
             "n_perm_calls": int(t_perm.call.sum())}
        if truth is not None:
            s["evaluation"] = evaluate_sim(tb, truth)
        if data.is_real:
            t_ring, g_ring = run_response_tests(
                Y_sc, data.E_ring, data.R_pw, data.ct, data.patient, data.fe_unit,
                data.covs, data.type_names, data.program_names, est, "ring",
            )
            all_tests.append(t_ring)
            all_ring_gammas.append(g_ring)
            s["n_ring_calls"] = int(t_ring.call.sum())
        summ[est] = s
        logger.info("%s %s done in %.0fs: %s", name, est, time.time() - t1,
                    s.get("evaluation", {"calls": s["n_calls"], "perm": s["n_perm_calls"]}))

    shutil.rmtree(work, ignore_errors=True)
    tests_df = pd.concat(all_tests, ignore_index=True)
    gammas_df = pd.concat([g for g in all_gammas if len(g)], ignore_index=True) if any(len(g) for g in all_gammas) else pd.DataFrame()
    tests_df.to_csv(out / "tests.csv.gz", index=False, float_format="%.6g")
    gammas_df.to_csv(out / "patient_gammas.csv.gz", index=False, float_format="%.6g")

    if data.is_real:
        ring_df = pd.concat([g for g in all_ring_gammas if len(g)], ignore_index=True) if any(len(g) for g in all_ring_gammas) else pd.DataFrame()
        calls_real = tests_df[(tests_df.arm == "real") & tests_df.call]
        ck = real_call_checks(calls_real, gammas_df[gammas_df.arm == "real"] if len(gammas_df) else gammas_df, ring_df)
        ck.to_csv(out / "call_checks.csv", index=False)

    (out / "summary.json").write_text(json.dumps({
        "name": name, "estimators": summ, "info": info, "constants": constants(),
        "canonical": st.CANONICAL, "n_epochs": n_epochs, "seeds_md5": seeds_md5,
        "git_commit": cns.git_commit(),
        "packages": cns.pkg_versions(("numpy", "scipy", "torch", "pyro-ppl", "scikit-learn")),
        "runtime_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=1))


# ----------------------------------------------------------------------------- summaries & futility
def load_runs(out_root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(out_root.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        scen, seed = s["info"]["scenario"], int(s["info"]["seed"])
        if seed not in SEEDS:
            continue
        for est, e in s["estimators"].items():
            rows.append({"scenario": scen, "seed": seed, "estimator": est, **e["evaluation"]})
    return pd.DataFrame(rows)


def verdicts(runs: pd.DataFrame, n_seeds: int = len(SEEDS)) -> dict:
    out = {}
    for est in ESTIMATORS:
        g = runs[runs.estimator == est] if len(runs) else runs
        crit = {}
        for scen in SCENARIOS:
            h = g[g.scenario == scen] if len(g) else g
            n = len(h)
            nc = int((h.perm_calls > 0).sum()) if n else 0
            crit[f"V3_perm_{scen}"] = {"value": nc, "n": n,
                                       "pass": n == n_seeds and nc <= MAX_SEEDS_NC,
                                       "reachable": nc <= MAX_SEEDS_NC}
            if scen in NULL_SCENARIOS:
                fs = int((h.n_calls > 0).sum()) if n else 0
                crit[f"V1_null_{scen}"] = {"value": fs, "n": n,
                                           "pass": n == n_seeds and fs <= MAX_SEEDS_FALSE,
                                           "reachable": fs <= MAX_SEEDS_FALSE}
            else:
                fdp = float(h.fdp.sum()) if n else 0.0
                crit[f"V1_fdp_{scen}"] = {"value": fdp / n if n else None, "n": n,
                                          "pass": n == n_seeds and fdp / n_seeds <= FDP_BAR,
                                          "reachable": fdp / n_seeds <= FDP_BAR}
            if scen == POWER_SCENARIO:
                pw = float(h.power.sum()) if n else 0.0
                crit["V2_power"] = {"value": pw / n if n else None, "n": n,
                                    "pass": n == n_seeds and pw / n_seeds >= MIN_POWER,
                                    "reachable": (pw + n_seeds - n) / n_seeds >= MIN_POWER}
        out[est] = {
            "criteria": crit,
            "complete": all(c["n"] == n_seeds for c in crit.values()),
            "usable": all(c["pass"] for c in crit.values()),
            "futile": not all(c["reachable"] for c in crit.values()),
        }
    return out


def stage1_passing(out_root: Path) -> list[str]:
    f = out_root / "summary" / "stage1_verdicts.json"
    if not f.exists():
        return []
    return [e for e, v in json.loads(f.read_text()).items() if v.get("usable")]


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "none\n"
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def summarize_stage1(out_root: Path) -> dict:
    runs = load_runs(out_root)
    v = verdicts(runs)
    d = out_root / "summary"
    d.mkdir(parents=True, exist_ok=True)
    runs.to_csv(d / "stage1_runs.csv", index=False)
    (d / "stage1_verdicts.json").write_text(json.dumps(v, indent=1))
    n_runs = len(runs) // max(len(ESTIMATORS), 1) if len(runs) else 0
    txt = ["# Receiver-response CCC (SeedTopic target topics), stage 1: simulation\n",
           f"{n_runs} of {len(SCENARIOS) * len(SEEDS)} runs\n"]
    for est, e in v.items():
        txt.append(f"## {est}: usable {e['usable']} (complete {e['complete']}, futile {e['futile']})\n")
        txt.append(_md_table(pd.DataFrame([{"criterion": k, "value": c["value"], "runs": c["n"],
                                            "pass": c["pass"], "reachable": c["reachable"]}
                                           for k, c in e["criteria"].items()])))
    if len(runs):
        txt.append("## Every run\n")
        txt.append(_md_table(runs.sort_values(["scenario", "estimator", "seed"])))
    (d / "STAGE1.md").write_text("\n".join(txt))
    return v


def futility(out_root: Path) -> bool:
    v = verdicts(load_runs(out_root))
    for est, e in v.items():
        closed = [k for k, c in e["criteria"].items() if not c["reachable"]]
        print(f"{est}: closed {closed if closed else 'none'}")
    return all(e["futile"] for e in v.values())


def summarize_stage2(out_root: Path, name: str = REAL_NAME):
    d = out_root / name
    s = json.loads((d / "summary.json").read_text())
    df = pd.read_csv(d / "tests.csv.gz")
    ck = pd.read_csv(d / "call_checks.csv")
    txt = [f"# Receiver-response CCC (SeedTopic target topics), stage 2: {TAG}\n",
           f"git {s['git_commit']}, estimators {list(s['estimators'])}\n", "## Calls per arm\n"]
    rows = []
    for (est, arm), g in df.groupby(["estimator", "arm"]):
        rows.append({"estimator": est, "arm": arm, "tests": len(g), "calls": int(g.call.sum())})
    txt.append(_md_table(pd.DataFrame(rows)))
    txt.append("## Validated findings and checks (BH calls, 15-50 um ring, LOPO)\n")
    txt.append(_md_table(ck))
    n_find = int(ck["finding"].sum()) if len(ck) else 0
    txt.append(f"Validated findings (BH call + ring_holds + lopo_holds): {n_find}\n")
    (out_root / "summary").mkdir(parents=True, exist_ok=True)
    (out_root / "summary" / "STAGE2.md").write_text("\n".join(txt))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--real", action="store_true")
    g.add_argument("--futility", action="store_true")
    g.add_argument("--summarize", type=int, choices=(1, 2))
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.futility:
        sys.exit(3 if futility(args.out_root) else 0)
    if args.summarize == 1:
        print(json.dumps({e: {"usable": v["usable"], "complete": v["complete"], "futile": v["futile"]}
                          for e, v in summarize_stage1(args.out_root).items()}))
        return
    if args.summarize == 2:
        summarize_stage2(args.out_root)
        return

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
        data, info = make_sim_data(args.scenario, args.seed)
        truth = {tuple(x) for x in info["truth"]}
        run_study(f"sim_{args.scenario}_s{args.seed}", data, info, args.estimators,
                  args.out_root, args.device, n_epochs, truth=truth)
    else:
        ok = stage1_passing(args.out_root)
        est = [e for e in args.estimators if e in ok]
        if not est:
            ap.error(f"no requested estimator passed stage 1 (passing: {ok})")
        data, info = load_real_data()
        run_study(REAL_NAME, data, info, est, args.out_root, args.device, n_epochs)


if __name__ == "__main__":
    main()
