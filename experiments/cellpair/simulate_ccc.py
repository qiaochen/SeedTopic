"""Validation V1: planted LR communication on a real spatial layout, with confounders.

Layout: cell coordinates and cell types of one CosMx NSCLC sample (cropped window).
LR database: synthetic cognate pairs (simulate.make_lr_db). Eight seeded programs;
programs 0-3 can be planted, programs 4-7 are never planted (decoys). Every program's
seed mask holds its 6 member pairs plus 6 non-member pairs, as a pathway would.

A planted program d is active on edges i -> j with type(i) = s_d, type(j) = r_d and
both cells inside a program-specific disk. Active senders up-regulate the program's
ligands, active receivers its receptors (the communication signal).

Confounders (no LR coupling):
  spill   observed mean = (1 - s) * own mean + s * mean of the k neighbours' means
          (transcripts assigned to the wrong, adjacent cell)
  field   smooth spatial fields multiply the decoy programs' genes:
            indep  - one field for decoy ligands, an independent one for decoy receptors
                     (same-gene neighbour similarity, no L-R co-localization)
            shared - one field for both (regional L-R co-localization without contact)

Scenarios (planted programs, spill, field):
  clean            yes, 0.0, none
  spill10          yes, 0.1, none
  spill20          yes, 0.2, none
  field_indep      yes, 0.0, indep
  field_shared     yes, 0.0, shared
  null_confounded  no,  0.1, indep

For each (scenario, objective, sim seed) the pair model is fitted on real and on
null_local edges (canonical fit seed). Planted placement and base rates depend only on
the sim seed, so scenarios differ only in their confounders.

Usage:
  python experiments/cellpair/simulate_ccc.py --scenario clean --objective cognate --seed 0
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
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edges import git_commit, knn_edges  # noqa: E402
from build_edges_ccc import (null_strata, repair_null, spatial_blocks,  # noqa: E402
                             stratified_permutation)
from pair_model import (CANONICAL, HOLDOUT_SEED, OBJECTIVES, PairData, fit,  # noqa: E402
                        holdout_cells, infer)
from prepare_ccc_data import crop_center  # noqa: E402
from simulate import make_lr_db, place_program  # noqa: E402

logger = logging.getLogger("simulate_ccc")
HERE = Path(__file__).resolve().parent
LAYOUT_PATH = HERE / "data" / "processed" / "cosmx_nsclc" / "cells.h5ad"
LAYOUT_SAMPLE = "Lung5_Rep1"
N_CELLS = 20000
OUT_DIR = HERE / "results_sim_ccc"

K = 6
N_L = N_R = 60
N_PROGRAMS = 8
N_PLANTABLE = 4
PAIRS_PER_PROGRAM = 6
EXTRA_MASK_PAIRS = 6
N_BACKGROUND_PAIRS = 120
TYPE_PAIRS = [("fibroblast", "T CD4 naive"), ("macrophage", "neutrophil"),
              ("endothelial", "neutrophil"), ("fibroblast", "plasmablast"),
              ("B-cell", "T CD4 naive"), ("tumor", "neutrophil"),
              ("fibroblast", "endothelial"), ("mDC", "fibroblast")]
BASE_RATE = 0.3
PROG_RATE = 4.0
LIB_MEAN = 100.0
DISK_RADIUS = 0.3          # layout units (mm)
MIN_ACTIVE = 80
FIELD_BUMPS = 6
FIELD_WIDTH = 0.25         # mm
FIELD_AMP = 1.5            # log-scale amplitude of the field multiplier
HOLDOUT_FRAC = 0.1

SCENARIOS = {
    "clean": {"planted": True, "spill": 0.0, "field": None},
    "spill10": {"planted": True, "spill": 0.1, "field": None},
    "spill20": {"planted": True, "spill": 0.2, "field": None},
    "field_indep": {"planted": True, "spill": 0.0, "field": "indep"},
    "field_shared": {"planted": True, "spill": 0.0, "field": "shared"},
    "null_confounded": {"planted": False, "spill": 0.1, "field": "indep"},
}


def load_layout(path: Path = LAYOUT_PATH, sample: str = LAYOUT_SAMPLE, n: int = N_CELLS):
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    m = (a.obs["sample"].astype(str) == sample).to_numpy()
    if not m.any():
        raise ValueError(f"sample {sample} not in {path}")
    xy = np.asarray(a.obsm["spatial"][np.flatnonzero(m)], dtype=np.float64)
    labels = a.obs["cell_type"].astype(str).to_numpy()[m]
    idx = crop_center(xy, n)
    names, ct = np.unique(labels[idx], return_inverse=True)
    return xy[idx], ct, list(names)


def make_db(rng):
    """A_L, A_R, member (programs x P), seed mask (member + EXTRA_MASK_PAIRS others each)."""
    A_L, A_R, member = make_lr_db(N_L, N_R, N_PROGRAMS, PAIRS_PER_PROGRAM,
                                  N_BACKGROUND_PAIRS, rng)
    free = rng.permutation(np.flatnonzero(~member.any(0)))
    need = N_PROGRAMS * EXTRA_MASK_PAIRS
    if len(free) < need:
        raise ValueError(f"only {len(free)} non-member pairs, need {need}")
    mask = member.copy()
    for d in range(N_PROGRAMS):
        mask[d, free[d * EXTRA_MASK_PAIRS:(d + 1) * EXTRA_MASK_PAIRS]] = True
    return A_L, A_R, member, mask


def smooth_field(coords: np.ndarray, rng) -> np.ndarray:
    """Sum of Gaussian bumps at random centres, standardized to mean 0, sd 1."""
    lo, hi = coords.min(0), coords.max(0)
    centres = rng.uniform(lo, hi, (FIELD_BUMPS, 2))
    f = np.exp(-((coords[:, None] - centres[None]) ** 2).sum(-1) / (2 * FIELD_WIDTH ** 2)).sum(1)
    return (f - f.mean()) / max(f.std(), 1e-12)


def neighbour_mean(M: np.ndarray, src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros_like(M)
    np.add.at(out, src, M[dst])
    return out / np.maximum(np.bincount(src, minlength=n), 1)[:, None]


def simulate(coords, ct, ct_names, A_L, A_R, member, scenario: dict, seed: int,
             active: list[int] | None = None, prog_rate: float = PROG_RATE,
             disk_radius: float = DISK_RADIUS, lib_mean: float = LIB_MEAN,
             realism: dict | None = None):
    """`active`: planted programs (default 0..N_PLANTABLE-1 if the scenario plants any).
    `lib_mean`: mean ligand (and receptor) library size per cell.
    `realism` (all off by default; drawn from a separate stream so planted placement,
    library sizes and counts of the default simulation are unchanged):
      lognormal_sigma   type base rates BASE_RATE * LogNormal(-s^2/2, s) instead of Gamma(2)
      complex_frac      this fraction of ligand and of receptor genes are 2-subunit
                        complexes: observed count = min of two independent subunit draws
      typepair_factor   decoy program 4+q's ligands are raised by this factor in the sender
                        type and its receptors in the receiver type of planted program q
                        (cell-type co-location without communication)"""
    realism = dict(realism or {})
    rng_truth = np.random.default_rng(seed)
    rng_conf = np.random.default_rng(10_000 + seed)
    rng_count = np.random.default_rng(20_000 + seed)
    rng_real = np.random.default_rng(30_000 + seed)
    N = len(coords)
    n_l, n_r = A_L.shape[0], A_R.shape[0]
    src, dst, dist = knn_edges(coords, K)
    tid = {nm: i for i, nm in enumerate(ct_names)}
    type_pairs = [(tid[s], tid[r]) for s, r in TYPE_PAIRS]

    type_L = rng_truth.gamma(2.0, BASE_RATE / 2.0, (len(ct_names), n_l))
    type_R = rng_truth.gamma(2.0, BASE_RATE / 2.0, (len(ct_names), n_r))
    s_ln = realism.get("lognormal_sigma", 0.0)
    if s_ln > 0:
        type_L = BASE_RATE * rng_real.lognormal(-s_ln ** 2 / 2, s_ln, type_L.shape)
        type_R = BASE_RATE * rng_real.lognormal(-s_ln ** 2 / 2, s_ln, type_R.shape)
    f_tp = realism.get("typepair_factor", 0.0)
    if f_tp > 0:
        for q in range(N_PROGRAMS - N_PLANTABLE):
            s_t, r_t = type_pairs[q]
            type_L[s_t, (A_L @ member[N_PLANTABLE + q]) > 0] *= f_tp
            type_R[r_t, (A_R @ member[N_PLANTABLE + q]) > 0] *= f_tp
    lib = rng_truth.gamma(5.0, lib_mean / 5.0, N)
    edge_active = np.zeros((len(src), N_PROGRAMS), bool)
    for d in range(N_PLANTABLE):
        edge_active[:, d] = place_program(coords, ct, src, dst, *type_pairs[d], rng_truth,
                                          disk_radius, MIN_ACTIVE)
    if active is None:
        active = list(range(N_PLANTABLE)) if scenario["planted"] else []
    edge_active[:, [d for d in range(N_PROGRAMS) if d not in active]] = False

    sender_prog = np.zeros((N, N_PROGRAMS))
    recv_prog = np.zeros((N, N_PROGRAMS))
    for d in range(N_PROGRAMS):
        a = edge_active[:, d]
        np.add.at(sender_prog[:, d], src[a], 1.0 / K)
        np.add.at(recv_prog[:, d], dst[a], 1.0 / K)
    prog_L = member.astype(float) @ A_L.T
    prog_L /= np.maximum(prog_L.sum(1, keepdims=True), 1e-12)
    prog_R = member.astype(float) @ A_R.T
    prog_R /= np.maximum(prog_R.sum(1, keepdims=True), 1e-12)
    rate_L = type_L[ct] + prog_rate * sender_prog @ prog_L
    rate_R = type_R[ct] + prog_rate * recv_prog @ prog_R

    decoy = member[N_PLANTABLE:].any(0)
    decoy_l = (A_L[:, decoy].sum(1) > 0) & (A_L[:, member[:N_PLANTABLE].any(0)].sum(1) == 0)
    decoy_r = (A_R[:, decoy].sum(1) > 0) & (A_R[:, member[:N_PLANTABLE].any(0)].sum(1) == 0)
    if scenario["field"] is not None:
        f_l = smooth_field(coords, rng_conf)
        f_r = f_l if scenario["field"] == "shared" else smooth_field(coords, rng_conf)
        rate_L[:, decoy_l] *= np.exp(FIELD_AMP * f_l)[:, None]
        rate_R[:, decoy_r] *= np.exp(FIELD_AMP * f_r)[:, None]

    mu_L = rate_L / rate_L.sum(1, keepdims=True) * lib[:, None]
    mu_R = rate_R / rate_R.sum(1, keepdims=True) * lib[:, None]
    s = scenario["spill"]
    if s > 0:
        mu_L = (1 - s) * mu_L + s * neighbour_mean(mu_L, src, dst, N)
        mu_R = (1 - s) * mu_R + s * neighbour_mean(mu_R, src, dst, N)
    L = rng_count.poisson(mu_L).astype(np.float32)
    R = rng_count.poisson(mu_R).astype(np.float32)
    cx_frac = realism.get("complex_frac", 0.0)
    cx_l = cx_r = np.zeros(0, dtype=int)
    if cx_frac > 0:
        cx_l = rng_real.choice(n_l, int(round(cx_frac * n_l)), replace=False)
        cx_r = rng_real.choice(n_r, int(round(cx_frac * n_r)), replace=False)
        L[:, cx_l] = np.minimum(L[:, cx_l], rng_real.poisson(mu_L[:, cx_l]))
        R[:, cx_r] = np.minimum(R[:, cx_r], rng_real.poisson(mu_R[:, cx_r]))
    truth = {"edge_active": edge_active, "type_pairs": type_pairs,
             "planted_programs": sorted(active), "realism": realism,
             "complex_ligands": sorted(cx_l.tolist()), "complex_receptors": sorted(cx_r.tolist()),
             "n_decoy_ligands_fielded": int(decoy_l.sum()),
             "n_decoy_receptors_fielded": int(decoy_r.sum())}
    return L, R, src, dst, dist.astype(np.float32), truth


def null_local_edges(coords, ct, src, dst, seed: int):
    sample = np.zeros(len(coords), dtype=np.int64)
    blocks = spatial_blocks(coords, sample, {0: float(np.median(
        np.linalg.norm(coords[src] - coords[dst], axis=1)))})
    st = null_strata(dst, sample, ct, blocks)
    nd, rep = repair_null(src, stratified_permutation(dst, st, seed), st, None, seed)
    return nd, np.linalg.norm(coords[src] - coords[nd], axis=1).astype(np.float32), rep


def program_metrics(out, data, truth, member, ct):
    """Per program: psi mass on its member pairs, cosine to truth, edge AUROC in type pair."""
    rows = []
    psi = out["psi"]
    usage = out["sender_usage"].mean(0)
    for d in range(N_PROGRAMS):
        psi_true = member[d] / member[d].sum()
        cos = float(psi[d] @ psi_true / (np.linalg.norm(psi[d]) * np.linalg.norm(psi_true)))
        act = truth["edge_active"][:, d]
        s_t, r_t = truth["type_pairs"][d]
        in_tp = (ct[data.src] == s_t) & (ct[data.dst] == r_t)
        a, sc = act[in_tp], out["pi"][in_tp, d]
        auc = roc_auc_score(a, sc) if 0 < a.sum() < len(a) else float("nan")
        rows.append({"program": d, "planted": d in truth["planted_programs"],
                     "usage": float(usage[d]), "psi_mass_on_members": float(psi[d][member[d]].sum()),
                     "psi_cosine": cos, "edge_auroc_within_type_pair": float(auc),
                     "n_active_edges": int(act.sum())})
    return rows


def signal_strength(L, R, src, dst, truth, member, A_L, A_R, ct):
    """Per planted program: member-gene count fraction in active vs same-type inactive cells."""
    rows = []
    fl_all, fr_all = L.sum(1), R.sum(1)
    for d in truth["planted_programs"]:
        act = truth["edge_active"][:, d]
        s_t, r_t = truth["type_pairs"][d]
        snd, rcv = np.unique(src[act]), np.unique(dst[act])
        fl = L[:, (A_L @ member[d]) > 0].sum(1) / np.maximum(fl_all, 1)
        fr = R[:, (A_R @ member[d]) > 0].sum(1) / np.maximum(fr_all, 1)
        in_s = np.setdiff1d(np.flatnonzero(ct == s_t), snd)
        in_r = np.setdiff1d(np.flatnonzero(ct == r_t), rcv)
        rows.append({"program": int(d), "n_senders": len(snd), "n_receivers": len(rcv),
                     "lig_frac_active": float(fl[snd].mean()),
                     "lig_frac_inactive": float(fl[in_s].mean()),
                     "rec_frac_active": float(fr[rcv].mean()),
                     "rec_frac_inactive": float(fr[in_r].mean())})
    return rows


def pair_scores(out):
    """Expected share of communication mass on each pair: sum_d usage_d psi_dp."""
    return out["sender_usage"].mean(0) @ out["psi"]


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    called = np.zeros(len(score), bool)
    called[np.argsort(-score, kind="stable")[:k]] = True
    return called


def classification(score: np.ndarray, label: np.ndarray, called: np.ndarray) -> dict:
    tp = int((called & label).sum())
    prec = tp / max(int(called.sum()), 1)
    rec = tp / max(int(label.sum()), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    auprc = (float(average_precision_score(label, score)) if 0 < label.sum() < len(label)
             else float("nan"))
    return {"precision": prec, "recall": rec, "f1": f1, "auprc": auprc,
            "n_called": int(called.sum()), "n_true": int(label.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--objective", choices=list(OBJECTIVES), required=True,
                    help="self reads both endpoints: valid for recovery metrics, but its "
                         "held-out real-vs-null comparison is leaky")
    ap.add_argument("--seed", type=int, required=True, help="simulation seed")
    ap.add_argument("--prog_rate", type=float, default=PROG_RATE)
    ap.add_argument("--disk_radius", type=float, default=DISK_RADIUS)
    ap.add_argument("--tag", default=None, help="optional output subdirectory (e.g. a sweep cell)")
    ap.add_argument("--n_epochs", type=int, default=CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    base_dir = args.out_dir / args.tag if args.tag else args.out_dir
    run_dir = base_dir / args.scenario / args.objective / f"seed{args.seed}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    scen = SCENARIOS[args.scenario]

    coords, ct, ct_names = load_layout()
    A_L, A_R, member, mask = make_db(np.random.default_rng(args.seed))
    L, R, src, dst, dist, truth = simulate(coords, ct, ct_names, A_L, A_R, member, scen,
                                           args.seed, prog_rate=args.prog_rate,
                                           disk_radius=args.disk_radius)
    nl_dst, nl_dist, nl_rep = null_local_edges(coords, ct, src, dst, args.seed)
    logger.info("Start %s %s seed=%d prog_rate=%g disk_radius=%g: cells=%d edges=%d pairs=%d "
                "active_edges=%s null_local_repair=%s git=%s hyper=%s", args.scenario,
                args.objective, args.seed, args.prog_rate, args.disk_radius,
                len(coords), len(src), A_L.shape[1],
                truth["edge_active"].sum(0).tolist(), nl_rep, git_commit(), CANONICAL)

    T = np.eye(len(ct_names), dtype=np.float32)[ct]
    heldout = holdout_cells(len(coords), HOLDOUT_FRAC)
    planted_pair = (member[truth["planted_programs"]].any(0) if truth["planted_programs"]
                    else np.zeros(member.shape[1], bool))
    seeded_pair = mask.any(0)
    fits = {}
    for es, d_, di in [("real", dst, dist), ("null_local", nl_dst, nl_dist)]:
        data = PairData(L=L, R=R, src=src, dst=d_, dist=di, type_prop=T, A_L=A_L, A_R=A_R)
        model, losses = fit(data, seed_mask=mask, objective=args.objective, heldout=heldout,
                            n_epochs=args.n_epochs, device=args.device, log_every=100)
        out = infer(model, data, args.device)
        fits[es] = {"out": out, "data": data, "final_loss": losses[-1]}

    o_r, o_n = fits["real"]["out"], fits["null_local"]["out"]
    nll_r, nll_n = o_r["cell_nll"][heldout].sum(1), o_n["cell_nll"][heldout].sum(1)
    sc_r, sc_n = pair_scores(o_r)[seeded_pair], pair_scores(o_n)[seeded_pair]
    delta = sc_r - sc_n
    lab = planted_pair[seeded_pair]
    usage_r, usage_n = o_r["sender_usage"].mean(0), o_n["sender_usage"].mean(0)
    k_true = int(lab.sum())

    result = {
        "scenario": args.scenario, "scenario_spec": scen, "objective": args.objective,
        "sim_seed": args.seed, "tag": args.tag, "prog_rate": args.prog_rate,
        "disk_radius": args.disk_radius, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit(), "layout": {"path": str(LAYOUT_PATH), "sample": LAYOUT_SAMPLE,
                                               "n_cells": len(coords), "cell_types": ct_names},
        "constants": {k: v for k, v in globals().items()
                      if k.isupper() and isinstance(v, (int, float, str, list))},
        "hyperparameters": {k: str(v) for k, v in CANONICAL.items()},
        "holdout_seed": HOLDOUT_SEED, "null_local_repair": nl_rep,
        "n_active_edges": truth["edge_active"].sum(0).tolist(),
        "signal_strength": signal_strength(L, R, src, dst, truth, member, A_L, A_R, ct),
        "n_decoy_ligands_fielded": truth["n_decoy_ligands_fielded"],
        "n_decoy_receptors_fielded": truth["n_decoy_receptors_fielded"],
        "programs_real": program_metrics(o_r, fits["real"]["data"], truth, member, ct),
        "programs_null_local": program_metrics(o_n, fits["null_local"]["data"], truth, member, ct),
        "delta_usage_real_minus_null_local": (usage_r - usage_n).tolist(),
        "n_seeded_pairs": int(seeded_pair.sum()),
        "pairs_real_score_topk": classification(sc_r, lab, top_k(sc_r, k_true)),
        "pairs_delta_topk": classification(delta, lab, top_k(delta, k_true)),
        "pairs_delta_gt0": classification(delta, lab, delta > 0),
        "pair_delta_planted_mean": float(delta[lab].mean()) if lab.any() else float("nan"),
        "pair_delta_unplanted_mean": float(delta[~lab].mean()),
        "pair_delta_unplanted_max": float(delta[~lab].max()),
        "heldout_nll_real": float(nll_r.mean()), "heldout_nll_null_local": float(nll_n.mean()),
        "heldout_diff_null_local_minus_real": float((nll_n - nll_r).mean()),
        "heldout_diff_se": float((nll_n - nll_r).std(ddof=1) / np.sqrt(len(nll_r))),
        "length_scale_real": o_r["length_scale"], "length_scale_null_local": o_n["length_scale"],
        "final_loss_real": fits["real"]["final_loss"],
        "final_loss_null_local": fits["null_local"]["final_loss"],
        "packages": {p: version(p) for p in ["torch", "numpy", "scikit-learn"]},
        "runtime_s": round(time.time() - t0, 1),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    logger.info("Done %s %s seed=%d heldout_diff=%.4f", args.scenario, args.objective,
                args.seed, result["heldout_diff_null_local_minus_real"])


if __name__ == "__main__":
    main()
