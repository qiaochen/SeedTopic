"""Validation V1 for canonical SeedTopic on edge documents (seedtopic_ccc).

Simulation: simulate_ccc.simulate, unchanged (real CosMx layout, 8 seeded programs, 0-3
plantable, 4-7 decoys, confounder scenarios). Seeds: program d seeds the ligand and receptor
genes of its seed-mask pairs (6 member + 6 non-member pairs, as a pathway would).
Documents: directed kNN edges i -> j, features [L of i ; R of j]. With --doc_filter coexpr
only edges with a detected seeded cognate pair are kept (seedtopic_ccc.coexpressed_edges),
decided separately on real and on null_local edges; all metrics use the kept edges.
--lib_mean sets sequencing depth (real LR units have 0.06-0.5 mean counts per cell).

SeedTopic is fitted twice per run, on real edges and on null_local edges (receiver permuted
within cell type and spatial block), with identical canonical settings.

Evaluation (post hoc, no model change):
  per program d
    usage                 mean theta[:, d]
    edge AUROC            theta[:, d] vs planted activity, within the planted type pair
                          and over all edges
    vocab_seed_mass       topic-d vocab mass on its own seed features
    member_share          share of that mass on member-pair genes;
                          uniform baseline = n member genes / n seed genes
  per seeded pair p
    score                 sum_d usage_d * sqrt(vocab[d, L(p)] * vocab[d, R(p)]) over d seeding p
    label                 p is a member of a planted program
    real score and real - null_local delta, top-k (k = n planted pairs) and AUPRC

Usage:
  python experiments/cellpair/simulate_seedtopic_ccc.py --scenario clean --seed 0 --prog_rate 16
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seedtopic_ccc as st  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import (DISK_RADIUS, LAYOUT_PATH, LAYOUT_SAMPLE, LIB_MEAN,  # noqa: E402
                          N_PROGRAMS,
                          PROG_RATE, SCENARIOS, classification, load_layout, make_db,
                          null_local_edges, signal_strength, simulate, top_k)

logger = logging.getLogger("simulate_seedtopic_ccc")
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results_sim_seedtopic_ccc"


def simulation_seeds(A_L: np.ndarray, A_R: np.ndarray, mask: np.ndarray):
    """lr_db-format seed list from the seed mask; unit names l<i> / r<j>."""
    lig_units = [f"l{i}" for i in range(A_L.shape[0])]
    rec_units = [f"r{j}" for j in range(A_R.shape[0])]
    seed_list = []
    for d in range(mask.shape[0]):
        pairs = np.flatnonzero(mask[d])
        seed_list.append({"name": f"P{d}", "topic_index": d,
                          "ligands": sorted(set(np.flatnonzero(A_L[:, pairs].sum(1)).tolist())),
                          "receptors": sorted(set(np.flatnonzero(A_R[:, pairs].sum(1)).tolist())),
                          "pairs": pairs.tolist()})
    return st.pathway_seeds(seed_list, lig_units, rec_units), lig_units, rec_units


def pair_scores(out, A_L, A_R, mask) -> np.ndarray:
    n_l = A_L.shape[0]
    usage = out["theta"].mean(0)
    lig = A_L.argmax(0)
    rec = A_R.argmax(0)
    score = np.zeros(mask.shape[1])
    for d in range(mask.shape[0]):
        p = np.flatnonzero(mask[d])
        score[p] += usage[d] * np.sqrt(out["vocab"][d, lig[p]] * out["vocab"][d, n_l + rec[p]])
    return score


def program_metrics(out, src, dst, truth, member, mask, A_L, A_R, ct):
    n_l = A_L.shape[0]
    rows = []
    for d in range(N_PROGRAMS):
        seed_idx = np.r_[np.flatnonzero(A_L[:, mask[d]].sum(1)),
                         n_l + np.flatnonzero(A_R[:, mask[d]].sum(1))]
        mem_idx = np.r_[np.flatnonzero(A_L[:, member[d]].sum(1)),
                        n_l + np.flatnonzero(A_R[:, member[d]].sum(1))]
        v = out["vocab"][d]
        seed_mass = float(v[seed_idx].sum())
        act = truth["edge_active"][:, d]
        s_t, r_t = truth["type_pairs"][d]
        in_tp = (ct[src] == s_t) & (ct[dst] == r_t)
        th = out["theta"][:, d]
        auc_tp = (roc_auc_score(act[in_tp], th[in_tp]) if 0 < act[in_tp].sum() < in_tp.sum()
                  else float("nan"))
        auc_all = roc_auc_score(act, th) if 0 < act.sum() < len(act) else float("nan")
        rows.append({"program": d, "planted": d in truth["planted_programs"],
                     "usage": float(th.mean()),
                     "edge_auroc_within_type_pair": float(auc_tp),
                     "edge_auroc_all_edges": float(auc_all),
                     "vocab_seed_mass": seed_mass,
                     "member_share": float(v[mem_idx].sum() / max(seed_mass, 1e-12)),
                     "member_share_uniform": len(mem_idx) / len(seed_idx),
                     "n_active_edges": int(act.sum())})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, required=True, help="simulation seed")
    ap.add_argument("--prog_rate", type=float, default=PROG_RATE)
    ap.add_argument("--disk_radius", type=float, default=DISK_RADIUS)
    ap.add_argument("--lib_mean", type=float, default=LIB_MEAN,
                    help="mean ligand / receptor library size per cell")
    ap.add_argument("--doc_filter", choices=["none", "coexpr"], default="none",
                    help="coexpr: keep edges with a detected seeded cognate pair "
                         f"(>= {st.MIN_COUNT} count each), separately for real and null_local")
    ap.add_argument("--tag", default=None, help="optional output subdirectory (sweep cell)")
    ap.add_argument("--n_epochs", type=int, default=st.CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    base_dir = args.out_dir / args.tag if args.tag else args.out_dir
    run_dir = base_dir / args.scenario / f"seed{args.seed}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    scen = SCENARIOS[args.scenario]

    coords, ct, ct_names = load_layout()
    A_L, A_R, member, mask = make_db(np.random.default_rng(args.seed))
    if (A_L.sum(0) != 1).any() or (A_R.sum(0) != 1).any():
        raise ValueError("simulated pairs must be single-gene ligand and receptor")
    L, R, src, dst, dist, truth = simulate(coords, ct, ct_names, A_L, A_R, member, scen,
                                           args.seed, prog_rate=args.prog_rate,
                                           disk_radius=args.disk_radius,
                                           lib_mean=args.lib_mean)
    nl_dst, _, nl_rep = null_local_edges(coords, ct, src, dst, args.seed)
    seeded_pair = mask.any(0)
    active_any = truth["edge_active"].any(1)
    keeps, filter_stats = {}, {}
    for es, d_ in [("real", dst), ("null_local", nl_dst)]:
        keeps[es] = (st.coexpressed_edges(L, R, src, d_, A_L, A_R, np.flatnonzero(seeded_pair))
                     if args.doc_filter == "coexpr" else np.ones(len(src), bool))
        k = keeps[es]
        filter_stats[es] = {"n_kept": int(k.sum()), "frac_kept": float(k.mean()),
                            "active_recall": (float(k[active_any].mean()) if active_any.any()
                                              else float("nan")),
                            "active_frac_all": float(active_any.mean()),
                            "active_frac_kept": float(active_any[k].mean())}
    seeds, lig_units, rec_units = simulation_seeds(A_L, A_R, mask)
    feats = st.feature_names(lig_units, rec_units)
    topic_names = st.check_seeds(seeds, feats)
    logger.info("Start %s seed=%d prog_rate=%g disk_radius=%g lib_mean=%g doc_filter=%s: "
                "cells=%d edges=%d features=%d topics=%d active_edges=%s filter=%s "
                "null_local_repair=%s git=%s canonical=%s",
                args.scenario, args.seed, args.prog_rate, args.disk_radius, args.lib_mean,
                args.doc_filter, len(coords), len(src), len(feats), len(topic_names),
                truth["edge_active"].sum(0).tolist(), filter_stats, nl_rep, git_commit(),
                st.CANONICAL)

    planted_pair = (member[truth["planted_programs"]].any(0) if truth["planted_programs"]
                    else np.zeros(member.shape[1], bool))
    lab = planted_pair[seeded_pair]
    k_true = int(lab.sum())
    fits, subs = {}, {}
    for es, d_ in [("real", dst), ("null_local", nl_dst)]:
        (run_dir / es).mkdir()
        k = keeps[es]
        subs[es] = (src[k], d_[k], {**truth, "edge_active": truth["edge_active"][k]})
        Y = st.edge_documents(L, R, src[k], d_[k])
        out = st.run_seedtopic(Y, feats, seeds, run_dir / es, device=args.device,
                               n_epochs=args.n_epochs)
        fits[es] = out
        np.save(run_dir / es / "theta_usage.npy", out["theta"].mean(0))
        np.save(run_dir / es / "vocab.npy", out["vocab"])

    o_r, o_n = fits["real"], fits["null_local"]
    sc_r = pair_scores(o_r, A_L, A_R, mask)[seeded_pair]
    sc_n = pair_scores(o_n, A_L, A_R, mask)[seeded_pair]
    delta = sc_r - sc_n
    result = {
        "method": "seedtopic_ccc (canonical SeedTopic on edge documents)",
        "scenario": args.scenario, "scenario_spec": scen, "sim_seed": args.seed,
        "tag": args.tag, "prog_rate": args.prog_rate, "disk_radius": args.disk_radius,
        "lib_mean": args.lib_mean, "doc_filter": args.doc_filter,
        "min_count": st.MIN_COUNT, "filter_stats": filter_stats,
        "mean_count_per_unit": {"L": float(L.mean()), "R": float(R.mean())},
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
        "layout": {"path": str(LAYOUT_PATH), "sample": LAYOUT_SAMPLE,
                   "n_cells": len(coords), "cell_types": ct_names},
        "n_edges": int(len(src)), "n_features": len(feats), "topic_names": topic_names,
        "canonical": {k: str(v) for k, v in st.CANONICAL.items()},
        "n_epochs": args.n_epochs, "null_local_repair": nl_rep,
        "n_active_edges": truth["edge_active"].sum(0).tolist(),
        "signal_strength": signal_strength(L, R, src, dst, truth, member, A_L, A_R, ct),
        "programs_real": program_metrics(o_r, *subs["real"], member, mask, A_L, A_R, ct),
        "programs_null_local": program_metrics(o_n, *subs["null_local"], member, mask,
                                               A_L, A_R, ct),
        "delta_usage_real_minus_null_local": (o_r["theta"].mean(0)
                                              - o_n["theta"].mean(0)).tolist(),
        "prior_usage_real": o_r["prior"].mean(0).tolist(),
        "prior_usage_null_local": o_n["prior"].mean(0).tolist(),
        "n_seeded_pairs": int(seeded_pair.sum()),
        "pairs_real_score_topk": classification(sc_r, lab, top_k(sc_r, k_true)),
        "pairs_delta_topk": classification(delta, lab, top_k(delta, k_true)),
        "pairs_delta_gt0": classification(delta, lab, delta > 0),
        "pair_delta_planted_mean": float(delta[lab].mean()) if lab.any() else float("nan"),
        "pair_delta_unplanted_mean": float(delta[~lab].mean()),
        "pair_delta_unplanted_max": float(delta[~lab].max()),
        "packages": {p: version(p) for p in ["torch", "numpy", "scikit-learn", "anndata"]},
        "runtime_s": round(time.time() - t0, 1),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    logger.info("Done %s seed=%d prog_rate=%g runtime=%.0fs", args.scenario, args.seed,
                args.prog_rate, result["runtime_s"])


if __name__ == "__main__":
    main()
