"""V1 simulation for the SeedTopic-CCC improvement directions (ccc_directions).

Simulation: simulate_ccc.simulate (real CosMx layout, 8 seeded programs, 0-3 plantable,
4-7 never planted, confounder scenarios, optional --lib_mean and realism options).
Each direction is fitted on two arms with an identical pipeline: "real" (kNN edges) and
"null_local" (receiver permuted within cell type and spatial block). For joint_null, the
contrast documents of each arm are null_local edges with a further null seed.

Directions (see ccc_directions):
  canonical       gene edge documents, standard prior                 (baseline)
  coexpr_filter   only edges with a detected seeded cognate pair      (step 0)
  cognate_prior   1a      pair_features 1b      gated_prior 1c        cell_docs 1d
  background      2b (--n_background)           joint_null 3b (--n_background)
  pooled_diff     3a: one canonical fit on [arm documents ; contrast null_local documents],
                  differential test inside that fit (the null_local arm, null vs null,
                  is the within-run calibration)
All-zero documents are dropped (recorded); SeedTopic cannot initialise on them.

Evaluation per arm (pathway topics only): usage, document AUROC of theta[:, d] against
planted activity within the planted type pair (cell_docs: within the sender type) and over
all documents, vocab mass on member features relative to the program's seed features
(uniform baseline n_member / n_seed), pair scores; real-minus-null_local pair deltas.
Differential test: per (program, type pair) one-sided Mann-Whitney theta(arm documents) >
theta(contrast documents), Benjamini-Hochberg over all tests. differential_within_fit
(joint_null, pooled_diff) compares documents scored by the same model;
differential_crossfit_uncalibrated compares two separately trained models (diagnostic only).

Usage:
  python experiments/cellpair/simulate_ccc_directions.py --direction cognate_prior \
      --scenario clean --seed 0 --prog_rate 16 --lib_mean 3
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
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccc_directions as cd  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import (DISK_RADIUS, LAYOUT_PATH, LAYOUT_SAMPLE, LIB_MEAN,  # noqa: E402
                          N_PLANTABLE, N_PROGRAMS, PROG_RATE, SCENARIOS, classification, load_layout,
                          make_db, null_local_edges, signal_strength, simulate, top_k)
from simulate_seedtopic_ccc import simulation_seeds  # noqa: E402

logger = logging.getLogger("simulate_ccc_directions")
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results_sim_directions"
DIRECTIONS = ["canonical", "coexpr_filter", "cognate_prior", "pair_features", "gated_prior",
              "cell_docs", "background", "joint_null", "pooled_diff"]
CONTRAST_DIRECTIONS = ("joint_null", "pooled_diff")
REALISM = {"lognormal_sigma": 1.5, "complex_frac": 0.3, "typepair_factor": 4.0}
MIN_GROUP_DOCS = 30
FDR = 0.05


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


class Sim:
    """Simulated data plus the feature/seed spaces shared by all arms."""

    def __init__(self, args):
        self.coords, self.ct, self.ct_names = load_layout()
        self.A_L, self.A_R, self.member, self.mask = make_db(np.random.default_rng(args.seed))
        if (self.A_L.sum(0) != 1).any() or (self.A_R.sum(0) != 1).any():
            raise ValueError("simulated pairs must be single-gene ligand and receptor")
        self.L, self.R, self.src, self.dst, _, self.truth = simulate(
            self.coords, self.ct, self.ct_names, self.A_L, self.A_R, self.member,
            SCENARIOS[args.scenario], args.seed, prog_rate=args.prog_rate,
            disk_radius=args.disk_radius, lib_mean=args.lib_mean,
            realism=REALISM if args.realistic else None)
        self.seeds, self.lig_units, self.rec_units = simulation_seeds(self.A_L, self.A_R,
                                                                      self.mask)
        self.gene_feats = st.feature_names(self.lig_units, self.rec_units)
        st.check_seeds(self.seeds, self.gene_feats)
        self.lig = self.A_L.argmax(0)
        self.rec = self.A_R.argmax(0)
        self.pair_names = [f"l{a}_r{b}" for a, b in zip(self.lig, self.rec)]
        self.seeded_pairs = np.flatnonzero(self.mask.any(0))
        self.nT = len(self.ct_names)


def arm_documents(sim: Sim, dst_arm: np.ndarray, direction: str) -> dict:
    """Documents, features, seeds and truth for one arm (before the prior)."""
    src, ct, N = sim.src, sim.ct, len(sim.coords)
    tp = sim.truth["type_pairs"]
    gate = st.coexpressed_edges(sim.L, sim.R, src, dst_arm, sim.A_L, sim.A_R, sim.seeded_pairs)
    if direction == "cell_docs":
        Y = cd.cell_documents(sim.L, sim.R, src, dst_arm, N)
        act = np.stack([np.bincount(src[sim.truth["edge_active"][:, d]], minlength=N) > 0
                        for d in range(N_PROGRAMS)], axis=1)
        in_tp = np.stack([ct == tp[d][0] for d in range(N_PROGRAMS)], axis=1)
        group = ct.copy()
        planted_group = {d: tp[d][0] for d in range(N_PROGRAMS)}
        doc_gate = np.bincount(src[gate], minlength=N) > 0
    else:
        if direction == "pair_features":
            Y = cd.pair_documents(sim.L, sim.R, src, dst_arm, sim.A_L, sim.A_R,
                                  np.arange(sim.A_L.shape[1])).toarray()
        else:
            Y = st.edge_documents(sim.L, sim.R, src, dst_arm)
        act = sim.truth["edge_active"]
        in_tp = np.stack([(ct[src] == tp[d][0]) & (ct[dst_arm] == tp[d][1])
                          for d in range(N_PROGRAMS)], axis=1)
        group = ct[src] * sim.nT + ct[dst_arm]
        planted_group = {d: tp[d][0] * sim.nT + tp[d][1] for d in range(N_PROGRAMS)}
        doc_gate = gate
    if direction == "pair_features":
        feats = cd.pair_feature_names(sim.pair_names, range(sim.A_L.shape[1]))
        seeds, kind = cd.pair_seeds(sim.seeds, sim.pair_names), "pairs"
    else:
        feats, seeds, kind = sim.gene_feats, sim.seeds, "genes"
    keep = Y.sum(1) > 0
    n_zero = int((~keep).sum())
    if direction == "coexpr_filter":
        keep &= doc_gate
    return {"Y": Y[keep], "feats": feats, "seeds": seeds, "kind": kind,
            "src": src[keep] if direction != "cell_docs" else np.flatnonzero(keep),
            "dst": dst_arm[keep] if direction != "cell_docs" else None,
            "gate": doc_gate[keep], "act": act[keep], "in_tp": in_tp[keep],
            "group": group[keep], "planted_group": planted_group,
            "n_docs_total": int(len(keep)), "n_zero_dropped": n_zero,
            "n_kept": int(keep.sum())}


def arm_fit(sim: Sim, docs: dict, direction: str, n_background: int, out_dir: Path, args,
            contrast: dict | None = None) -> dict:
    Y, feats, seeds, kind = docs["Y"], docs["feats"], docs["seeds"], docs["kind"]
    B = 0
    if direction == "cognate_prior":
        prior = cd.cognate_prior(sim.L, sim.R, docs["src"], docs["dst"], sim.A_L, sim.A_R, seeds)
    elif direction == "gated_prior":
        prior = cd.gated_prior(st.topic_prior(Y, feats, seeds), docs["gate"])
    elif direction == "background":
        B = n_background
        prior = cd.background_prior(st.topic_prior(Y, feats, seeds), docs["gate"], B)
    elif direction in ("joint_null", "pooled_diff"):
        Yc = contrast["Y"]
        Ys = cd.stack_documents(Y, Yc)
        if direction == "joint_null":
            B = n_background
            p_real = cd.background_prior(st.topic_prior(Y, feats, seeds), docs["gate"], B)
            p_con = cd.background_only_prior(len(Yc), len(seeds), B)
            pr = np.concatenate([p_real, p_con])
        else:
            pr = st.topic_prior(Ys, feats, seeds)
        out = cd.fit(Ys, feats, seeds, out_dir, kind=kind, prior=pr, n_background=B,
                     device=args.device, n_epochs=args.n_epochs)
        n = len(Y)
        out["theta_contrast"] = out["theta"][n:]
        out["theta"] = out["theta"][:n]
        out["prior"] = out["prior"][:n]
        out["n_contrast_docs"] = int(len(Yc))
        return out
    else:
        prior = None
    return cd.fit(Y, feats, seeds, out_dir, kind=kind, prior=prior, n_background=B,
                  device=args.device, n_epochs=args.n_epochs)


def feature_index(sim: Sim, kind: str, pairs: np.ndarray) -> np.ndarray:
    if kind == "pairs":
        return np.asarray(pairs)
    n_l = sim.A_L.shape[0]
    return np.r_[np.unique(sim.lig[pairs]), n_l + np.unique(sim.rec[pairs])]


def program_metrics(sim: Sim, docs: dict, out: dict) -> list[dict]:
    K = out["n_pathway_topics"]
    rows = []
    for d in range(N_PROGRAMS):
        seed_idx = feature_index(sim, docs["kind"], np.flatnonzero(sim.mask[d]))
        mem_idx = feature_index(sim, docs["kind"], np.flatnonzero(sim.member[d]))
        v = out["vocab"][d]
        seed_mass = float(v[seed_idx].sum())
        th, act, in_tp = out["theta"][:, d], docs["act"][:, d], docs["in_tp"][:, d]
        a_tp = (roc_auc_score(act[in_tp], th[in_tp]) if 0 < act[in_tp].sum() < in_tp.sum()
                else float("nan"))
        a_all = roc_auc_score(act, th) if 0 < act.sum() < len(act) else float("nan")
        rows.append({"program": d, "planted": d in sim.truth["planted_programs"],
                     "usage": float(th.mean()), "edge_auroc_within_type_pair": float(a_tp),
                     "edge_auroc_all_edges": float(a_all), "vocab_seed_mass": seed_mass,
                     "member_share": float(v[mem_idx].sum() / max(seed_mass, 1e-12)),
                     "member_share_uniform": len(mem_idx) / len(seed_idx),
                     "n_active_docs": int(act.sum())})
    assert K == N_PROGRAMS
    return rows


def pair_scores(sim: Sim, kind: str, out: dict) -> np.ndarray:
    usage = out["theta"][:, :N_PROGRAMS].mean(0)
    v = out["vocab"]
    n_l = sim.A_L.shape[0]
    score = np.zeros(sim.mask.shape[1])
    for d in range(N_PROGRAMS):
        p = np.flatnonzero(sim.mask[d])
        w = v[d, p] if kind == "pairs" else np.sqrt(v[d, sim.lig[p]] * v[d, n_l + sim.rec[p]])
        score[p] += usage[d] * w
    return score


def differential(sim: Sim, docs_r: dict, theta_r: np.ndarray, groups_n: np.ndarray,
                 theta_n: np.ndarray) -> dict:
    """3a: per (program, group) one-sided Mann-Whitney theta(docs_r) > theta(other docs),
    BH over tests."""
    tests = []
    for d in range(N_PROGRAMS):
        for g in np.intersect1d(np.unique(docs_r["group"]), np.unique(groups_n)):
            a = theta_r[docs_r["group"] == g, d]
            b = theta_n[groups_n == g, d]
            if len(a) < MIN_GROUP_DOCS or len(b) < MIN_GROUP_DOCS:
                continue
            p = mannwhitneyu(a, b, alternative="greater").pvalue
            tests.append((d, int(g), float(p)))
    if not tests:
        return {"n_tests": 0}
    q = bh(np.array([t[2] for t in tests]))
    planted = {(d, docs_r["planted_group"][d]) for d in sim.truth["planted_programs"]}
    called = {(d, g) for (d, g, _), qq in zip(tests, q) if qq < FDR}
    tested = {(d, g) for d, g, _ in tests}
    n_pl = len(planted & tested)
    return {"n_tests": len(tests), "n_calls": len(called),
            "n_planted_tested": n_pl,
            "planted_recall": (len(called & planted) / n_pl) if n_pl else float("nan"),
            "n_false_calls": len(called - planted),
            "fdp": (len(called - planted) / len(called)) if called else 0.0,
            "false_calls_on_decoy_programs": sum(1 for d, _ in called - planted
                                                 if d >= N_PLANTABLE)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direction", choices=DIRECTIONS, required=True)
    ap.add_argument("--n_background", type=int, default=2)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, required=True, help="simulation seed")
    ap.add_argument("--prog_rate", type=float, default=PROG_RATE)
    ap.add_argument("--disk_radius", type=float, default=DISK_RADIUS)
    ap.add_argument("--lib_mean", type=float, default=LIB_MEAN)
    ap.add_argument("--realistic", action="store_true", help=f"simulator realism {REALISM}")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n_epochs", type=int, default=st.CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    B = args.n_background if args.direction in ("background", "joint_null") else 0
    run_dir = (args.out_dir / (args.tag or args.direction) / args.scenario / f"seed{args.seed}")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    sim = Sim(args)
    nl_dst, _, nl_rep = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, args.seed)
    arms = {"real": sim.dst, "null_local": nl_dst}
    contrast_seeds = {"real": args.seed + 1000, "null_local": args.seed + 2000}
    logger.info("Start direction=%s B=%d %s seed=%d prog_rate=%g lib_mean=%g realistic=%s: "
                "cells=%d edges=%d active=%s null_local_repair=%s git=%s canonical=%s",
                args.direction, B, args.scenario, args.seed, args.prog_rate, args.lib_mean,
                args.realistic, len(sim.coords), len(sim.src),
                sim.truth["edge_active"].sum(0).tolist(), nl_rep, git_commit(), st.CANONICAL)

    docs, outs, doc_stats, diff_within = {}, {}, {}, {}
    for es, d_ in arms.items():
        (run_dir / es).mkdir()
        docs[es] = arm_documents(sim, d_, args.direction)
        contrast = None
        if args.direction in CONTRAST_DIRECTIONS:
            c_dst, _, _ = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst,
                                           contrast_seeds[es])
            contrast = arm_documents(sim, c_dst, args.direction)
        outs[es] = arm_fit(sim, docs[es], args.direction, B, run_dir / es, args, contrast)
        if contrast is not None:
            diff_within[es] = differential(sim, docs[es], outs[es]["theta"],
                                           contrast["group"], outs[es]["theta_contrast"])
        act_any = docs[es]["act"].any(1)
        doc_stats[es] = {k: docs[es][k] for k in ("n_docs_total", "n_zero_dropped", "n_kept")}
        doc_stats[es].update({"frac_gate": float(docs[es]["gate"].mean()),
                              "active_frac": float(act_any.mean()),
                              "active_frac_gated": (float(act_any[docs[es]["gate"]].mean())
                                                    if docs[es]["gate"].any() else float("nan")),
                              "background_usage": (float(outs[es]["theta"][:, N_PROGRAMS:]
                                                         .sum(1).mean()) if B else 0.0),
                              "dummy_features": outs[es]["dummy_features"],
                              "dummy_vocab_mass": outs[es]["dummy_vocab_mass"]})
        if args.direction in CONTRAST_DIRECTIONS:
            doc_stats[es]["contrast_pathway_usage"] = float(
                outs[es]["theta_contrast"][:, :N_PROGRAMS].sum(1).mean())
        np.save(run_dir / es / "theta_usage.npy", outs[es]["theta"].mean(0))
        np.save(run_dir / es / "vocab.npy", outs[es]["vocab"])

    kind = docs["real"]["kind"]
    planted_pair = (sim.member[sim.truth["planted_programs"]].any(0)
                    if sim.truth["planted_programs"] else np.zeros(sim.member.shape[1], bool))
    seeded = sim.mask.any(0)
    lab = planted_pair[seeded]
    k_true = int(lab.sum())
    sc_r = pair_scores(sim, kind, outs["real"])[seeded]
    sc_n = pair_scores(sim, kind, outs["null_local"])[seeded]
    delta = sc_r - sc_n
    u_r = outs["real"]["theta"][:, :N_PROGRAMS].mean(0)
    u_n = outs["null_local"]["theta"][:, :N_PROGRAMS].mean(0)
    result = {
        "method": "SeedTopic-CCC direction", "direction": args.direction, "n_background": B,
        "scenario": args.scenario, "scenario_spec": SCENARIOS[args.scenario],
        "sim_seed": args.seed, "tag": args.tag, "prog_rate": args.prog_rate,
        "disk_radius": args.disk_radius, "lib_mean": args.lib_mean,
        "realistic": args.realistic, "realism": REALISM if args.realistic else None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
        "layout": {"path": str(LAYOUT_PATH), "sample": LAYOUT_SAMPLE,
                   "n_cells": len(sim.coords), "cell_types": sim.ct_names},
        "n_edges": int(len(sim.src)), "n_features": len(docs["real"]["feats"]),
        "feature_kind": kind, "canonical": {k: str(v) for k, v in st.CANONICAL.items()},
        "n_epochs": args.n_epochs, "null_local_repair": nl_rep,
        "contrast_null_seeds": (contrast_seeds if args.direction in CONTRAST_DIRECTIONS
                                else None),
        "doc_stats": doc_stats,
        "mean_count_per_unit": {"L": float(sim.L.mean()), "R": float(sim.R.mean())},
        "n_active_edges": sim.truth["edge_active"].sum(0).tolist(),
        "signal_strength": signal_strength(sim.L, sim.R, sim.src, sim.dst, sim.truth,
                                           sim.member, sim.A_L, sim.A_R, sim.ct),
        "programs_real": program_metrics(sim, docs["real"], outs["real"]),
        "programs_null_local": program_metrics(sim, docs["null_local"], outs["null_local"]),
        "delta_usage_real_minus_null_local": (u_r - u_n).tolist(),
        "differential_crossfit_uncalibrated": differential(
            sim, docs["real"], outs["real"]["theta"], docs["null_local"]["group"],
            outs["null_local"]["theta"]),
        "differential_within_fit": diff_within or None,
        "n_seeded_pairs": int(seeded.sum()), "pair_base_rate": float(lab.mean()),
        "pairs_real_score_topk": classification(sc_r, lab, top_k(sc_r, k_true)),
        "pairs_delta_topk": classification(delta, lab, top_k(delta, k_true)),
        "pairs_delta_gt0": classification(delta, lab, delta > 0),
        "pair_delta_planted_mean": float(delta[lab].mean()) if lab.any() else float("nan"),
        "pair_delta_unplanted_mean": float(delta[~lab].mean()),
        "pair_delta_unplanted_max": float(delta[~lab].max()),
        "packages": {p: version(p) for p in ["torch", "numpy", "scikit-learn", "anndata",
                                             "scipy"]},
        "runtime_s": round(time.time() - t0, 1),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1))
    logger.info("Done direction=%s %s seed=%d prog_rate=%g lib=%g runtime=%.0fs", args.direction,
                args.scenario, args.seed, args.prog_rate, args.lib_mean, result["runtime_s"])


if __name__ == "__main__":
    main()
