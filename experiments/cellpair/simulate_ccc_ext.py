"""Simulation runs for the SeedTopic-CCC extensions (ccc_ext; NOT canonical SeedTopic).

Same simulation, arms (real kNN edges vs null_local), evaluation and result.json keys as
simulate_ccc_directions.py (summarize_directions.py and active_doc_usage.py work unchanged);
the fit is ccc_ext.fit_ext with the extension's options:

  libcap               canonical edge documents, alpha = min(canonical alpha, n counts)
  libcap_log1p         + PCA(log1p counts) representation
  libcap_hybrid        documents [L_src ; R_dst ; min(L_src, R_dst) per LR pair], each pathway
                       seeds its ligands, receptors and pairs
  libcap_poe           product-of-experts encoder: sender ligands | receiver receptors
  libcap_contrastive   2 background topics (2b prior) + contrastive loss against the matched
                       null documents (null_local edges with a further null seed, as joint_null)
  libcap_sparsegate    2 background topics (2b prior) + Beta(1, 9) penalty on pathway mass
  libcap_response      receiver-response documents [L_src ; R_dst ; T_dst] (simulate_response)
  libcap_poe_response  response documents, PoE: sender ligands | receiver receptors + targets
  libcap_contrastive_sparsegate  libcap_contrastive + the sparse-gate penalty
  libcap_contrastive_response    libcap_contrastive on response documents (contrast documents
                                 are response documents of the further-null edges)
  libcap_contrastive_lam0p3 / _lam3  libcap_contrastive with lam 0.3 / 3 (one lam is chosen
                                 for all depths by average rank)

Usage:
  python experiments/cellpair/simulate_ccc_ext.py --ext libcap_poe --scenario clean \
      --seed 0 --prog_rate 16 --lib_mean 3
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccc_directions as cd  # noqa: E402
import ccc_ext as ce  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
import simulate_ccc_directions as sd  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import (DISK_RADIUS, LAYOUT_PATH, LAYOUT_SAMPLE, LIB_MEAN, N_PROGRAMS,  # noqa: E402
                          PROG_RATE, SCENARIOS, classification, null_local_edges,
                          signal_strength, top_k)

logger = logging.getLogger("simulate_ccc_ext")
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results_sim_ext"
LIBCAP = {"alpha": "libcap"}
EXTENSIONS = {
    "libcap": {"docs": "canonical", "B": 0, "ext": LIBCAP},
    "libcap_log1p": {"docs": "canonical", "B": 0, "ext": {**LIBCAP, "rep": "log1p_pca"}},
    "libcap_hybrid": {"docs": "hybrid", "B": 0, "ext": LIBCAP},
    "libcap_poe": {"docs": "canonical", "B": 0, "ext": {**LIBCAP, "encoder": "poe"}},
    "libcap_contrastive": {"docs": "canonical", "B": 2,
                           "ext": {**LIBCAP, "loss": "contrastive"}},
    "libcap_sparsegate": {"docs": "canonical", "B": 2,
                          "ext": {**LIBCAP, "loss": "sparse_gate"}},
    "libcap_response": {"docs": "response", "B": 0, "ext": LIBCAP},
    "libcap_poe_response": {"docs": "response", "B": 0, "ext": {**LIBCAP, "encoder": "poe"}},
    "libcap_contrastive_sparsegate": {"docs": "canonical", "B": 2,
                                      "ext": {**LIBCAP, "loss": "contrastive_sparse_gate"}},
    "libcap_contrastive_response": {"docs": "response", "B": 2,
                                    "ext": {**LIBCAP, "loss": "contrastive"}},
    "libcap_contrastive_lam0p3": {"docs": "canonical", "B": 2,
                                  "ext": {**LIBCAP, "loss": "contrastive", "lam": 0.3}},
    "libcap_contrastive_lam3": {"docs": "canonical", "B": 2,
                                "ext": {**LIBCAP, "loss": "contrastive", "lam": 3.0}},
}
CONTRAST_SEED_OFFSET = {"real": 1000, "null_local": 2000}


def edge_keep(Y: np.ndarray) -> np.ndarray:
    return np.asarray(Y.sum(1)).ravel() > 0


def build_docs(sim, rs, dst: np.ndarray, kind: str) -> tuple[dict, np.ndarray]:
    """(docs, kept edge indices). canonical / response via the existing arm_documents;
    hybrid = canonical documents plus pair columns (same kept documents: a pair count is
    nonzero only if its ligand and receptor counts are)."""
    if kind == "response":
        import simulate_response as sr
        docs = sr.arm_documents(rs, dst, "response")
        Y = np.concatenate([st.edge_documents(sim.L, sim.R, sim.src, dst), rs.T[dst]], axis=1)
    else:
        docs = sd.arm_documents(sim, dst, "canonical")
        Y = st.edge_documents(sim.L, sim.R, sim.src, dst)
    keep = edge_keep(Y)
    if int(keep.sum()) != docs["n_kept"]:
        raise RuntimeError("kept documents differ from arm_documents")
    if kind == "hybrid":
        P = cd.pair_documents(sim.L, sim.R, sim.src, dst, sim.A_L, sim.A_R,
                              np.arange(sim.A_L.shape[1])).toarray()[keep]
        pf = cd.pair_feature_names(sim.pair_names, range(sim.A_L.shape[1]))
        ps = cd.pair_seeds(sim.seeds, sim.pair_names)
        docs = {**docs, "Y": np.concatenate([docs["Y"], P], axis=1),
                "feats": list(docs["feats"]) + pf,
                "seeds": {n: {"topic_index": r["topic_index"], "pairs": list(r["pairs"]),
                              "features": list(r["features"]) + ps[n]["features"]}
                          for n, r in docs["seeds"].items()}}
    return docs, np.flatnonzero(keep)


def poe_blocks(docs: dict) -> list[np.ndarray]:
    f = docs["feats"]
    send = np.array([i for i, x in enumerate(f) if x.startswith("L:")])
    recv = np.array([i for i, x in enumerate(f) if not x.startswith("L:")])
    if len(send) == 0 or len(recv) == 0 or len(send) + len(recv) != len(f):
        raise ValueError("PoE blocks need sender (L:) and receiver features")
    return [send, recv]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ext", choices=list(EXTENSIONS), required=True)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, required=True, help="simulation seed")
    ap.add_argument("--prog_rate", type=float, default=PROG_RATE)
    ap.add_argument("--disk_radius", type=float, default=DISK_RADIUS)
    ap.add_argument("--lib_mean", type=float, default=LIB_MEAN)
    ap.add_argument("--realistic", action="store_true", help=f"simulator realism {sd.REALISM}")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n_epochs", type=int, default=st.CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.edge_frac, args.target_rate, args.target_lib = 1.0, None, None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    spec = EXTENSIONS[args.ext]
    e = ce.resolve_ext(spec["ext"])
    B = spec["B"]
    run_dir = args.out_dir / (args.tag or args.ext) / args.scenario / f"seed{args.seed}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    rs = None
    if spec["docs"] == "response":
        import simulate_response as sr
        rs = sr.ResponseSim(args)
        sim = rs.base
    else:
        sim = sd.Sim(args)
    nl_dst, _, nl_rep = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, args.seed)
    arms = {"real": sim.dst, "null_local": nl_dst}
    logger.info("Start ext=%s spec=%s %s seed=%d prog_rate=%g lib_mean=%g realistic=%s: "
                "cells=%d edges=%d active=%s null_local_repair=%s git=%s canonical=%s",
                args.ext, spec, args.scenario, args.seed, args.prog_rate, args.lib_mean,
                args.realistic, len(sim.coords), len(sim.src),
                sim.truth["edge_active"].sum(0).tolist(), nl_rep, git_commit(), st.CANONICAL)

    docs, outs, doc_stats = {}, {}, {}
    for es, dst in arms.items():
        (run_dir / es).mkdir()
        docs[es], kept = build_docs(sim, rs, dst, spec["docs"])
        d = docs[es]
        prior = None
        if B:
            prior = cd.background_prior(st.topic_prior(d["Y"], d["feats"], d["seeds"]),
                                        d["gate"], B)
        kw = {}
        if e["encoder"] == "poe":
            kw["blocks"] = poe_blocks(d)
        if ce.uses_contrast(e):
            c_dst, _, _ = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst,
                                           args.seed + CONTRAST_SEED_OFFSET[es])
            cdocs, c_kept = build_docs(sim, rs, c_dst, spec["docs"])
            row = np.full(len(sim.src), -1, dtype=np.int64)
            row[c_kept] = np.arange(len(c_kept))
            kw["Y_partner"], kw["partner"] = cdocs["Y"], row[kept]
            doc_stats.setdefault(es, {})["contrast_partner_frac"] = float(
                (kw["partner"] >= 0).mean())
        outs[es] = ce.fit_ext(d["Y"], d["feats"], d["seeds"], run_dir / es, ext=e, prior=prior,
                              n_background=B, device=args.device, n_epochs=args.n_epochs, **kw)
        act_any = d["act"].any(1)
        doc_stats.setdefault(es, {}).update(
            {k: d[k] for k in ("n_docs_total", "n_zero_dropped", "n_kept")})
        doc_stats[es].update({
            "frac_gate": float(d["gate"].mean()), "active_frac": float(act_any.mean()),
            "active_frac_gated": (float(act_any[d["gate"]].mean()) if d["gate"].any()
                                  else float("nan")),
            "background_usage": (float(outs[es]["theta"][:, N_PROGRAMS:].sum(1).mean())
                                 if B else 0.0),
            "dummy_features": outs[es]["dummy_features"],
            "dummy_vocab_mass": outs[es]["dummy_vocab_mass"],
            "alpha_stats": outs[es]["alpha_stats"], "final_losses": outs[es]["final_losses"],
            "theta_sd_mean": float(outs[es]["theta"][:, :N_PROGRAMS].std(0).mean())})
        np.save(run_dir / es / "theta_usage.npy", outs[es]["theta"].mean(0))
        np.save(run_dir / es / "vocab.npy", outs[es]["vocab"])

    planted_pair = (sim.member[sim.truth["planted_programs"]].any(0)
                    if sim.truth["planted_programs"] else np.zeros(sim.member.shape[1], bool))
    seeded = sim.mask.any(0)
    lab = planted_pair[seeded]
    k_true = int(lab.sum())
    if spec["docs"] == "response":
        import simulate_response as sr
        sc_r = sr.lr_pair_scores(sim, outs["real"])[seeded]
        sc_n = sr.lr_pair_scores(sim, outs["null_local"])[seeded]
        prog = lambda es: sr.program_metrics(rs, docs[es], outs[es], "response")  # noqa: E731
    else:
        sc_r = sd.pair_scores(sim, "genes", outs["real"])[seeded]
        sc_n = sd.pair_scores(sim, "genes", outs["null_local"])[seeded]
        prog = lambda es: sd.program_metrics(sim, docs[es], outs[es])  # noqa: E731
    delta = sc_r - sc_n
    u_r = outs["real"]["theta"][:, :N_PROGRAMS].mean(0)
    u_n = outs["null_local"]["theta"][:, :N_PROGRAMS].mean(0)
    result = {
        "method": "SeedTopic-CCC extension", "direction": args.ext, "n_background": B,
        "extension": {"name": args.ext, "docs": spec["docs"], "B": B, "ext": e,
                      "canonical_seedtopic": False,
                      "poe_splits": outs["real"]["poe_splits"]},
        "doc_direction": "response" if spec["docs"] == "response" else "canonical",
        "response_sim": spec["docs"] == "response",
        "scenario": args.scenario, "scenario_spec": SCENARIOS[args.scenario],
        "sim_seed": args.seed, "tag": args.tag, "prog_rate": args.prog_rate,
        "disk_radius": args.disk_radius, "lib_mean": args.lib_mean,
        "realistic": args.realistic, "realism": sd.REALISM if args.realistic else None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
        "layout": {"path": str(LAYOUT_PATH), "sample": LAYOUT_SAMPLE,
                   "n_cells": len(sim.coords), "cell_types": sim.ct_names},
        "n_edges": int(len(sim.src)), "n_features": len(docs["real"]["feats"]),
        "feature_kind": "genes", "canonical": {k: str(v) for k, v in st.CANONICAL.items()},
        "n_epochs": args.n_epochs, "null_local_repair": nl_rep,
        "contrast_null_seeds": ({es: args.seed + o for es, o in CONTRAST_SEED_OFFSET.items()}
                                if ce.uses_contrast(e) else None),
        "doc_stats": doc_stats,
        "mean_count_per_unit": {"L": float(sim.L.mean()), "R": float(sim.R.mean())},
        "n_active_edges": sim.truth["edge_active"].sum(0).tolist(),
        "signal_strength": signal_strength(sim.L, sim.R, sim.src, sim.dst, sim.truth,
                                           sim.member, sim.A_L, sim.A_R, sim.ct),
        "programs_real": prog("real"), "programs_null_local": prog("null_local"),
        "delta_usage_real_minus_null_local": (u_r - u_n).tolist(),
        "differential_crossfit_uncalibrated": sd.differential(
            sim, docs["real"], outs["real"]["theta"], docs["null_local"]["group"],
            outs["null_local"]["theta"]),
        "differential_within_fit": None,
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
    logger.info("Done ext=%s %s seed=%d prog_rate=%g lib=%g runtime=%.0fs", args.ext,
                args.scenario, args.seed, args.prog_rate, args.lib_mean, result["runtime_s"])


if __name__ == "__main__":
    main()
