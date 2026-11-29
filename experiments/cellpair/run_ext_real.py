"""Round-1/2 extensions (libcap, libcap_contrastive) vs canonical on a real dataset.

Documents, modelled mask, training subsample, outputs and contrast nulls are those of
run_directions_real.py (direction "canonical" documents: non-zero sender-L / receiver-R
edge documents). Every config, canonical included, is fitted with
ccc_ext_real.fit_ext_subset (train on <= --max_train_docs modelled documents, infer all),
so configs differ only in the ext options and background topics.

Configs (definitions from simulate_ccc_ext.EXTENSIONS):
  canonical            ext {} , B=0  (canonical SeedTopic loss/alpha)
  libcap               alpha_i = min(canonical alpha, seed-feature counts), B=0
  libcap_contrastive   libcap + contrastive loss vs a further null_local draw, B=2

Outputs: results_ccc/seedtopicext_<config>/<tag>/<edge_set>/ (pair-model layout; read by
validate_programs.py / nichenet_targets.py with --model_prefix seedtopicext
--objectives <configs>, and by real_pair_scores.py).

Usage:
  python experiments/cellpair/run_ext_real.py --tag hcc_pd1 --config libcap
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccc_directions as cd  # noqa: E402
import ccc_ext_real as cer  # noqa: E402
import run_directions_real as rdr  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc_ext import EXTENSIONS  # noqa: E402

logger = logging.getLogger("run_ext_real")
CONFIGS = {"canonical": {"B": 0, "ext": {}},
           "libcap": {"B": EXTENSIONS["libcap"]["B"], "ext": EXTENSIONS["libcap"]["ext"]},
           "libcap_contrastive": {"B": EXTENSIONS["libcap_contrastive"]["B"],
                                  "ext": EXTENSIONS["libcap_contrastive"]["ext"]}}
PREFIX = "seedtopicext"


def contrast_partner(m: np.ndarray, mc: np.ndarray) -> np.ndarray:
    """Per modelled real document, the row of the same edge index among the modelled contrast
    documents (-1 when that contrast document is unmodelled)."""
    row = np.full(len(mc), -1, dtype=np.int64)
    row[mc] = np.arange(int(mc.sum()))
    return row[m]


def fit_config(data: rdr.Data, docs: dict, cfg: dict, out_dir: Path, args, order: np.ndarray,
               contrast: dict | None) -> dict:
    m = docs["modelled"]
    Y, feats, seeds = docs["Y"][m], docs["feats"], docs["seeds"]
    B, ext = cfg["B"], cfg["ext"]
    prior = (cd.background_prior(st.topic_prior(Y, feats, seeds), docs["gate"][m], B)
             if B else None)
    kw = {}
    if contrast is not None:
        mc = contrast["modelled"]
        kw["Y_partner"], kw["partner"] = contrast["Y"][mc], contrast_partner(m, mc)
    tr = rdr.train_indices(order, m, args.max_train_docs)
    out = cer.fit_ext_subset(Y, feats, seeds, out_dir, ext=ext, prior=prior, n_background=B,
                             train_idx=tr, device=args.device, n_epochs=args.n_epochs, **kw)
    if contrast is not None:
        out["contrast_partner_frac"] = float((kw["partner"] >= 0).mean())
        out["contrast_partner_frac_train"] = float((kw["partner"][tr] >= 0).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--max_train_docs", type=int, default=rdr.MAX_TRAIN_DOCS)
    ap.add_argument("--edge_sets", nargs="+", default=list(rdr.EDGE_SETS),
                    choices=list(rdr.EDGE_SETS))
    ap.add_argument("--n_epochs", type=int, default=st.CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=rdr.RES)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = CONFIGS[args.config]
    data = rdr.Data(args.tag)
    order = np.random.default_rng(rdr.TRAIN_SEED).permutation(len(data.src))
    seeds_md5 = hashlib.md5(data.seeds_path.read_bytes()).hexdigest()
    logger.info("Start %s config=%s %s: cells=%d edges=%d feats=%d topics=%d seeds_md5=%s "
                "max_train=%d n_epochs=%d git=%s canonical=%s", args.tag, args.config, cfg,
                data.n_cells, len(data.src), len(data.gene_feats), len(data.topic_names),
                seeds_md5, args.max_train_docs, args.n_epochs, git_commit(), st.CANONICAL)

    for es in args.edge_sets:
        t0 = time.time()
        run_dir = args.out_root / f"{PREFIX}_{args.config}" / args.tag / es
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        dst = data.z[rdr.EDGE_SETS[es]]
        dist = data.z["dist" if es == "real" else f"{es}_dist"]
        docs = rdr.documents(data, dst, "canonical")
        contrast, c_info = None, None
        if cfg["ext"].get("loss", "none") in ("contrastive", "contrastive_sparse_gate"):
            c_dst, c_info = data.contrast_dst(es)
            contrast = rdr.documents(data, c_dst, "canonical")
        logger.info("%s %s: docs=%d zero=%d gate=%d modelled=%d%s", args.tag, es,
                    docs["n_docs"], docs["n_zero"], docs["n_gate"], docs["n_modelled"],
                    f" contrast_modelled={contrast['n_modelled']}" if contrast else "")
        out = fit_config(data, docs, cfg, run_dir / "model", args, order, contrast)
        K = out["n_pathway_topics"]
        if out["topic_names"][:K] != data.topic_names:
            raise RuntimeError("topic order differs from the seed topic_index order")
        theta_e = rdr.edge_usage(data, "canonical", docs, out["theta"], K, dst)
        psi = rdr.program_pairs(data, docs["kind"], out["vocab"], docs["feats"])
        rdr.write_outputs(data, es, dst, dist, theta_e, psi, run_dir)
        np.savez_compressed(run_dir / "extra.npz", modelled=docs["modelled"], gate=docs["gate"],
                            background_mass=out["theta"][:, K:].sum(1).astype(np.float32),
                            vocab=out["vocab"].astype(np.float32))
        (run_dir / "result.json").write_text(json.dumps({
            "objective": args.config, "config": cfg, "ext_resolved": out["ext"],
            "edge_set": es, "length_scale": None, "dataset": args.tag,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
            "edges_path": str(data.path), "seeds_path": str(data.seeds_path),
            "seeds_md5": seeds_md5, "canonical": st.CANONICAL,
            "max_train_docs": args.max_train_docs, "train_seed": rdr.TRAIN_SEED,
            "n_train": out["n_train"], "n_epochs": args.n_epochs,
            "n_cells": data.n_cells, "n_edges": int(len(data.src)),
            "n_features": len(docs["feats"]), "kind": docs["kind"],
            "doc_stats": {k: docs[k] for k in ("n_docs", "n_zero", "n_gate", "n_modelled")},
            "contrast": None if contrast is None else {
                **c_info, "n_modelled": contrast["n_modelled"],
                "partner_frac": out["contrast_partner_frac"],
                "partner_frac_train": out["contrast_partner_frac_train"]},
            "alpha_stats": out["alpha_stats"], "final_losses": out["final_losses"],
            "topic_names": out["topic_names"], "rep_shape": out["rep_shape"],
            "dummy_features": out["dummy_features"], "dummy_vocab_mass": out["dummy_vocab_mass"],
            "mean_theta_modelled": out["theta"].mean(0).tolist(),
            "packages": {p: version(p) for p in ("numpy", "torch", "pyro-ppl", "scanpy")},
            "runtime_s": round(time.time() - t0, 1)}, indent=1))
        logger.info("%s %s done in %.0fs: mean theta %s", args.tag, es, time.time() - t0,
                    np.round(out["theta"].mean(0), 3).tolist())


if __name__ == "__main__":
    main()
