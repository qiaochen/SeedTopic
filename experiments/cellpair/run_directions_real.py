"""SeedTopic-CCC improvement directions on a real dataset (results_ccc/edges/<tag>).

Same document, prior and fit construction as simulate_ccc_directions.py, per edge set
(real, null, null_local from edges.npz):

  modelled documents   non-zero documents (and, for coexpr_filter, edges with a detected
                       seeded cognate pair); representation and prior use these only
  training             fixed-seed subsample of <= --max_train_docs modelled documents
                       (one permutation shared by all edge sets); theta is then inferred
                       for every modelled document with the trained encoder
  unmodelled edges     program usage 0
  joint_null /         contrast documents are null_local edges with a further null seed
  pooled_diff          (NULL_LOCAL_SEED + 1000 / 2000 / 3000 for real / null / null_local)

Outputs (pair-model layout, read by validate_programs.py / nichenet_targets.py with
--model_prefix seedtopic --objectives <name>):
  results_ccc/seedtopic_<name>/<tag>/<edge_set>/
    program_lr_pairs.csv.gz   pathway topic x LR pair: share of the topic's mass on each of
                              its seed pairs (gene features: sqrt(v[ligand] v[receptor]);
                              pair features: v[pair]); rows sum to 1
    sender_usage.csv.gz       per cell, mean pathway-topic theta over outgoing edges
    receiver_usage.csv.gz     per cell, mean pathway-topic theta over incoming edges
    edge_topics.csv.gz        src, dst, dist, w_out, w_in, pathway-topic theta per edge
                              (cell_docs: theta of the sender cell)
    extra.npz                 modelled mask, gate, background-topic mass per document
    result.json               provenance, document statistics, fit summary
<name> = direction (+ _B<n> for background / joint_null).

Usage:
  python experiments/cellpair/run_directions_real.py --tag xenium_pf --direction background --n_background 2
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccc_directions as cd  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
from build_edges import git_commit  # noqa: E402
from build_edges_ccc import (NULL_LOCAL_SEED, null_strata, repair_null,  # noqa: E402
                             spatial_blocks, stratified_permutation)
from simulate_ccc_directions import CONTRAST_DIRECTIONS, DIRECTIONS  # noqa: E402

logger = logging.getLogger("run_directions_real")
HERE = Path(__file__).resolve().parent
RES = HERE / "results_ccc"
EDGE_SETS = {"real": "dst", "null": "null_dst", "null_local": "null_local_dst"}
CONTRAST_OFFSET = {"real": 1000, "null": 2000, "null_local": 3000}
MAX_TRAIN_DOCS = 1_000_000
TRAIN_SEED = 0
B_DIRECTIONS = ("background", "joint_null")


def run_name(direction: str, n_background: int) -> str:
    return f"{direction}_B{n_background}" if direction in B_DIRECTIONS else direction


class Data:
    def __init__(self, tag: str):
        self.tag = tag
        self.path = RES / "edges" / tag / "edges.npz"
        self.seeds_path = RES / "edges" / tag / "seeds_F1.json"
        z = np.load(self.path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.L, self.R = self.z["L"], self.z["R"]
        self.A_L, self.A_R = self.z["A_L"], self.z["A_R"]
        self.src = self.z["src"]
        self.ct, self.sample = self.z["celltype"], self.z["sample"]
        self.n_cells = len(self.ct)
        self.pair_names = [str(p) for p in self.z["pair_names"]]
        if (self.A_L.sum(0) != 1).any() or (self.A_R.sum(0) != 1).any():
            raise ValueError(f"{tag}: every pair needs exactly one ligand and one receptor unit")
        self.lig, self.rec = self.A_L.argmax(0), self.A_R.argmax(0)
        self.seeds = json.loads(self.seeds_path.read_text())
        self.gene_feats = st.feature_names(self.z["ligand_units"], self.z["receptor_units"])
        self.topic_names = st.check_seeds(self.seeds, self.gene_feats)
        self.seeded_pairs = np.array(sorted({int(p) for r in self.seeds.values()
                                             for p in r["pairs"]}))
        for n, r in self.seeds.items():
            want = {f"L:{self.z['ligand_units'][self.lig[p]]}" for p in r["pairs"]} | \
                   {f"R:{self.z['receptor_units'][self.rec[p]]}" for p in r["pairs"]}
            if want != set(r["features"]):
                raise ValueError(f"{tag}: seed {n} features differ from its pairs' units")

    def contrast_dst(self, es: str) -> tuple[np.ndarray, dict]:
        """Another null_local draw (same strata as build_edges_ccc) for the contrast arm."""
        if self.tag.startswith("finest"):
            raise NotImplementedError("contrast nulls need the FineST parent groups")
        dst, dist, coords = self.z["dst"], self.z["dist"], self.z["coords"]
        med = {s: float(np.median(dist[self.sample[self.src] == s]))
               for s in np.unique(self.sample)}
        strata = null_strata(dst, self.sample, self.ct, spatial_blocks(coords, self.sample, med))
        seed = NULL_LOCAL_SEED + CONTRAST_OFFSET[es]
        out, rep = repair_null(self.src, stratified_permutation(dst, strata, seed), strata,
                               None, seed)
        assert np.array_equal(self.ct[out], self.ct[dst])
        return out, {"seed": seed, "repair": rep}


def documents(data: Data, dst: np.ndarray, direction: str) -> dict:
    """All documents of one edge set, the modelled mask and the seeded-pair gate."""
    src = data.src
    gate = st.coexpressed_edges(data.L, data.R, src, dst, data.A_L, data.A_R, data.seeded_pairs)
    if direction == "cell_docs":
        Y = cd.cell_documents(data.L, data.R, src, dst, data.n_cells)
        gate = np.bincount(src[gate], minlength=data.n_cells) > 0
        d_src, d_dst = np.arange(data.n_cells), None
    else:
        if direction == "pair_features":
            Y = cd.pair_documents(data.L, data.R, src, dst, data.A_L, data.A_R,
                                  np.arange(len(data.pair_names))).toarray()
        else:
            Y = st.edge_documents(data.L, data.R, src, dst)
        d_src, d_dst = src, dst
    if direction == "pair_features":
        feats = cd.pair_feature_names(data.pair_names, range(len(data.pair_names)))
        seeds, kind = cd.pair_seeds(data.seeds, data.pair_names), "pairs"
    else:
        feats, seeds, kind = data.gene_feats, data.seeds, "genes"
    nonzero = Y.sum(1) > 0
    modelled = nonzero & gate if direction == "coexpr_filter" else nonzero
    return {"Y": Y, "feats": feats, "seeds": seeds, "kind": kind, "src": d_src, "dst": d_dst,
            "gate": gate, "modelled": modelled, "n_docs": int(len(Y)),
            "n_zero": int((~nonzero).sum()), "n_gate": int(gate.sum()),
            "n_modelled": int(modelled.sum())}


def train_indices(order: np.ndarray, eligible: np.ndarray, max_docs: int) -> np.ndarray:
    """First max_docs eligible documents in a fixed random order, as positions within the
    eligible subset (sorted)."""
    pos = np.full(len(eligible), -1)
    pos[eligible] = np.arange(int(eligible.sum()))
    picked = order[eligible[order]][:max_docs]
    return np.sort(pos[picked])


def fit_arm(data: Data, docs: dict, direction: str, B: int, out_dir: Path, args,
            order: np.ndarray, contrast: dict | None) -> dict:
    m = docs["modelled"]
    Y, feats, seeds, kind = docs["Y"][m], docs["feats"], docs["seeds"], docs["kind"]
    gate = docs["gate"][m]
    if direction == "cognate_prior":
        prior = cd.cognate_prior(data.L, data.R, docs["src"][m], docs["dst"][m],
                                 data.A_L, data.A_R, seeds)
    elif direction == "gated_prior":
        prior = cd.gated_prior(st.topic_prior(Y, feats, seeds), gate)
    elif direction == "background":
        prior = cd.background_prior(st.topic_prior(Y, feats, seeds), gate, B)
    elif direction in CONTRAST_DIRECTIONS:
        mc = contrast["modelled"]
        Yc = contrast["Y"][mc]
        Ys = cd.stack_documents(Y, Yc)
        if direction == "joint_null":
            pr = np.concatenate([cd.background_prior(st.topic_prior(Y, feats, seeds), gate, B),
                                 cd.background_only_prior(len(Yc), len(seeds), B)])
        else:
            pr = st.topic_prior(Ys, feats, seeds)
        both = np.concatenate([m, mc])
        order2 = np.stack([order, order + len(m)], 1).ravel()
        tr = train_indices(order2, both, args.max_train_docs)
        out = cd.fit(Ys, feats, seeds, out_dir, kind=kind, prior=pr, n_background=B,
                     device=args.device, n_epochs=args.n_epochs, train_idx=tr)
        n = len(Y)
        out["theta_contrast"] = out["theta"][n:]
        out["theta"], out["prior"] = out["theta"][:n], out["prior"][:n]
        out["n_train"], out["n_contrast_docs"] = int(len(tr)), int(len(Yc))
        return out
    else:
        prior = None
    tr = train_indices(order, m, args.max_train_docs)
    out = cd.fit(Y, feats, seeds, out_dir, kind=kind, prior=prior, n_background=B,
                 device=args.device, n_epochs=args.n_epochs, train_idx=tr)
    out["n_train"] = int(len(tr))
    return out


def program_pairs(data: Data, kind: str, vocab: np.ndarray, feats: list[str]) -> pd.DataFrame:
    """Pathway topic x LR pair: normalised share of the topic's vocab mass on its seed pairs."""
    fi = {f: i for i, f in enumerate(feats)}
    psi = np.zeros((len(data.topic_names), len(data.pair_names)))
    for n, r in data.seeds.items():
        d, ps = r["topic_index"], np.asarray(r["pairs"])
        if kind == "pairs":
            w = vocab[d, [fi[f"P:{data.pair_names[p]}"] for p in ps]]
        else:
            lu, ru = data.z["ligand_units"], data.z["receptor_units"]
            w = np.sqrt(vocab[d, [fi[f"L:{lu[data.lig[p]]}"] for p in ps]] *
                        vocab[d, [fi[f"R:{ru[data.rec[p]]}"] for p in ps]])
        if w.sum() <= 0:
            raise RuntimeError(f"topic {n}: zero vocab mass on its seed pairs")
        psi[d, ps] = w / w.sum()
    return pd.DataFrame(psi, index=data.topic_names, columns=data.pair_names)


def edge_usage(data: Data, direction: str, docs: dict, theta_m: np.ndarray, K: int,
               dst: np.ndarray) -> np.ndarray:
    """Pathway-topic theta per edge (0 on unmodelled documents)."""
    full = np.zeros((docs["n_docs"], K), dtype=np.float32)
    full[docs["modelled"]] = theta_m[:, :K]
    return full[data.src] if direction == "cell_docs" else full


def cell_mean(idx: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    s = np.stack([np.bincount(idx, weights=vals[:, d], minlength=n)
                  for d in range(vals.shape[1])], 1)
    return s / np.maximum(cnt, 1)[:, None]


def write_outputs(data: Data, es: str, dst: np.ndarray, dist: np.ndarray, theta_e: np.ndarray,
                  psi: pd.DataFrame, run_dir: Path):
    names = list(psi.index)
    obs = data.z["obs_names"]
    psi.to_csv(run_dir / "program_lr_pairs.csv.gz", float_format="%.6g")
    for side, idx in (("sender", data.src), ("receiver", dst)):
        u = cell_mean(idx, theta_e, data.n_cells)
        pd.DataFrame(u, index=obs, columns=names).to_csv(
            run_dir / f"{side}_usage.csv.gz", float_format="%.5g")
    outdeg = np.bincount(data.src, minlength=data.n_cells)
    indeg = np.bincount(dst, minlength=data.n_cells)
    e = pd.DataFrame(theta_e, columns=names)
    e.insert(0, "w_in", (1.0 / indeg[dst]).astype(np.float32))
    e.insert(0, "w_out", (1.0 / outdeg[data.src]).astype(np.float32))
    e.insert(0, "dist", dist)
    e.insert(0, "dst", dst)
    e.insert(0, "src", data.src)
    e.to_csv(run_dir / "edge_topics.csv.gz", index=False, float_format="%.5g")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--direction", choices=DIRECTIONS, required=True)
    ap.add_argument("--n_background", type=int, default=2)
    ap.add_argument("--max_train_docs", type=int, default=MAX_TRAIN_DOCS)
    ap.add_argument("--edge_sets", nargs="+", default=list(EDGE_SETS), choices=list(EDGE_SETS))
    ap.add_argument("--n_epochs", type=int, default=st.CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=RES)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    B = args.n_background if args.direction in B_DIRECTIONS else 0
    name = run_name(args.direction, B)
    data = Data(args.tag)
    order = np.random.default_rng(TRAIN_SEED).permutation(
        data.n_cells if args.direction == "cell_docs" else len(data.src))
    seeds_md5 = hashlib.md5(data.seeds_path.read_bytes()).hexdigest()
    logger.info("Start %s %s B=%d: cells=%d edges=%d feats=%d topics=%d seeds_md5=%s "
                "max_train=%d git=%s canonical=%s", args.tag, args.direction, B, data.n_cells,
                len(data.src), len(data.gene_feats), len(data.topic_names), seeds_md5,
                args.max_train_docs, git_commit(), st.CANONICAL)

    for es in args.edge_sets:
        t0 = time.time()
        run_dir = args.out_root / f"seedtopic_{name}" / args.tag / es
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        dst = data.z[EDGE_SETS[es]]
        dist = data.z["dist" if es == "real" else f"{es}_dist"]
        docs = documents(data, dst, args.direction)
        contrast, c_info = None, None
        if args.direction in CONTRAST_DIRECTIONS:
            c_dst, c_info = data.contrast_dst(es)
            contrast = documents(data, c_dst, args.direction)
        logger.info("%s %s: docs=%d zero=%d gate=%d modelled=%d%s", args.tag, es, docs["n_docs"],
                    docs["n_zero"], docs["n_gate"], docs["n_modelled"],
                    f" contrast_modelled={contrast['n_modelled']}" if contrast else "")
        out = fit_arm(data, docs, args.direction, B, run_dir / "model", args, order, contrast)
        K = out["n_pathway_topics"]
        if out["topic_names"][:K] != data.topic_names:
            raise RuntimeError("topic order differs from the seed topic_index order")
        theta_e = edge_usage(data, args.direction, docs, out["theta"], K, dst)
        psi = program_pairs(data, docs["kind"], out["vocab"], docs["feats"])
        write_outputs(data, es, dst, dist, theta_e, psi, run_dir)
        np.savez_compressed(run_dir / "extra.npz", modelled=docs["modelled"], gate=docs["gate"],
                            background_mass=out["theta"][:, K:].sum(1).astype(np.float32),
                            vocab=out["vocab"].astype(np.float32))
        (run_dir / "result.json").write_text(json.dumps({
            "objective": name, "edge_set": es, "length_scale": None,
            "direction": args.direction, "n_background": B, "dataset": args.tag,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
            "edges_path": str(data.path), "seeds_path": str(data.seeds_path),
            "seeds_md5": seeds_md5, "canonical": st.CANONICAL,
            "max_train_docs": args.max_train_docs, "train_seed": TRAIN_SEED,
            "n_train": out["n_train"], "n_epochs": args.n_epochs,
            "n_cells": data.n_cells, "n_edges": int(len(data.src)),
            "n_features": len(docs["feats"]), "kind": docs["kind"],
            "doc_stats": {k: docs[k] for k in ("n_docs", "n_zero", "n_gate", "n_modelled")},
            "contrast": None if contrast is None else {
                **c_info, "n_modelled": contrast["n_modelled"],
                "theta_contrast_mean": out["theta_contrast"].mean(0).tolist()},
            "topic_names": out["topic_names"], "rep_shape": out["rep_shape"],
            "dummy_features": out["dummy_features"], "dummy_vocab_mass": out["dummy_vocab_mass"],
            "mean_theta_modelled": out["theta"].mean(0).tolist(),
            "packages": {p: version(p) for p in ("numpy", "torch", "pyro-ppl", "scanpy")},
            "runtime_s": round(time.time() - t0, 1)}, indent=1))
        logger.info("%s %s done in %.0fs: mean theta %s", args.tag, es, time.time() - t0,
                    np.round(out["theta"].mean(0), 3).tolist())


if __name__ == "__main__":
    main()
