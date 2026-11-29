"""Post-hoc: pair scores from usage on the documents where the pair is detected (no model fit).

The C4 pair score (simulate_ccc_directions.pair_scores) is
    score[p] = sum_d usage_d * w[d, p],   usage_d = mean theta[:, d] over ALL documents,
with w the topic-vocabulary weight of pair p (sqrt(v[d, ligand] * v[d, receptor]); v[d, p]
for pair features; LR-renormalised vocab for response documents). Only ~0.5% of documents
carry a planted interaction, so usage_d - and the real - null_local difference of the score -
is dominated by the vocabulary, not by where the topic is used. The gated score keeps w and
replaces usage_d by the usage on the documents on which pair p itself is detected:
    gated[p] = sum_d U[d, p] * w[d, p],   U[d, p] = mean theta[gate_p, d]
    gate_p   = documents of edges i -> j with ligand(p) >= MIN_COUNT in i and receptor(p)
               >= MIN_COUNT in j (seedtopic_ccc.coexpressed_edges with pair p; cell_docs:
               senders with at least one such out-edge); U = 0 if no document is gated.
delta = gated_real - gated_null_local, each arm with its own documents and gates.
Diagnostic variant (program gate, as active_doc_usage.py "gated"): U[d, p] = mean theta[gate_d, d]
with gate_d = documents on which any seeded pair of program d is detected.

Each run's documents are regenerated and aligned as in active_doc_usage.py (same checks).
The original score is recomputed from <arm>/df_topic.csv and <arm>/vocab.npy and its
pairs_delta_topk AUPRC must equal result.json, which verifies the scorer and the alignment.
Output: gated_pair_score.json next to result.json.

Usage:
  python experiments/cellpair/gated_pair_score.py --res <results dir> [--res ...] \
      [--workers 16] [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_doc_usage as adu  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
import simulate_ccc_directions as sd  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import N_PROGRAMS, classification, top_k  # noqa: E402

OUT_NAME = "gated_pair_score.json"
AUPRC_ATOL = 1e-6


def is_response(r: dict) -> bool:
    return bool(r.get("response_sim", r["method"] == "SeedTopic-CCC receiver response"))


def pair_weights(sim, vocab: np.ndarray, kind: str, response: bool) -> np.ndarray:
    """w[d, p] for the pathway topics; 0 where program d does not seed pair p."""
    v = vocab[:N_PROGRAMS]
    if response:
        v = v[:, :len(sim.gene_feats)]
        v = v / np.maximum(v.sum(1, keepdims=True), 1e-12)
    n_l = sim.A_L.shape[0]
    W = np.zeros(sim.mask.shape)
    for d in range(N_PROGRAMS):
        p = np.flatnonzero(sim.mask[d])
        W[d, p] = v[d, p] if kind == "pairs" else np.sqrt(v[d, sim.lig[p]] * v[d, n_l + sim.rec[p]])
    return W


def original_scores(sim, saved_usage: np.ndarray, vocab: np.ndarray, kind: str,
                    response: bool) -> np.ndarray:
    """The run's own scorer with its float32 arithmetic on the saved float32 mean usage
    (adjacent pair deltas are ~1e-8 apart: float64 products or means reorder some of them)."""
    out = {"theta": saved_usage[None, :], "vocab": vocab}
    if response:
        import simulate_response as sr
        return sr.lr_pair_scores(sim, out)
    return sd.pair_scores(sim, kind, out)


def pair_gates(sim, dst: np.ndarray, keep: np.ndarray, pairs: np.ndarray,
               cell_docs: bool) -> dict[int, np.ndarray]:
    out = {}
    for p in pairs:
        g = st.coexpressed_edges(sim.L, sim.R, sim.src, dst, sim.A_L, sim.A_R, [int(p)])
        if cell_docs:
            g = np.bincount(sim.src[g], minlength=len(sim.coords)) > 0
        out[int(p)] = g[keep]
    return out


def gated_usage(theta: np.ndarray, gates: dict[int, np.ndarray], mask: np.ndarray) -> np.ndarray:
    U = np.zeros(mask.shape)
    for p, g in gates.items():
        if g.any():
            ds = np.flatnonzero(mask[:, p])
            U[ds, p] = theta[g][:, ds].mean(0)
    return U


def process(run_dir: Path, overwrite: bool) -> str:
    out_f = run_dir / OUT_NAME
    if out_f.exists() and not overwrite:
        return "skip"
    r = json.loads((run_dir / "result.json").read_text())
    args = adu.sim_args(r)
    sim, arms = adu.documents(r, args)
    if sim.truth["edge_active"].sum(0).tolist() != r["n_active_edges"]:
        raise RuntimeError("regenerated n_active_edges differ from result.json")
    direction = r.get("doc_direction", r["direction"])
    cell_docs = direction == "cell_docs"
    kind = "pairs" if direction == "pair_features" else "genes"
    response = is_response(r)
    seeded = sim.mask.any(0)
    pairs = np.flatnonzero(seeded)
    planted = (sim.member[sim.truth["planted_programs"]].any(0)
               if sim.truth["planted_programs"] else np.zeros(sim.member.shape[1], bool))
    lab = planted[seeded]
    k_true = int(lab.sum())
    orig, gated, prog_gated, n_gated = {}, {}, {}, {}
    for es in adu.ARMS:
        docs, keep, dst = arms[es]
        if docs["n_kept"] != r["doc_stats"][es]["n_kept"]:
            raise RuntimeError(f"{es}: n_kept {docs['n_kept']} != result.json "
                               f"{r['doc_stats'][es]['n_kept']}")
        th = pd.read_csv(run_dir / es / "df_topic.csv", index_col=0).to_numpy()
        n = docs["n_kept"]
        contrast = r["direction"] in sd.CONTRAST_DIRECTIONS
        if (len(th) < n) if contrast else (len(th) != n):
            raise RuntimeError(f"{es}: df_topic has {len(th)} rows, expected "
                               f"{'>=' if contrast else ''}{n}")
        th = th[:n]
        saved = np.load(run_dir / es / "theta_usage.npy")
        if saved.shape != th.shape[1:] or not np.allclose(th.mean(0), saved, atol=1e-4):
            raise RuntimeError(f"{es}: df_topic mean does not match theta_usage.npy")
        W = pair_weights(sim, np.load(run_dir / es / "vocab.npy"), kind, response)
        gates = pair_gates(sim, dst, keep, pairs, cell_docs)
        U = gated_usage(th[:, :N_PROGRAMS], gates, sim.mask)
        orig[es] = original_scores(sim, saved, np.load(run_dir / es / "vocab.npy"), kind,
                                   response)[seeded]
        gated[es] = (U * W).sum(0)[seeded]
        u_prog = np.array([th[g, d].mean() if g.any() else 0.0 for d, g in
                           ((d, adu.program_gate(sim, dst, d, cell_docs)[keep])
                            for d in range(N_PROGRAMS))])
        prog_gated[es] = (u_prog @ W)[seeded]
        n_gated[es] = [int(gates[int(p)].sum()) for p in pairs]
    d_orig = orig["real"] - orig["null_local"]
    d_gated = gated["real"] - gated["null_local"]
    d_prog = prog_gated["real"] - prog_gated["null_local"]
    re = classification(d_orig, lab, top_k(d_orig, k_true))["auprc"]
    if not np.isclose(re, r["pairs_delta_topk"]["auprc"], atol=AUPRC_ATOL, equal_nan=True):
        raise RuntimeError(f"recomputed pairs_delta_topk AUPRC {re} != result.json "
                           f"{r['pairs_delta_topk']['auprc']}")
    out = {"run": str(run_dir), "direction": r["direction"], "scenario": r["scenario"],
           "sim_seed": r["sim_seed"], "kind": kind, "response_scorer": response,
           "n_seeded_pairs": int(seeded.sum()), "pair_base_rate": float(lab.mean()),
           "pairs_delta_topk_recomputed_auprc": re,
           "pairs_delta_gated_topk": classification(d_gated, lab, top_k(d_gated, k_true)),
           "pairs_delta_proggated_topk": classification(d_prog, lab, top_k(d_prog, k_true)),
           "pairs_real_gated_topk": classification(gated["real"], lab,
                                                   top_k(gated["real"], k_true)),
           "pair_delta_gated_planted_mean": (float(d_gated[lab].mean()) if lab.any()
                                             else float("nan")),
           "pair_delta_gated_unplanted_mean": float(d_gated[~lab].mean()),
           "n_gated_docs_per_pair": n_gated, "min_count": st.MIN_COUNT,
           "result_git_commit": r.get("git_commit"), "git_commit": git_commit(),
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "script": Path(__file__).name}
    out_f.write_text(json.dumps(out, indent=1))
    return "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=Path, action="append", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N runs only (testing)")
    a = ap.parse_args()
    runs = sorted({f.parent.resolve() for res in a.res for f in res.rglob("result.json")})
    runs = runs[:a.limit] if a.limit else runs
    print(f"{len(runs)} runs; git {git_commit()}", flush=True)
    n_fail = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, d, a.overwrite): d for d in runs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                status = f.result()
            except Exception:
                n_fail += 1
                status = "FAILED\n" + traceback.format_exc()
            print(f"[{i}/{len(runs)}] {futs[f]}: {status}", flush=True)
    if n_fail:
        raise SystemExit(f"{n_fail} runs failed")


if __name__ == "__main__":
    main()
