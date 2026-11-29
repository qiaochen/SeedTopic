"""Post-hoc pair-score exploration on finished SeedTopic-CCC runs (no model fit).

Every score is computed per arm and C4 uses delta = score(real) - score(null_local), seeded
pairs only, planted = members of planted programs. Scores (w[t, p] = topic-vocabulary weight
of pair p: sqrt(v[t, ligand] v[t, receptor]); v[t, p] for pair features; LR-renormalised
vocab for response documents; seeding programs S_p = {d : mask[d, p]}):

  original         sum_{d in S_p} mean_i theta[i, d] * w[d, p]       (the C4 score; recomputed
                   from theta_usage.npy and checked against result.json)
  pair_gated       gated_pair_score.py: usage on documents where pair p is detected
  prog_gated       gated_pair_score.py: usage on documents where any pair of d is detected
  attributed       mean_i c[i, p] * sum_{d in S_p} theta[i, d] w[d, p] / sum_t theta[i, t] w[t, p]
                   c[i, p] = min(ligand(p) counts in the sender, receptor(p) counts in the
                   receiver): co-expressed pair events, each attributed to the seeding programs
                   by the fitted topic posterior (t over all topics, background included)
  coexpr_baseline  mean_i c[i, p]: model-free reference (no SeedTopic output; reported only)

Edge-document directions only (cell_docs documents are cells: skipped, recorded as such).
Documents are regenerated and aligned exactly as in active_doc_usage.py.
Output: pair_scorers.json next to result.json.

Usage:
  python experiments/cellpair/pair_scorers.py --res <results dir> [--res ...] [--workers 16] \
      [--overwrite]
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
import gated_pair_score as gp  # noqa: E402
import simulate_ccc_directions as sd  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import N_PROGRAMS, classification, top_k  # noqa: E402

OUT_NAME = "pair_scorers.json"
SCORERS = ("original", "pair_gated", "prog_gated", "attributed", "coexpr_baseline")
MODEL_FREE = ("coexpr_baseline",)


def all_topic_weights(sim, vocab: np.ndarray, kind: str, response: bool) -> np.ndarray:
    """w[t, p] for every topic t (pathway and background) and every pair p, unmasked."""
    v = vocab
    if response:
        v = v[:, :len(sim.gene_feats)]
        v = v / np.maximum(v.sum(1, keepdims=True), 1e-12)
    if kind == "pairs":
        return v[:, :sim.mask.shape[1]].astype(float)
    n_l = sim.A_L.shape[0]
    return np.sqrt(v[:, sim.lig] * v[:, n_l + sim.rec]).astype(float)


def pair_events(sim, src: np.ndarray, dst: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """c[i, k] = min(L[src_i, lig(p_k)], R[dst_i, rec(p_k)])."""
    return np.minimum(np.asarray(sim.L)[src][:, sim.lig[pairs]],
                      np.asarray(sim.R)[dst][:, sim.rec[pairs]]).astype(float)


def attributed(theta: np.ndarray, Wall: np.ndarray, mask: np.ndarray, c: np.ndarray,
               pairs: np.ndarray) -> np.ndarray:
    out = np.zeros(len(pairs))
    for k, p in enumerate(pairs):
        S = np.flatnonzero(mask[:, p])
        num = theta[:, S] @ Wall[S, p]
        den = theta @ Wall[:, p]
        r = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        out[k] = float((c[:, k] * r).mean())
    return out


def process(run_dir: Path, overwrite: bool) -> str:
    out_f = run_dir / OUT_NAME
    if out_f.exists() and not overwrite:
        return "skip"
    r = json.loads((run_dir / "result.json").read_text())
    direction = r.get("doc_direction", r["direction"])
    base = {"run": str(run_dir), "direction": r["direction"], "scenario": r["scenario"],
            "sim_seed": r["sim_seed"], "git_commit": git_commit(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "script": Path(__file__).name}
    if direction == "cell_docs":
        out_f.write_text(json.dumps({**base, "skipped": "cell_docs documents are cells"}))
        return "skipped (cell_docs)"
    args = adu.sim_args(r)
    sim, arms = adu.documents(r, args)
    if sim.truth["edge_active"].sum(0).tolist() != r["n_active_edges"]:
        raise RuntimeError("regenerated n_active_edges differ from result.json")
    kind = "pairs" if direction == "pair_features" else "genes"
    response = gp.is_response(r)
    seeded = sim.mask.any(0)
    pairs = np.flatnonzero(seeded)
    planted = (sim.member[sim.truth["planted_programs"]].any(0)
               if sim.truth["planted_programs"] else np.zeros(sim.member.shape[1], bool))
    lab = planted[seeded]
    k_true = int(lab.sum())
    sc = {s: {} for s in SCORERS}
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
        vocab = np.load(run_dir / es / "vocab.npy")
        W = gp.pair_weights(sim, vocab, kind, response)
        Wall = all_topic_weights(sim, vocab, kind, response)
        if not np.allclose(Wall[:N_PROGRAMS] * sim.mask, W):
            raise RuntimeError("all-topic weights disagree with gated_pair_score.pair_weights")
        if not (np.array_equal(docs["src"], sim.src[keep]) and np.array_equal(docs["dst"], dst[keep])):
            raise RuntimeError(f"{es}: document src/dst misaligned")
        c = pair_events(sim, docs["src"], docs["dst"], pairs)
        gates = gp.pair_gates(sim, dst, keep, pairs, False)
        U = gp.gated_usage(th[:, :N_PROGRAMS], gates, sim.mask)
        u_prog = np.array([th[g, d].mean() if g.any() else 0.0 for d, g in
                           ((d, adu.program_gate(sim, dst, d, False)[keep])
                            for d in range(N_PROGRAMS))])
        sc["original"][es] = gp.original_scores(sim, saved, vocab, kind, response)[seeded]
        sc["pair_gated"][es] = (U * W).sum(0)[seeded]
        sc["prog_gated"][es] = (u_prog @ W)[seeded]
        sc["attributed"][es] = attributed(th, Wall, sim.mask, c, pairs)
        sc["coexpr_baseline"][es] = c.mean(0)
    res = {}
    for s in SCORERS:
        d = sc[s]["real"] - sc[s]["null_local"]
        res[s] = {"delta_topk": classification(d, lab, top_k(d, k_true)),
                  "delta_planted_mean": float(d[lab].mean()) if lab.any() else float("nan"),
                  "delta_unplanted_mean": float(d[~lab].mean())}
    if not np.isclose(res["original"]["delta_topk"]["auprc"], r["pairs_delta_topk"]["auprc"],
                      atol=gp.AUPRC_ATOL, equal_nan=True):
        raise RuntimeError(f"recomputed original AUPRC {res['original']['delta_topk']['auprc']} "
                           f"!= result.json {r['pairs_delta_topk']['auprc']}")
    out = {**base, "kind": kind, "response_scorer": response, "n_seeded_pairs": int(seeded.sum()),
           "pair_base_rate": float(lab.mean()), "scores": res,
           "model_free": list(MODEL_FREE), "result_git_commit": r.get("git_commit")}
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
