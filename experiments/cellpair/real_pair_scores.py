"""Simulation pair scorers on real fits (seedtopicext_<config>), scored against known biology.

Per config and edge set (real, null, null_local), over the dataset's SEEDED pairs only
(pairs every scorer can score), with W[t, p] = sqrt(v[t, lig(p)] v[t, rec(p)]) for the
topics t whose seed contains p (as simulate_ccc_directions.pair_scores):

  original      sum_t mean_e theta_et W[t, p]                  (all edges)
  pair_gated    sum_t mean_{e in S_p} theta_et W[t, p]          S_p = edges with ligand(p)
                                                                >= MIN_COUNT in the sender
                                                                and receptor(p) in the receiver
  coexpr        mean_e min(L_src,lig(p), R_dst,rec(p))         model-free reference
  coexpr_gated  |S_p| / n_edges                                 model-free reference

Known-biology label: evaluate_ccc.POSITIVE_CONTROLS present among the seeded pairs.
Reported per scorer: AUPRC of the real score and of real - null_local / real - null; the
controls' mean percentile rank (real - null_local); share of seeded pairs with real >
null_local. Label-free: per program, relative excess of mean theta on its gated edges
(edges with any of its pairs detected), real vs null_local, and null vs null_local
(calibration: should be ~0).

Outputs: results_ccc/<val_name>/<tag>/real_pair_scores.csv, real_pair_scores_pairs.csv.gz,
real_program_excess.csv

Usage:
  python experiments/cellpair/real_pair_scores.py --tag hcc_pd1 --configs canonical libcap
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_directions_real as rdr  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
from build_edges import git_commit  # noqa: E402
from evaluate_ccc import POSITIVE_CONTROLS  # noqa: E402

logger = logging.getLogger("real_pair_scores")
SCORERS = ("original", "pair_gated", "coexpr", "coexpr_gated")
MODEL_FREE = ("coexpr", "coexpr_gated")


def pair_topic_weights(data: rdr.Data, vocab: np.ndarray, feats: list[str],
                       pairs: np.ndarray) -> np.ndarray:
    """W[t, j] for seeded pair pairs[j]; 0 for topics whose seed does not contain it."""
    fi = {f: i for i, f in enumerate(feats)}
    lu, ru = data.z["ligand_units"], data.z["receptor_units"]
    col = {int(p): j for j, p in enumerate(pairs)}
    W = np.zeros((len(data.topic_names), len(pairs)))
    for r in data.seeds.values():
        t = r["topic_index"]
        for p in r["pairs"]:
            W[t, col[int(p)]] = np.sqrt(vocab[t, fi[f"L:{lu[data.lig[p]]}"]] *
                                        vocab[t, fi[f"R:{ru[data.rec[p]]}"]])
    return W


def pair_events(data: rdr.Data, dst: np.ndarray, pairs: np.ndarray):
    """Per seeded pair: gate mask over edges and min(L, R) per edge (generator)."""
    for p in pairs:
        lv = data.L[data.src, data.lig[p]]
        rv = data.R[dst, data.rec[p]]
        yield (lv >= st.MIN_COUNT) & (rv >= st.MIN_COUNT), np.minimum(lv, rv)


def edge_set_scores(data: rdr.Data, dst: np.ndarray, pairs: np.ndarray,
                    fits: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """fits: config -> (edge theta [E, K], W [K, P]). Returns {(config|None, scorer): [P]}."""
    out = {("_", s): np.zeros(len(pairs)) for s in MODEL_FREE}
    mean_theta = {c: th.mean(0, dtype=np.float64) for c, (th, _) in fits.items()}
    for c, (_, W) in fits.items():
        out[(c, "original")] = mean_theta[c] @ W
        out[(c, "pair_gated")] = np.zeros(len(pairs))
    n = len(data.src)
    for j, (gate, c_ip) in enumerate(pair_events(data, dst, pairs)):
        out[("_", "coexpr")][j] = c_ip.mean(dtype=np.float64)
        out[("_", "coexpr_gated")][j] = gate.sum() / n
        for c, (th, W) in fits.items():
            if gate.any():
                out[(c, "pair_gated")][j] = th[gate].mean(0, dtype=np.float64) @ W[:, j]
    return out


def program_gates(data: rdr.Data, dst: np.ndarray) -> np.ndarray:
    """[E, K] bool: edge has any of program k's seed pairs detected."""
    G = np.zeros((len(data.src), len(data.topic_names)), dtype=bool)
    for r in data.seeds.values():
        G[:, r["topic_index"]] = st.coexpressed_edges(
            data.L, data.R, data.src, dst, data.A_L, data.A_R, np.asarray(r["pairs"]))
    return G


def control_metrics(score: np.ndarray, label: np.ndarray) -> dict:
    pct = pd.Series(score).rank(pct=True).to_numpy()
    ok = 0 < label.sum() < len(label)
    return {"auprc": float(average_precision_score(label, score)) if ok else float("nan"),
            "control_mean_pct_rank": float(pct[label].mean()) if label.any() else float("nan")}


def load_theta(run_dir: Path, names: list[str]) -> np.ndarray:
    e = pd.read_csv(run_dir / "edge_topics.csv.gz", usecols=names, dtype=np.float32)
    return e[names].to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--model_prefix", default="seedtopicext")
    ap.add_argument("--val_name", default="validation_seedtopicext")
    ap.add_argument("--fit_root", type=Path, default=rdr.RES)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = rdr.Data(args.tag)
    pairs = data.seeded_pairs
    names = [data.pair_names[p] for p in pairs]
    label = np.isin(names, POSITIVE_CONTROLS)
    logger.info("%s: %d seeded pairs, %d positive controls among them: %s", args.tag,
                len(pairs), int(label.sum()), [n for n, l in zip(names, label) if l])
    out = args.fit_root / args.val_name / args.tag
    out.mkdir(parents=True, exist_ok=True)

    scores, theta_by, gates_by = {}, {}, {}
    for es, key in rdr.EDGE_SETS.items():
        dst = data.z[key]
        fits = {}
        for c in args.configs:
            run = args.fit_root / f"{args.model_prefix}_{c}" / args.tag / es
            res = json.loads((run / "result.json").read_text())
            if res["topic_names"][:len(data.topic_names)] != data.topic_names:
                raise RuntimeError(f"{run}: topic order differs")
            vocab = np.load(run / "extra.npz")["vocab"]
            th = load_theta(run, data.topic_names)
            if th.shape != (len(data.src), len(data.topic_names)):
                raise RuntimeError(f"{run}: edge theta shape {th.shape}")
            fits[c] = (th, pair_topic_weights(data, vocab, data.gene_feats, pairs))
        scores[es] = edge_set_scores(data, dst, pairs, fits)
        gates_by[es] = program_gates(data, dst)
        theta_by[es] = {c: fits[c][0] for c in args.configs}
        logger.info("%s %s scored", args.tag, es)

    rows, per_pair = [], {"pair": names, "positive_control": label}
    for key in scores["real"]:
        c, s = key
        r, nl, nu = scores["real"][key], scores["null_local"][key], scores["null"][key]
        cfg = "model_free" if c == "_" else c
        per_pair.update({f"{cfg}:{s}:{es}": scores[es][key] for es in scores})
        row = {"dataset": args.tag, "config": cfg, "scorer": s, "n_pairs": int(len(pairs)),
               "n_controls": int(label.sum()), "control_prevalence": float(label.mean())}
        for tag, v in (("real", r), ("real_minus_null_local", r - nl), ("real_minus_null", r - nu)):
            m = control_metrics(v, label)
            row[f"auprc_{tag}"] = m["auprc"]
            if tag != "real":
                row[f"pct_rank_{tag}"] = m["control_mean_pct_rank"]
        row["frac_pairs_real_gt_null_local"] = float((r > nl).mean())
        row["median_ratio_real_null_local"] = float(np.median(r[nl > 0] / nl[nl > 0])) \
            if (nl > 0).any() else float("nan")
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "real_pair_scores.csv", index=False)
    pd.DataFrame(per_pair).to_csv(out / "real_pair_scores_pairs.csv.gz", index=False,
                                  float_format="%.6g")

    prow = []
    for c in args.configs:
        for k, prog in enumerate(data.topic_names):
            mean = {}
            for es in scores:
                g = gates_by[es][:, k]
                mean[es] = float(theta_by[es][c][g, k].mean()) if g.any() else float("nan")
            prow.append({"dataset": args.tag, "config": c, "program": prog,
                         "gated_frac_real": float(gates_by["real"][:, k].mean()),
                         **{f"gated_mean_theta_{es}": v for es, v in mean.items()},
                         "rel_excess_real_vs_null_local":
                             mean["real"] / mean["null_local"] - 1,
                         "rel_excess_null_vs_null_local":
                             mean["null"] / mean["null_local"] - 1})
    pd.DataFrame(prow).to_csv(out / "real_program_excess.csv", index=False)
    (out / "real_pair_scores_provenance.json").write_text(json.dumps({
        "tag": args.tag, "configs": args.configs, "model_prefix": args.model_prefix,
        "seeded_pairs": names, "controls": [n for n, l in zip(names, label) if l],
        "min_count": st.MIN_COUNT, "git_commit": git_commit(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
