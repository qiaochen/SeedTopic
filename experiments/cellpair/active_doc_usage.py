"""Post-hoc: real - null_local topic usage on signal-carrying documents (no model fit).

The usage metrics in result.json average theta over ALL documents; only ~0.5% of documents
carry a planted interaction, so the all-document difference is capped near that share and
can never exceed C3_MARGIN = 0.01 (summarize_directions.py "detectable"). This script
recomputes the per-program usage difference on two document subsets, per arm:

  active   documents of edges active for program d (truth; on the null_local arm the same
           edge index, i.e. the same sender with its within-type permuted receiver)
  gated    documents on which a seeded cognate pair OF PROGRAM d is detected
           (seedtopic_ccc.coexpressed_edges with d's seeded pairs; cell_docs: senders with
           at least one such out-edge)

  delta_usage_active[d] = mean theta_real[active_d, d] - mean theta_null[active_d, d]
  delta_usage_gated[d]  = mean theta_real[gated_d, d]  - mean theta_null[gated_d, d]

Each run's simulation and documents are regenerated from result.json (sd.Sim /
ResponseSim, same seeds and options, contact-scale thinning for variants). Alignment with the
saved per-document theta (<arm>/df_topic.csv) is verified before use: n_kept documents,
n_active_edges, the all-seeded-pair gate and the mean theta against <arm>/theta_usage.npy.
Any mismatch fails loudly. Output: active_doc_usage.json next to result.json.

Usage:
  python experiments/cellpair/active_doc_usage.py --res <results dir> [--res ...] \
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
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccc_directions as cd  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
import simulate_ccc_directions as sd  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import N_PROGRAMS, null_local_edges  # noqa: E402
from simulate_variants import contact_scale  # noqa: E402

OUT_NAME = "active_doc_usage.json"
ARMS = ("real", "null_local")


def sim_args(r: dict) -> SimpleNamespace:
    v = r.get("variant") or {}
    t = r.get("targets") or {}
    return SimpleNamespace(
        seed=int(r["sim_seed"]), scenario=r["scenario"], prog_rate=float(r["prog_rate"]),
        disk_radius=float(r["disk_radius"]), lib_mean=float(r["lib_mean"]),
        realistic=bool(r["realistic"]), edge_frac=float(v.get("edge_frac", 1.0)),
        target_rate=(float(t["target_rate"]) if t.get("target_rate_from_cli") else None),
        target_lib=(float(t["target_lib"]) if t.get("target_lib_from_cli") else None))


def documents(r: dict, args: SimpleNamespace):
    """(sim, per-arm (docs, keep, dst)) regenerated exactly as the run built them."""
    direction = r.get("doc_direction", r["direction"])
    response = r.get("response_sim", r["method"] == "SeedTopic-CCC receiver response")
    if response:
        import simulate_response as sr
        rs = sr.ResponseSim(args)
        sim = rs.base
    else:
        with contact_scale(args.edge_frac, args.seed):
            sim = sd.Sim(args)
    nl_dst, _, _ = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, args.seed)
    out = {}
    for es, dst in zip(ARMS, (sim.dst, nl_dst)):
        if response:
            docs = sr.arm_documents(rs, dst, direction)
            Y = st.edge_documents(sim.L, sim.R, sim.src, dst)
            if direction == "response":
                Y = np.concatenate([Y, rs.T[dst]], axis=1)
            keep = Y.sum(1) > 0
        else:
            docs = sd.arm_documents(sim, dst, direction)
            if direction == "cell_docs":
                Y = cd.cell_documents(sim.L, sim.R, sim.src, dst, len(sim.coords))
            elif direction == "pair_features":
                Y = cd.pair_documents(sim.L, sim.R, sim.src, dst, sim.A_L, sim.A_R,
                                      np.arange(sim.A_L.shape[1])).toarray()
            else:
                Y = st.edge_documents(sim.L, sim.R, sim.src, dst)
            keep = Y.sum(1) > 0
            if direction == "coexpr_filter":
                keep &= st.coexpressed_edges(sim.L, sim.R, sim.src, dst, sim.A_L, sim.A_R,
                                             sim.seeded_pairs)
        if int(keep.sum()) != docs["n_kept"]:
            raise RuntimeError(f"{es}: keep mask {int(keep.sum())} != n_kept {docs['n_kept']}")
        out[es] = (docs, keep, dst)
    return sim, out


def program_gate(sim, dst, d: int, cell_docs: bool) -> np.ndarray:
    pairs = np.flatnonzero(sim.mask[d])
    if len(pairs) == 0:
        raise RuntimeError(f"program {d} has no seeded pairs")
    g = st.coexpressed_edges(sim.L, sim.R, sim.src, dst, sim.A_L, sim.A_R, pairs)
    if cell_docs:
        g = np.bincount(sim.src[g], minlength=len(sim.coords)) > 0
    return g


def process(run_dir: Path, overwrite: bool) -> str:
    out_f = run_dir / OUT_NAME
    if out_f.exists() and not overwrite:
        return "skip"
    r = json.loads((run_dir / "result.json").read_text())
    args = sim_args(r)
    sim, arms = documents(r, args)
    if sim.truth["edge_active"].sum(0).tolist() != r["n_active_edges"]:
        raise RuntimeError("regenerated n_active_edges differ from result.json")
    cell_docs = r.get("doc_direction", r["direction"]) == "cell_docs"
    res = {k: {} for k in ("n_active", "n_gated", "usage_active", "usage_gated")}
    theta = {}
    for es in ARMS:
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
        # theta_usage.npy is a float32 GPU mean over ~1e5 docs: rounding reaches ~1.2e-5
        if saved.shape != th.shape[1:] or not np.allclose(th.mean(0), saved, atol=1e-4):
            raise RuntimeError(f"{es}: df_topic mean does not match theta_usage.npy")
        theta[es] = th
        act = docs["act"]
        res["n_active"][es], res["n_gated"][es] = [], []
        res["usage_active"][es], res["usage_gated"][es] = [], []
        for d in range(N_PROGRAMS):
            g = program_gate(sim, dst, d, cell_docs)[keep]
            a = act[:, d]
            res["n_active"][es].append(int(a.sum()))
            res["n_gated"][es].append(int(g.sum()))
            res["usage_active"][es].append(float(th[a, d].mean()) if a.any() else None)
            res["usage_gated"][es].append(float(th[g, d].mean()) if g.any() else None)

    def diff(key):
        return [None if (x is None or y is None) else x - y
                for x, y in zip(res[key]["real"], res[key]["null_local"])]

    out = {"run": str(run_dir), "direction": r["direction"], "scenario": r["scenario"],
           "sim_seed": r["sim_seed"], "planted_programs": [p["program"] for p in
                                                           r["programs_real"] if p["planted"]],
           "delta_usage_active": diff("usage_active"), "delta_usage_gated": diff("usage_gated"),
           **res, "result_git_commit": r.get("git_commit"), "git_commit": git_commit(),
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
