"""Worked examples for the slide deck, from one simulated dataset (sim_contact_16_s10): an edge
document, its SeedTopic topic mix, the model-free contact contrast per patient, and each
published tool's score for the planted cell and for its strongest false call.

Inputs: _bench_smoke/{cache,scores,results}/sim_contact_16_s10 (same data as
results_niche_contact_v3/sim_contact_16_s10; model_free_plugin reproduced v3 exactly) and
results_niche_contact_v3/sim_contact_16_s10 (tests, SeedTopic df_topic of the training documents).
Output: reports/examples_sim_contact_16_s10.json

Usage (cccbench env): python experiments/cellpair/reports/extract_examples.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP))
import bench_ccc_tools as bt  # noqa: E402
import condition_study as cs  # noqa: E402


def train_indices(order: np.ndarray, eligible: np.ndarray, max_docs: int) -> np.ndarray:
    """Copy of run_directions_real.train_indices (that module imports torch)."""
    pos = np.full(len(eligible), -1)
    pos[eligible] = np.arange(int(eligible.sum()))
    picked = order[eligible[order]][:max_docs]
    return np.sort(pos[picked])


RUN = "sim_contact_16_s10"
SMOKE = CP / "_bench_smoke"
V3 = CP / "results_niche_contact_v3" / RUN
S_TRUE, R_TRUE, D_TRUE = 9, 16, 3
OUT = HERE / f"examples_{RUN}.json"


def main():
    meta, a, lr, edges = bt.load(SMOKE / "cache" / RUN)
    types, progs = meta["type_names"], meta["program_names"]
    src, dst, nl = edges["src"], edges["dst"], edges["nl_dst"]
    ct = a.obs["cell_type_index"].to_numpy()
    unit = a.obs["unit"].to_numpy()
    group = a.obs["group"].to_numpy()
    var = list(a.var_names)
    nL = sum(v.startswith("L.") for v in var)
    X = a.X.tocsr()
    out = {"run": RUN, "types": {"sender": types[S_TRUE], "receiver": types[R_TRUE]},
           "program": progs[D_TRUE]}

    # seeds of the planted program
    p3 = lr[lr.program == D_TRUE]
    out["seed_pairs"] = [[l, r] for l, r in zip(p3.ligand, p3.receptor)]
    seed_l, seed_r = set(p3.ligand), set(p3.receptor)

    # model-free scores and contrast
    sc = bt.run_model_free(a, meta, lr, edges)
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    U, G = meta["n_units"], meta["n_groups"]
    rows = []
    sel = (ct[src] == S_TRUE) & (ct[dst] == R_TRUE)
    for u in range(U):
        rec = {"patient": u + 1}
        for g, nm in ((0, "niche"), (1, "rest")):
            m = sel & (unit[src] == u) & (group[src] == g)
            n = int(m.sum())
            O = float(sc["real"][m, D_TRUE].mean()) if n else np.nan
            X0 = float(sc["null_local"][m, D_TRUE].mean()) if n else np.nan
            ok = n >= cs.MIN_EDGES
            rec.update({f"{nm}_n": n, f"{nm}_touch": O, f"{nm}_look": X0,
                        f"{nm}_C": float(np.log(O + eps[D_TRUE]) - np.log(X0 + eps[D_TRUE])) if ok else None})
        rec["delta"] = (rec["niche_C"] - rec["rest_C"]) if rec["niche_C"] is not None and rec["rest_C"] is not None else None
        rows.append(rec)
    dl = np.array([r["delta"] for r in rows if r["delta"] is not None])
    tt = stats.ttest_1samp(dl, 0.0)
    out["model_free_patients"] = rows
    out["model_free_summary"] = {"n_patients": int(len(dl)), "mean_delta": float(dl.mean()),
                                 "t": float(tt.statistic), "p": float(tt.pvalue)}

    # v3 test rows for the planted cell and two controls, both estimators
    tv = pd.read_csv(V3 / "tests.csv.gz")
    tv = tv[tv.component == "C"]
    cells = {"planted: fibroblast->plasmablast, P3": (S_TRUE, R_TRUE, D_TRUE),
             "same pair, other program (P5)": (S_TRUE, R_TRUE, 5),
             "other pair (macrophage->neutrophil), P3": (11, 14, D_TRUE)}
    out["v3_tests"] = []
    for lab, (s, r, d) in cells.items():
        for est in ("seedtopic", "model_free"):
            x = tv[(tv.estimator == est) & (tv.s == s) & (tv.r == r) & (tv.d == d)]
            if len(x) != 1:
                raise RuntimeError(f"{est} {lab}: {len(x)} rows")
            x = x.iloc[0]
            out["v3_tests"].append({"cell": lab, "estimator": est, "n_patients": int(x.n_units),
                                    "effect": float(x.effect), "t": float(x.t), "q": float(x.q),
                                    "call": bool(x.call)})
    mf_check = [r for r in out["v3_tests"] if r["estimator"] == "model_free" and r["cell"].startswith("planted")][0]
    if abs(mf_check["t"] - out["model_free_summary"]["t"]) > 1e-3:
        raise RuntimeError(f"model_free recomputation t {out['model_free_summary']['t']} != v3 {mf_check['t']}")

    # SeedTopic theta on training documents: df_topic rows <-> train_indices positions
    docs_nz = np.asarray((X[src, :nL].sum(1) + X[dst, nL:].sum(1)) > 0).ravel()
    order = np.random.default_rng(cs.TRAIN_SEED).permutation(len(src))
    tr = train_indices(order, docs_nz, cs.MAX_TRAIN_DOCS)
    theta = pd.read_csv(V3 / "seedtopic_model" / "df_topic.csv", index_col=0).to_numpy()
    if len(theta) != len(tr):
        raise RuntimeError(f"df_topic rows {len(theta)} != training docs {len(tr)}")
    edge_of_pos = np.flatnonzero(docs_nz)
    tr_edges = edge_of_pos[tr]
    th_full = {e: i for i, e in enumerate(tr_edges)}
    # sanity: mean theta per group for planted pair and for a control pair
    out["seedtopic_mean_theta"] = []
    for lab, (s, r) in (("fibroblast->plasmablast", (S_TRUE, R_TRUE)), ("macrophage->neutrophil", (11, 14))):
        for g, nm in ((0, "niche"), (1, "rest")):
            m = (ct[src[tr_edges]] == s) & (ct[dst[tr_edges]] == r) & (group[src[tr_edges]] == g)
            out["seedtopic_mean_theta"].append({"pair": lab, "group": nm, "n_edges": int(m.sum()),
                                                "theta": theta[m].mean(0).round(4).tolist()})

    # example edge: planted pair, niche, training doc, with seeded ligand and receptor counts
    Lp = [var.index(l) for l in sorted(seed_l)]
    Rp = [var.index(r) for r in sorted(seed_r)]
    cand = [e for e in tr_edges[(ct[src[tr_edges]] == S_TRUE) & (ct[dst[tr_edges]] == R_TRUE)
                                & (group[src[tr_edges]] == 0)]]
    xy = a.obsm["spatial"]
    best, best_s = None, -1
    for e in cand:
        if nl[e] == dst[e] or np.linalg.norm(xy[src[e]] - xy[nl[e]]) <= meta["contact_range_um"]:
            continue
        sL = X[src[e], Lp].sum()
        sR = X[dst[e], Rp].sum()
        if sL > 0 and sR > 0 and sL + sR > best_s:
            best, best_s = e, sL + sR
    e = int(best)

    def nz(cell, lo, hi):
        row = X[cell, lo:hi].toarray().ravel()
        return [[var[lo + i], int(row[i]), var[lo + i] in (seed_l | seed_r)] for i in np.flatnonzero(row)]

    out["example_edge"] = {
        "patient": int(unit[src[e]]) + 1, "group": "niche",
        "sender_type": types[ct[src[e]]], "receiver_type": types[ct[dst[e]]],
        "lookalike_type": types[ct[nl[e]]],
        "sender_ligands": nz(src[e], 0, nL), "receiver_receptors": nz(dst[e], nL, X.shape[1]),
        "lookalike_receptors": nz(nl[e], nL, X.shape[1]),
        "sender_lib": float(a.obs["lib"].iloc[src[e]]), "receiver_lib": float(a.obs["lib"].iloc[dst[e]]),
        "theta": theta[th_full[e]].round(4).tolist(),
        "mf_touch": sc["real"][e].round(3).tolist(), "mf_look": sc["null_local"][e].round(3).tolist(),
        "distance_um_touch": float(np.linalg.norm(a.obsm["spatial"][src[e]] - a.obsm["spatial"][dst[e]])),
        "distance_um_look": float(np.linalg.norm(a.obsm["spatial"][src[e]] - a.obsm["spatial"][nl[e]])),
    }

    # published tools: native score for the planted cell and strongest false call
    sres = SMOKE / "results" / RUN
    tools = {"cpdb_native": "cpdb", "liana_native": "liana", "commot_native": "commot",
             "cellchat_native": "cellchat"}
    out["tools"] = []
    for est, tool in tools.items():
        V = np.load(SMOKE / "scores" / RUN / tool / "native.npz")["V"]
        t = pd.read_csv(sres / est / "tests.csv.gz")
        t = t[t.niche == 0]

        def vals(s, r, d):
            return float(np.nanmean(V[:, 0, s, r, d])), float(np.nanmean(V[:, 1, s, r, d]))

        tr_row = t[(t.s == S_TRUE) & (t.r == R_TRUE) & (t.d == D_TRUE)].iloc[0]
        fal = t[t.call & ~((t.s == S_TRUE) | (t.r == R_TRUE))].sort_values("t", key=np.abs, ascending=False)
        rec = {"estimator": est, "n_tests": int(len(t)), "n_calls": int(t.call.sum()),
               "n_false": int(len(fal)),
               "planted": {"niche": vals(S_TRUE, R_TRUE, D_TRUE)[0], "rest": vals(S_TRUE, R_TRUE, D_TRUE)[1],
                           "effect": float(tr_row.effect), "t": float(tr_row.t), "q": float(tr_row.q),
                           "call": bool(tr_row.call)}}
        if len(fal):
            f = fal.iloc[0]
            s, r, d = int(f.s), int(f.r), int(f.d)
            rec["worst_false"] = {"cell": f"{types[s]}->{types[r]}, {progs[d]}", "niche": vals(s, r, d)[0],
                                  "rest": vals(s, r, d)[1], "effect": float(f.effect), "t": float(f.t),
                                  "q": float(f.q)}
        out["tools"].append(rec)

    # LIANA+ bivariate (receiver type x program)
    V = np.load(SMOKE / "scores" / RUN / "liana_biv" / "native_recv.npz")["V"]
    t = pd.read_csv(sres / "liana_biv_native_recv" / "tests.csv.gz")
    t = t[t.niche == 0]
    tr_row = t[(t.r == R_TRUE) & (t.d == D_TRUE)].iloc[0]
    fal = t[t.call & ~t.r.isin([S_TRUE, R_TRUE])].sort_values("t", key=np.abs, ascending=False)
    rec = {"estimator": "liana_biv_native_recv", "n_tests": int(len(t)), "n_calls": int(t.call.sum()),
           "n_false": int(len(fal)),
           "planted": {"niche": float(np.nanmean(V[:, 0, R_TRUE, D_TRUE])), "rest": float(np.nanmean(V[:, 1, R_TRUE, D_TRUE])),
                       "effect": float(tr_row.effect), "t": float(tr_row.t), "q": float(tr_row.q), "call": bool(tr_row.call)}}
    if len(fal):
        f = fal.iloc[0]
        r, d = int(f.r), int(f.d)
        rec["worst_false"] = {"cell": f"receiver {types[r]}, {progs[d]}", "niche": float(np.nanmean(V[:, 0, r, d])),
                              "rest": float(np.nanmean(V[:, 1, r, d])), "effect": float(f.effect),
                              "t": float(f.t), "q": float(f.q)}
    out["tools"].append(rec)

    # COMMOT plug-in and Harmonics
    t = pd.read_csv(sres / "commot_plugin" / "tests.csv.gz")
    t = t[(t.niche == 0) & (t.component == "C")] if "component" in t else t[t.niche == 0]
    tr_row = t[(t.s == S_TRUE) & (t.r == R_TRUE) & (t.d == D_TRUE)].iloc[0]
    out["tools"].append({"estimator": "commot_plugin", "n_tests": int(len(t)), "n_calls": int(t.call.sum()),
                         "planted": {"effect": float(tr_row.effect), "t": float(tr_row.t), "q": float(tr_row.q),
                                     "call": bool(tr_row.call)}})
    h = pd.read_csv(SMOKE / "scores" / RUN / "harmonics" / "adjacency.csv.gz")
    m = (h.niche == "niche") & (h.apply(lambda x: {x.ct1, x.ct2} == {types[S_TRUE], types[R_TRUE]}, axis=1))
    out["harmonics_planted"] = h.loc[m, ["ct1", "ct2", "test_edge_prop", "bg_edge_prop", "log2fc",
                                         "q-value", "enrichment"]].to_dict("records")
    hn = h[h.niche == "niche"]
    out["harmonics_n_tests"], out["harmonics_n_calls"] = int(len(hn)), int(hn.enrichment.sum())

    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
