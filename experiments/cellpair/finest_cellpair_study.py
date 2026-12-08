"""FineST Visium HD (P2CRC) Cell-Pair Communication Study:
  finest_P2_016um   (25,333 measured 16um bins, 152k edges)
  finest_P2_imputed (100,764 FineST-imputed 8um sub-spots, 605k edges)
  finest_P2_008um   (100,000 measured 8um bins, 600k edges — ground-truth resolution reference)

Evaluates whether FineST super-resolution imputation improves SeedTopic directional cell-pair
communication inference relative to raw 16um bins and measured 8um ground truth, comparing
seedtopic_rate (theta * edge_lr_rate), seedtopic_prop (theta), and model_free (cognate LR product).

Metrics on shared pathways across all 3 matched datasets:
  1. Spatial communication map recovery vs measured 8um ground truth (per-pathway Pearson &
     Spearman across spatially matched 8um spots, cKDTree <= 12 um).
  2. Sender -> Receiver x Pathway communication matrix recovery vs measured 8um ground truth
     (Pearson & Spearman across all pairs with >= 50 edges in all 3 datasets).
  3. Spatial autocorrelation (Moran's I on k=6 spatial kNN graph) per dataset x estimator.
  4. Biological Tumor vs CAF stroma pathway separation (Cohen's d on Tumor vs CAF spots).

Outputs: results_cellpair_harmonics/finest_P2CRC/
  {spatial_recovery.csv, pair_matrix_recovery.csv, morans_i.csv, tumor_vs_caf.csv,
   summary.json, REPORT.md}

Usage:
  python experiments/cellpair/finest_cellpair_study.py --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cellpair_harmonics_study as ch  # noqa: E402

TAGS = ("finest_P2_016um", "finest_P2_imputed", "finest_P2_008um")
OUT = HERE / "results_cellpair_harmonics" / "finest_P2CRC"
MAX_MATCH_UM = 12.0
MIN_PAIR_EDGES = 50

logger = logging.getLogger("finest_cellpair_study")


def morans_i_edges(src: np.ndarray, dst: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute Moran's I for each column of Y [N, D] over directed unweighted graph (src -> dst)."""
    Y = np.asarray(Y, dtype=np.float64)
    N, D = Y.shape
    Z = Y - Y.mean(0, keepdims=True)
    denom = (Z * Z).sum(0)
    num = (Z[src] * Z[dst]).sum(0)
    W = float(len(src))
    out = np.full(D, np.nan)
    ok = denom > 1e-14
    out[ok] = (N / W) * (num[ok] / denom[ok])
    return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Column-wise Cohen's d (mean(a) - mean(b)) / pooled_sd."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 5 or nb < 5:
        return np.full(a.shape[1], np.nan)
    va = a.var(0, ddof=1)
    vb = b.var(0, ddof=1)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    out = np.full(a.shape[1], np.nan)
    ok = sp > 1e-14
    out[ok] = (a.mean(0)[ok] - b.mean(0)[ok]) / sp[ok]
    return out


def cell_pathway_activity(src: np.ndarray, dst: np.ndarray, sc: np.ndarray, n_cells: int) -> np.ndarray:
    """Per-cell mean pathway activity (outgoing + incoming average) [n_cells, D]."""
    D = sc.shape[1]
    deg = (np.bincount(src, minlength=n_cells) + np.bincount(dst, minlength=n_cells)).astype(np.float64)
    out = np.zeros((n_cells, D), dtype=np.float64)
    for d in range(D):
        w = sc[:, d].astype(np.float64)
        out[:, d] = np.bincount(src, weights=w, minlength=n_cells) + np.bincount(dst, weights=w, minlength=n_cells)
    ok = deg > 0
    out[ok] /= deg[ok, None]
    return out.astype(np.float32)


def run_study(out_dir: Path, device: str, n_epochs: int):
    import anndata as ad
    import comm_niche_study as cns
    import condition_study as cs
    import explore_twosided as et
    import run_directions_real as rdr
    import seedtopic_ccc as st
    import split_contact_study as scs

    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    t0 = time.time()

    per_tag = {}
    for tag in TAGS:
        t1 = time.time()
        d = rdr.Data(tag)
        z = d.z
        prov = json.loads((cs.RES / "edges" / tag / "provenance.json").read_text())
        a = ad.read_h5ad(prov["input_path"])
        if not np.array_equal(np.asarray(a.obs_names, dtype=str), z["obs_names"]):
            raise ValueError(f"{tag}: cells.h5ad and edges.npz cell order differ")

        X = sparse.csr_matrix(a.X, dtype=np.float32)
        lib = np.asarray(X.sum(1)).ravel()
        del X
        coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
        ct = d.ct.astype(np.int64)
        type_names = [str(x) for x in z["celltype_names"]]
        program_names = list(d.topic_names)
        programs = [np.asarray(d.seeds[n]["pairs"]) for n in program_names]
        src, dst = d.src, z["dst"]
        N, D, S = len(ct), len(program_names), len(type_names)

        L_sum = np.asarray(d.L.sum(1)).ravel()
        R_sum = np.asarray(d.R.sum(1)).ravel()
        n_docs = int(((L_sum[src] + R_sum[dst]) > 0).sum())
        n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
        early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS

        sc_st_dict, st_info = et.seedtopic_pair_scores(
            d.L, d.R, {"real": (src, dst)}, d.gene_feats, d.seeds, work / tag, device, n_epochs, early_stop
        )
        shutil.rmtree(work / tag, ignore_errors=True)
        sc_st = sc_st_dict["real"].astype(np.float32)
        lr_rate = ch.edge_lr_rate(L_sum, R_sum, lib, src, dst)
        sc_st_rate = (sc_st * lr_rate[:, None]).astype(np.float32)
        Ln, Rn = cs.normalise(d.L, lib), cs.normalise(d.R, lib)
        sc_mf = cs.mf_edge_scores(Ln, Rn, src, dst, d.lig, d.rec, programs).astype(np.float32)

        scores = {"seedtopic_rate": sc_st_rate, "seedtopic_prop": sc_st, "model_free": sc_mf}
        cell_act = {est: cell_pathway_activity(src, dst, sc, N) for est, sc in scores.items()}

        # Pair matrix log(mean_score + eps) indexed by (sender, receiver)
        key = ct[src] * S + ct[dst]
        cnt = np.bincount(key, minlength=S * S).astype(np.int64)
        pair_mat = {}
        for est, sc in scores.items():
            eps = ch.EPS_FRAC * np.maximum(sc.mean(0), 1e-9)
            M = np.full((S * S, D), np.nan)
            ok = cnt >= MIN_PAIR_EDGES
            for dd in range(D):
                s_sum = np.bincount(key, weights=sc[:, dd].astype(np.float64), minlength=S * S)
                M[ok, dd] = np.log(s_sum[ok] / cnt[ok] + eps[dd])
            pair_mat[est] = M

        per_tag[tag] = {
            "N": N, "E": len(src), "coords": coords, "ct": ct, "type_names": type_names,
            "program_names": program_names, "src": src, "dst": dst,
            "cell_act": cell_act, "pair_mat": pair_mat, "pair_cnt": cnt,
            "st_info": st_info, "n_pairs_measured": int(prov["n_pairs_measured"]),
            "runtime_s": round(time.time() - t1, 1),
        }
        logger.info("Finished %s in %.0fs (N=%d E=%d pairs=%d)", tag, time.time() - t1, N, len(src), prov["n_pairs_measured"])

    # Shared pathways across all 3 datasets
    shared_pws = sorted(set(per_tag[TAGS[0]]["program_names"])
                        & set(per_tag[TAGS[1]]["program_names"])
                        & set(per_tag[TAGS[2]]["program_names"]))
    logger.info("Shared pathways across all 3 resolutions (%d): %s", len(shared_pws), shared_pws)

    # 1. Spatial recovery vs measured 8um ground truth (finest_P2_008um)
    ref = per_tag["finest_P2_008um"]
    ref_pw_idx = [ref["program_names"].index(p) for p in shared_pws]
    sp_rows = []
    for cand_tag in ("finest_P2_016um", "finest_P2_imputed"):
        cand = per_tag[cand_tag]
        cand_pw_idx = [cand["program_names"].index(p) for p in shared_pws]
        dist, nn_idx = cKDTree(cand["coords"]).query(ref["coords"])
        ok = dist <= MAX_MATCH_UM
        for est in ("seedtopic_rate", "seedtopic_prop", "model_free"):
            R_mat = ref["cell_act"][est][ok][:, ref_pw_idx]
            C_mat = cand["cell_act"][est][nn_idx[ok]][:, cand_pw_idx]
            for j, pw in enumerate(shared_pws):
                rp, _ = pearsonr(R_mat[:, j], C_mat[:, j])
                rs, _ = spearmanr(R_mat[:, j], C_mat[:, j])
                sp_rows.append({
                    "input": cand_tag, "estimator": est, "program": pw,
                    "n_matched_spots": int(ok.sum()), "median_dist_um": float(np.median(dist[ok])),
                    "pearson": float(rp), "spearman": float(rs),
                })

    # 2. Sender -> Receiver x Pathway matrix recovery vs measured 8um ground truth
    assert per_tag[TAGS[0]]["type_names"] == ref["type_names"] == per_tag[TAGS[1]]["type_names"]
    pm_rows = []
    ok_pairs = (per_tag["finest_P2_016um"]["pair_cnt"] >= MIN_PAIR_EDGES) & \
               (per_tag["finest_P2_imputed"]["pair_cnt"] >= MIN_PAIR_EDGES) & \
               (ref["pair_cnt"] >= MIN_PAIR_EDGES)
    for cand_tag in ("finest_P2_016um", "finest_P2_imputed"):
        cand = per_tag[cand_tag]
        cand_pw_idx = [cand["program_names"].index(p) for p in shared_pws]
        for est in ("seedtopic_rate", "seedtopic_prop", "model_free"):
            Rv = ref["pair_mat"][est][ok_pairs][:, ref_pw_idx].ravel()
            Cv = cand["pair_mat"][est][ok_pairs][:, cand_pw_idx].ravel()
            fin = np.isfinite(Rv) & np.isfinite(Cv)
            rp, _ = pearsonr(Rv[fin], Cv[fin])
            rs, _ = spearmanr(Rv[fin], Cv[fin])
            pm_rows.append({
                "input": cand_tag, "estimator": est,
                "n_ct_pairs": int(ok_pairs.sum()), "n_entries": int(fin.sum()),
                "pearson": float(rp), "spearman": float(rs),
            })

    # 3. Spatial autocorrelation (Moran's I) + 4. Tumor vs CAF separation
    mi_rows, tc_rows = [], []
    for tag in TAGS:
        td = per_tag[tag]
        pw_idx = [td["program_names"].index(p) for p in shared_pws]
        t_idx = td["type_names"].index("Tumor")
        c_idx = td["type_names"].index("CAF")
        m_tum = td["ct"] == t_idx
        m_caf = td["ct"] == c_idx
        for est in ("seedtopic_rate", "seedtopic_prop", "model_free"):
            Y = td["cell_act"][est][:, pw_idx]
            mi = morans_i_edges(td["src"], td["dst"], Y)
            cd = cohens_d(Y[m_tum], Y[m_caf])
            for j, pw in enumerate(shared_pws):
                mi_rows.append({"dataset": tag, "estimator": est, "program": pw, "morans_i": float(mi[j])})
                tc_rows.append({"dataset": tag, "estimator": est, "program": pw, "cohens_d_tumor_vs_caf": float(cd[j])})

    sp_df = pd.DataFrame(sp_rows)
    pm_df = pd.DataFrame(pm_rows)
    mi_df = pd.DataFrame(mi_rows)
    tc_df = pd.DataFrame(tc_rows)
    sp_df.to_csv(out_dir / "spatial_recovery.csv", index=False)
    pm_df.to_csv(out_dir / "pair_matrix_recovery.csv", index=False)
    mi_df.to_csv(out_dir / "morans_i.csv", index=False)
    tc_df.to_csv(out_dir / "tumor_vs_caf.csv", index=False)

    # Write markdown report
    txt = ["# FineST Visium HD (P2CRC) Cell-Pair Communication Benchmark\n",
           f"git {cns.git_commit()}, shared pathways ({len(shared_pws)}): {', '.join(shared_pws)}\n"]
    txt.append("## 1. Dataset summary\n")
    ds_rows = [{"dataset": t, "n_spots": per_tag[t]["N"], "n_edges": per_tag[t]["E"],
                "n_lr_pairs_measured": per_tag[t]["n_pairs_measured"],
                "runtime_s": per_tag[t]["runtime_s"]} for t in TAGS]
    txt.append(ch._md(pd.DataFrame(ds_rows)))

    txt.append("## 2. Sender -> Receiver x Pathway matrix recovery vs measured 8um ground truth\n")
    txt.append(ch._md(pm_df))

    txt.append("## 3. Spatial communication map recovery vs measured 8um ground truth (mean across shared pathways)\n")
    sp_sum = sp_df.groupby(["input", "estimator"], as_index=False)[["pearson", "spearman"]].mean()
    txt.append(ch._md(sp_sum))
    def _flat(p: pd.DataFrame) -> pd.DataFrame:
        p = p.copy()
        p.columns = ["_".join(str(x) for x in c if x != "") if isinstance(c, tuple) else str(c) for c in p.columns]
        return p

    txt.append("### Per-pathway spatial recovery\n")
    txt.append(ch._md(_flat(sp_df.pivot(index="program", columns=["input", "estimator"], values="spearman").reset_index())))

    txt.append("## 4. Spatial autocorrelation (Moran's I, mean across shared pathways)\n")
    mi_sum = mi_df.groupby(["dataset", "estimator"], as_index=False)["morans_i"].mean()
    txt.append(ch._md(mi_sum))

    txt.append("## 5. Tumor vs CAF pathway separation (Cohen's d; >0 Tumor-enriched, <0 CAF-enriched)\n")
    txt.append(ch._md(_flat(tc_df.pivot(index="program", columns=["dataset", "estimator"], values="cohens_d_tumor_vs_caf").reset_index())))

    (out_dir / "REPORT.md").write_text("\n".join(txt))
    shutil.rmtree(work, ignore_errors=True)
    (out_dir / "summary.json").write_text(json.dumps({
        "tags": list(TAGS), "shared_pathways": shared_pws,
        "git_commit": cns.git_commit(), "canonical": st.CANONICAL,
        "runtime_total_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=1))
    logger.info("FineST study finished in %.0fs -> %s", time.time() - t0, out_dir / "REPORT.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=800)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_study(args.out_dir, args.device, args.n_epochs)


if __name__ == "__main__":
    main()
