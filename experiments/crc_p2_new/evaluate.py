#!/usr/bin/env python
"""Label-free evaluation of every method on the whole CRC P2 section (env: seededntm).

The section has no cell-level ground truth, so the 10 supervised metrics of the previous
benchmark (F1, Precision, Recall, AMI, ARI, AUPRC, Pearson, Spearman, RMSE, JSD vs truth)
cannot be computed. Instead:

1. Composition and confidence (per method)
   fraction of cells per argmax type; number of types that are the argmax of >= 1 cell and of
   >= 0.1% of cells; mean max proportion; mean normalised entropy H/log(K).

2. Held-out marker concordance (per method; the closest thing to accuracy without labels)
   Markers: reference Wilcoxon (P2CRC, all genes, normalize_total+log1p) with logFC > 1 and
   padj < 0.01, present in the spatial panel, and NOT in any marker list a method was given
   (reference seeds top 20, reference-free seeds, MarkerScore top 50 rule). Top 20 per type;
   types with < 5 such genes are excluded from this block. Cells are scored with
   sc.tl.score_genes on log-normalised spatial counts.
     macro_spearman   mean over types of Spearman(p_k, S_k) across cells
     specificity      macro_spearman minus the mean off-diagonal Spearman(p_k, S_j), j != k
     argmax_agreement fraction of cells where argmax_k p_k == argmax_k z(S_k)
   Caveat: full-transcriptome methods (RCTD, FlashDeconv, Cell2Location, Stereoscope, NNLS part
   of the blend, and SeedTopic's decoder) did see these genes; they are held out only from the
   explicit marker lists.
   STAMP topics are unnamed: they are mapped one-to-one to cell types by Hungarian matching on
   the Spearman matrix (optimistic for STAMP, since the evaluation signal is used for mapping).
   The same mapping is used for STAMP everywhere below.

3. Pairwise agreement between methods (argmax labels and proportions)
   ARI, AMI, label agreement, mean Jensen-Shannon divergence (base 2), flattened Pearson.

4. Spatial coherence (k = 6 nearest neighbours on cell centroids)
   neighbour label agreement, chance-corrected (obs - chance) / (1 - chance) with
   chance = sum_k f_k^2, and mean Moran's I of the proportion columns.

Outputs (outputs/eval/): annotations_all_methods.csv, composition.csv, confidence.csv,
marker_concordance.csv, per_type_marker_spearman.csv, pairwise_*.csv, spatial_coherence.csv,
heldout_markers.json, stamp_mapping.json, proportions_stamp_mapped.csv, report.md.

Usage:
    python experiments/crc_p2_new/evaluate.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

logger = C.get_logger(__name__)

HELDOUT_LOGFC = 1.0
HELDOUT_PADJ = 0.01
HELDOUT_TOP = 20
HELDOUT_MIN = 5
KNN_K = 6
MIN_TYPE_FRAC = 0.001


# ---------------------------------------------------------------- pure helpers (unit-tested)

def column_ranks(M):
    """Average ranks of each column (ties averaged), float64."""
    return np.column_stack([rankdata(M[:, j]) for j in range(M.shape[1])])


def cross_corr(A, B):
    """Pearson correlation between every column of A and every column of B (K_a x K_b).
    Constant columns give 0."""
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    na = np.sqrt((A ** 2).sum(axis=0))
    nb = np.sqrt((B ** 2).sum(axis=0))
    num = A.T @ B
    den = np.outer(na, nb)
    out = np.zeros_like(num)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def spearman_matrix(P, S):
    return cross_corr(column_ranks(P), column_ranks(S))


def hungarian_map(score_matrix):
    """score_matrix[topic, type]; returns perm with perm[type] = topic maximising total score."""
    rows, cols = linear_sum_assignment(-score_matrix)
    perm = np.empty(score_matrix.shape[1], dtype=int)
    perm[cols] = rows
    return perm


def morans_i(x, W):
    """Moran's I of vector x for a row-standardised sparse weight matrix W."""
    z = x - x.mean()
    denom = float(z @ z)
    if denom <= 0:
        return np.nan
    return float(z @ (W @ z)) / denom


def knn_weights(coords, k):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]
    n = coords.shape[0]
    rows = np.repeat(np.arange(n), k)
    W = sparse.csr_matrix((np.full(n * k, 1.0 / k), (rows, idx.ravel())), shape=(n, n))
    return W, idx


def normalised_entropy(P):
    K = P.shape[1]
    Q = np.clip(P, 1e-12, None)
    Q = Q / Q.sum(axis=1, keepdims=True)
    return -(Q * np.log(Q)).sum(axis=1) / np.log(K)


def mean_jsd(P, Q):
    P = np.clip(P, 1e-12, None); P = P / P.sum(axis=1, keepdims=True)
    Q = np.clip(Q, 1e-12, None); Q = Q / Q.sum(axis=1, keepdims=True)
    M = 0.5 * (P + Q)
    kl = lambda A, B: (A * np.log2(A / B)).sum(axis=1)
    return float(np.mean(0.5 * kl(P, M) + 0.5 * kl(Q, M)))


# ---------------------------------------------------------------- held-out markers

def explicit_marker_genes(target_types):
    excluded = set()
    for path in [C.SEEDS_PATH, C.SEEDS_REFFREE_PATH]:
        if path.exists():
            for info in C.load_seeds(path).values():
                excluded.update(info.get("features", []))
    return excluded


def derive_heldout_markers(target_types, spatial_genes):
    import scanpy as sc
    ref = sc.read_h5ad(C.REFERENCE_PATH)
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    sc.tl.rank_genes_groups(ref, groupby=C.CELL_TYPE_KEY, method="wilcoxon", n_genes=ref.n_vars)

    excluded = explicit_marker_genes(target_types)
    # MarkerScore rule from run_fair_benchmark.run_marker_scoring (top 50, logFC>0.5, padj<0.01)
    for ct in target_types:
        df = sc.get.rank_genes_groups_df(ref, group=ct)
        ms = df[(df["logfoldchanges"] > 0.5) & (df["pvals_adj"] < 0.01)]["names"].head(50).tolist()
        if len(ms) < 10:
            ms = df[df["logfoldchanges"] > 0]["names"].head(50).tolist()
        excluded.update(ms)
    ms_file = C.ARTIFACT_DIR / C.DATASET / "marker_scoring_gene_lists.json"
    if ms_file.exists():
        with open(ms_file) as f:
            for genes in json.load(f).values():
                excluded.update(genes)

    spatial_set = set(spatial_genes)
    markers = {}
    for ct in target_types:
        df = sc.get.rank_genes_groups_df(ref, group=ct)
        df = df[(df["logfoldchanges"] > HELDOUT_LOGFC) & (df["pvals_adj"] < HELDOUT_PADJ)]
        genes = [g for g in df["names"].astype(str) if g in spatial_set and g not in excluded]
        markers[ct] = genes[:HELDOUT_TOP]
    return markers, len(excluded)


def score_markers(markers, target_types):
    import scanpy as sc
    st = sc.read_h5ad(C.SPATIAL_PATH)
    sc.pp.normalize_total(st, target_sum=1e4)
    sc.pp.log1p(st)
    S = np.full((st.n_obs, len(target_types)), np.nan)
    for k, ct in enumerate(target_types):
        if len(markers[ct]) >= HELDOUT_MIN:
            sc.tl.score_genes(st, gene_list=markers[ct], score_name="_s", random_state=0)
            S[:, k] = st.obs["_s"].to_numpy()
    return S, st.obs_names.astype(str).tolist(), np.asarray(st.obsm["spatial"])


# ---------------------------------------------------------------- report helpers

def md_table(df, floatfmt="{:.4f}"):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                vals.append("nan" if np.isnan(v) else floatfmt.format(v))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def main():
    t0 = time.time()
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    target_types = C.load_target_types()
    K = len(target_types)
    logger.info(f"git commit: {C.git_hash()}; K={K}")

    available, missing = [], {}
    for m in C.ALL_METHODS:
        res = C.RESULT_DIR / f"{m}.json"
        if (C.PROP_DIR / f"{m}_proportions.csv").exists() and res.exists():
            available.append(m)
        else:
            missing[m] = "no output (failed, skipped or not run; see logs/)"
    if not C.SEEDS_REFFREE_PATH.exists():
        missing["seedtopic_reffree"] = "reference-free seed derivation failed type-collapse check or not run"
    logger.info(f"Methods with outputs: {available}; missing: {list(missing)}")
    if not available:
        raise SystemExit("No method outputs found")

    # held-out markers and scores
    import anndata as ad
    st_b = ad.read_h5ad(C.SPATIAL_PATH, backed="r")
    spatial_genes = st_b.var_names.astype(str).tolist()
    st_b.file.close()
    markers, n_excluded = derive_heldout_markers(target_types, spatial_genes)
    with open(C.EVAL_DIR / "heldout_markers.json", "w") as f:
        json.dump({"criteria": {"logfc_gt": HELDOUT_LOGFC, "padj_lt": HELDOUT_PADJ, "top": HELDOUT_TOP,
                                "min_genes": HELDOUT_MIN, "n_explicit_marker_genes_excluded": n_excluded},
                   "markers": markers}, f, indent=2)
    S, cell_ids, coords = score_markers(markers, target_types)
    scored = np.array([len(markers[ct]) >= HELDOUT_MIN for ct in target_types])
    logger.info(f"Held-out markers: {int(scored.sum())}/{K} types with >= {HELDOUT_MIN} genes")
    S_sc = S[:, scored]
    S_rank = column_ranks(S_sc)
    S_z = (S_sc - S_sc.mean(axis=0)) / np.where(S_sc.std(axis=0) > 0, S_sc.std(axis=0), 1.0)
    score_argmax = np.flatnonzero(scored)[S_z.argmax(axis=1)]

    # load proportions; map STAMP
    props = {}
    stamp_mapping = None
    for m in available:
        df = C.load_proportions(m)
        assert list(df.index) == cell_ids, f"{m}: cell order differs from spatial_adata"
        P = df.to_numpy(dtype=np.float64)
        if m in C.UNNAMED_METHODS:
            rho = np.zeros((K, K))
            rho[:, scored] = cross_corr(column_ranks(P), S_rank)
            perm = hungarian_map(rho)
            P = P[:, perm]
            stamp_mapping = {target_types[k]: f"topic_{perm[k]}" for k in range(K)}
            with open(C.EVAL_DIR / "stamp_mapping.json", "w") as f:
                json.dump({"method": "Hungarian on Spearman(topic, held-out marker score); unscored types "
                                     "assigned arbitrarily among remaining topics", "mapping": stamp_mapping}, f, indent=2)
            pd.DataFrame(P, columns=target_types, index=pd.Index(cell_ids, name="cell_id")).to_csv(
                C.EVAL_DIR / f"proportions_{m}_mapped.csv")
        props[m] = P
    labels = {m: P.argmax(axis=1) for m, P in props.items()}
    names = [C.METHOD_LABELS[m] for m in available]

    # 1. composition and confidence
    comp = pd.DataFrame({C.METHOD_LABELS[m]: np.bincount(labels[m], minlength=K) / len(cell_ids) for m in available},
                        index=pd.Index(target_types, name="cell_type")).T
    comp.index.name = "method"
    comp.to_csv(C.EVAL_DIR / "composition.csv")
    conf = pd.DataFrame({
        "n_types_argmax_ge1": [int((comp.loc[n] > 0).sum()) for n in names],
        f"n_types_argmax_ge{MIN_TYPE_FRAC:.1%}": [int((comp.loc[n] >= MIN_TYPE_FRAC).sum()) for n in names],
        "mean_max_prop": [float(props[m].max(axis=1).mean()) for m in available],
        "mean_norm_entropy": [float(normalised_entropy(props[m]).mean()) for m in available],
    }, index=pd.Index(names, name="method"))
    conf.to_csv(C.EVAL_DIR / "confidence.csv")

    # 2. held-out marker concordance
    conc_rows, per_type = {}, {}
    for m, n in zip(available, names):
        rho = cross_corr(column_ranks(props[m][:, scored]), S_rank)
        diag = np.diag(rho)
        off = rho[~np.eye(len(diag), dtype=bool)]
        conc_rows[n] = {"macro_spearman": float(diag.mean()),
                        "specificity": float(diag.mean() - off.mean()),
                        "argmax_agreement": float((labels[m] == score_argmax).mean()),
                        "n_types_scored": int(scored.sum())}
        per_type[n] = pd.Series(diag, index=np.array(target_types)[scored])
    conc = pd.DataFrame(conc_rows).T
    conc.index.name = "method"
    conc.to_csv(C.EVAL_DIR / "marker_concordance.csv")
    per_type_df = pd.DataFrame(per_type)
    per_type_df.index.name = "cell_type"
    per_type_df.to_csv(C.EVAL_DIR / "per_type_marker_spearman.csv")

    # 3. pairwise agreement
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    pw = {k: pd.DataFrame(np.nan, index=pd.Index(names, name="method"), columns=names)
          for k in ["ari", "ami", "label_agreement", "mean_jsd", "flat_pearson"]}
    for i, (mi, ni) in enumerate(zip(available, names)):
        for mj, nj in zip(available[i:], names[i:]):
            vals = {
                "ari": adjusted_rand_score(labels[mi], labels[mj]),
                "ami": adjusted_mutual_info_score(labels[mi], labels[mj]),
                "label_agreement": float((labels[mi] == labels[mj]).mean()),
                "mean_jsd": mean_jsd(props[mi], props[mj]),
                "flat_pearson": float(np.corrcoef(props[mi].ravel(), props[mj].ravel())[0, 1]),
            }
            for k, v in vals.items():
                pw[k].loc[ni, nj] = pw[k].loc[nj, ni] = v
        logger.info(f"  pairwise done for {ni}")
    for k, df in pw.items():
        df.to_csv(C.EVAL_DIR / f"pairwise_{k}.csv")

    # 4. spatial coherence
    W, nbr = knn_weights(coords, KNN_K)
    sp_rows = {}
    for m, n in zip(available, names):
        lab = labels[m]
        obs = float((lab[nbr] == lab[:, None]).mean())
        f = np.bincount(lab, minlength=K) / len(lab)
        chance = float((f ** 2).sum())
        mi_vals = [morans_i(props[m][:, k], W) for k in range(K)]
        sp_rows[n] = {"neighbour_agreement": obs, "chance_agreement": chance,
                      "chance_corrected": (obs - chance) / (1 - chance) if chance < 1 else np.nan,
                      "mean_morans_i": float(np.nanmean(mi_vals))}
    sp = pd.DataFrame(sp_rows).T
    sp.index.name = "method"
    sp.to_csv(C.EVAL_DIR / "spatial_coherence.csv")

    # annotation export
    ann = pd.DataFrame({"cell_id": cell_ids, "x_px": coords[:, 0], "y_px": coords[:, 1]})
    for m in available:
        ann[f"{m}_label"] = np.array(target_types)[labels[m]]
        ann[f"{m}_max_prop"] = props[m].max(axis=1)
    ann.to_csv(C.EVAL_DIR / "annotations_all_methods.csv", index=False)

    # report
    prov = json.load(open(C.PROVENANCE_PATH))
    parts = [
        "# CRC P2 whole-section benchmark: label-free evaluation", "",
        f"- git commit: `{C.git_hash()}`",
        f"- cells annotated: {len(cell_ids)} (of {prov['spatial']['n_cells_raw']} segmented; "
        f"{prov['spatial']['n_cells_dropped']} had zero counts on the {prov['n_hvg']}-gene panel)",
        f"- reference: {prov['reference']['sample']} {prov['reference']['label_col']}, K={K}",
        f"- methods evaluated: {', '.join(names)}",
        f"- methods missing: {json.dumps(missing) if missing else 'none'}",
        f"- held-out marker types scored: {int(scored.sum())}/{K}",
        "- no cell-level ground truth: supervised metrics (F1, Precision, Recall, AMI, ARI, AUPRC, "
        "Pearson, Spearman, RMSE, JSD vs truth) are not computable", "",
        "## Confidence", "", md_table(conf), "",
        "## Held-out marker concordance", "", md_table(conc), "",
        "## Spatial coherence", "", md_table(sp), "",
        "## Composition (fraction of cells per argmax type)", "", md_table(comp.T), "",
        "## Per-type held-out marker Spearman", "", md_table(per_type_df), "",
    ]
    for k, df in pw.items():
        parts += [f"## Pairwise {k}", "", md_table(df), ""]
    if stamp_mapping:
        parts += ["## STAMP topic mapping (Hungarian)", "", "| cell type | topic |", "|---|---|"]
        parts += [f"| {ct} | {tp} |" for ct, tp in stamp_mapping.items()] + [""]
    (C.EVAL_DIR / "report.md").write_text("\n".join(parts))
    logger.info(f"Wrote {C.EVAL_DIR / 'report.md'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
