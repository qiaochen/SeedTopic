"""Is there cognate-specific contact signal in ligand/receptor co-expression at all?

Model-free, per dataset. For every ligand unit l and receptor unit r, the co-detection rate
C_es[l, r] = mean over edges of [L_src,l >= 1][R_dst,r >= 1] on real, null_local and null
edges, and the contact excess Q = log(C_real / C_null_local). A cognate pair's specific excess
is Q[l, r] minus the median Q over its swapped partners, (l, r') and (l', r) with r' / l' not
cognate to l / r: each gene's own spatial autocorrelation and its partner side's type
co-location cancel; communication between cognate partners does not. Cells with fewer
than MIN_CODET co-detections on null_local edges are excluded.

Reported: median and mean specific excess over seeded cognate pairs, share > 0, a sign-flip
permutation p-value of the mean (pairs as units), and the same split by neighbour rank
(nearest NEAR_K of the 6 neighbours vs the rest; contact signal should be stronger near).
Simulations use the same code (planted member pairs vs other seeded pairs) as calibration.

Outputs: results_audit/cognate_specificity.csv, cognate_specificity_pairs.csv.gz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edges import git_commit  # noqa: E402
from evaluate_ccc import POSITIVE_CONTROLS  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results_ccc"
OUT = HERE / "results_audit"
REAL = ["xenium_pf", "cosmx_nsclc", "vhd_crc", "hcc_pd1"]
MIN_CODET = 50
NEAR_K = 3
N_PERM = 10000


def codet(L, R, src, dst, sel=None) -> tuple[np.ndarray, int]:
    """Co-detection counts [n_L, n_R] over edges (optionally a boolean subset)."""
    if sel is not None:
        src, dst = src[sel], dst[sel]
    Lb = sparse.csr_matrix((L >= 1).astype(np.float32))
    Rb = sparse.csr_matrix((R >= 1).astype(np.float32))
    return np.asarray((Lb[src].T @ Rb[dst]).todense()), len(src)


def specific_excess(C_real, C_nl, n_real, n_nl, cognate: np.ndarray, pairs_lr) -> np.ndarray:
    """Per pair (l, r): Q[l, r] - median Q over swapped non-cognate partners (nan if unusable)."""
    ok = C_nl >= MIN_CODET
    Q = np.full(C_real.shape, np.nan)
    Q[ok] = np.log((C_real[ok] / n_real) / (C_nl[ok] / n_nl))
    out = np.full(len(pairs_lr), np.nan)
    for j, (l, r) in enumerate(pairs_lr):
        if not ok[l, r]:
            continue
        ref = np.concatenate([Q[l, ~cognate[l]], Q[~cognate[:, r], r]])
        ref = ref[np.isfinite(ref)]
        if len(ref) >= 3:
            out[j] = Q[l, r] - np.median(ref)
    return out


def sign_flip_p(x: np.ndarray, rng) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    obs = x.mean()
    flips = rng.choice([-1.0, 1.0], (N_PERM, len(x)))
    return float(((flips * np.abs(x)).mean(1) >= obs).mean())


def neighbour_rank(src: np.ndarray, dist: np.ndarray) -> np.ndarray:
    o = np.lexsort((dist, src))
    rank = np.empty(len(src), dtype=np.int64)
    s = src[o]
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    pos = np.arange(len(s)) - np.repeat(start, np.diff(np.r_[start, len(s)]))
    rank[o] = pos
    return rank


def analyse(name: str, d: SimpleNamespace, groups: dict, rng) -> tuple[list, pd.DataFrame]:
    cognate = (d.A_L @ d.A_R.T) > 0
    pairs_lr = list(zip(d.lig[d.seeded], d.rec[d.seeded]))
    rank = neighbour_rank(d.src, d.dist)
    res = {}
    for part, sel in (("all", None), ("near", rank < NEAR_K), ("far", rank >= NEAR_K)):
        Cr, nr = codet(d.L, d.R, d.src, d.dst, sel)
        Cn, nn = codet(d.L, d.R, d.src, d.nl_dst, sel)
        Cu, nu = codet(d.L, d.R, d.src, d.null_dst, sel)
        res[part] = specific_excess(Cr, Cn, nr, nn, cognate, pairs_lr)
        if part == "all":
            res["null_vs_null_local"] = specific_excess(Cu, Cn, nu, nn, cognate, pairs_lr)
    rows = []
    for g, m in groups.items():
        for part, v in res.items():
            x = v[m]
            fin = np.isfinite(x)
            rows.append({"dataset": name, "pair_group": g, "edges": part,
                         "n_pairs": int(m.sum()), "n_usable": int(fin.sum()),
                         "median_specific_excess": float(np.median(x[fin])) if fin.any() else np.nan,
                         "mean_specific_excess": float(x[fin].mean()) if fin.any() else np.nan,
                         "share_positive": float((x[fin] > 0).mean()) if fin.any() else np.nan,
                         "sign_flip_p": sign_flip_p(x, rng)})
    tab = pd.DataFrame({"dataset": name, "pair_idx": d.seeded, **{f"excess_{k}": v for k, v in res.items()},
                        **{f"group_{g}": m for g, m in groups.items()}})
    return rows, tab


def real(tag):
    z = np.load(RES / "edges" / tag / "edges.npz", allow_pickle=False)
    seeds = json.loads((RES / "edges" / tag / "seeds_F1.json").read_text())
    seeded = np.array(sorted({int(p) for r in seeds.values() for p in r["pairs"]}))
    names = np.array([str(p) for p in z["pair_names"]])[seeded]
    d = SimpleNamespace(L=z["L"], R=z["R"], A_L=z["A_L"], A_R=z["A_R"], lig=z["A_L"].argmax(0),
                        rec=z["A_R"].argmax(0), src=z["src"], dst=z["dst"], dist=z["dist"],
                        nl_dst=z["null_local_dst"], null_dst=z["null_dst"], seeded=seeded)
    return d, {"all_seeded": np.ones(len(seeded), bool),
               "positive_controls": np.isin(names, POSITIVE_CONTROLS)}


def sim(lib, rate, scen, seed):
    import simulate_ccc_directions as sd
    from build_edges_ccc import repair_null, stratified_permutation
    from simulate_ccc import null_local_edges
    s = sd.Sim(SimpleNamespace(seed=seed, scenario=scen, prog_rate=rate, lib_mean=lib,
                               disk_radius=sd.DISK_RADIUS, realistic=False))
    nl, _, _ = null_local_edges(s.coords, s.ct, s.src, s.dst, seed)
    one = np.zeros(len(s.dst), dtype=np.int64)
    nu, _ = repair_null(s.src, stratified_permutation(s.dst, one, seed + 500), one, None, seed + 500)
    dist = np.linalg.norm(s.coords[s.src] - s.coords[s.dst], axis=1)
    d = SimpleNamespace(L=s.L, R=s.R, A_L=s.A_L, A_R=s.A_R, lig=s.lig, rec=s.rec, src=s.src,
                        dst=s.dst, dist=dist, nl_dst=nl, null_dst=nu, seeded=s.seeded_pairs)
    planted = (s.member[s.truth["planted_programs"]].any(0) if s.truth["planted_programs"]
               else np.zeros(s.member.shape[1], bool))[s.seeded_pairs]
    return d, {"planted_member": planted, "other_seeded": ~planted}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, tabs = [], []
    sims = [(lib, rate, scen, s) for lib in (3.0, 10.0) for rate in (16.0, 64.0)
            for scen in ("clean",) for s in (0, 1, 2)]
    sims += [(10.0, 16.0, scen, 0) for scen in ("field_shared", "spill20", "null_confounded")]
    for lib, rate, scen, s in sims:
        d, g = sim(lib, rate, scen, s)
        r, t = analyse(f"sim_lib{lib:g}_rate{rate:g}_{scen}_s{s}", d, g, rng)
        rows += r
        tabs.append(t)
    for tag in REAL:
        t0 = time.time()
        d, g = real(tag)
        r, t = analyse(tag, d, g, rng)
        rows += r
        tabs.append(t)
        print(tag, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "cognate_specificity.csv", index=False)
    pd.concat(tabs, ignore_index=True).to_csv(args.out / "cognate_specificity_pairs.csv.gz",
                                              index=False)
    (args.out / "cognate_specificity_provenance.json").write_text(json.dumps({
        "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "min_codet": MIN_CODET, "near_k": NEAR_K, "n_perm": N_PERM, "sims": sims}, indent=1))
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
