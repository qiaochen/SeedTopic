"""Follow-up of the niche_contact_v3 TNiche calls on xenium_pf (13 seedtopic calls at BH 0.05,
12 in niche T12; negative control 0 calls; model_free 0 calls). Robustness and replication only;
the v3 design, estimator and thresholds are unchanged.

WHY
  v3 passed its pre-registered simulation validation (seeds 10-14) for seedtopic and model_free,
  so its real-data calls are interpretable. Before any biological reading, the calls must
  (a) reproduce with a fresh canonical fit, (b) replicate across the two sites of the cohort,
  (c) not be carried by one patient, and (d) have identifiable receptor drivers (the sender is
  shared by a real edge and its look-alike, so a contact contrast can only come from the
  receiver side).

STEPS
  --fit      ns.real_data("TNiche"); canonical seedtopic scores for real, null_local and
             null_local2 edges (cs.estimator_scores, as v3), saved to scores_seedtopic.npz;
             model_free scores likewise. GPU.
  --analyse  from the saved scores (CPU):
    1. Reproduction: the v3 test table (ns.niche_tests + v3 contact_table) from the refit; calls,
       overlap with the 13 v3 calls, correlation of t over all C tests.
    2. Per call (the 13 v3 calls, keyed by niche, s, r, d): per-patient Delta, share positive,
       leave-one-patient-out min |t| and sign, C_nc t, model_free t.
    3. Site replication (fixed before the per-site results are seen): sites are TILD (11 disease
       patients) and VUILD (15). A v3 call REPLICATES if its one-sample t has the pooled sign
       and one-sided p < 0.05 in EACH site separately.
    4. Cross-site discovery: BH 0.05 over all C tests within one site (discovery), then each
       discovery call tested in the other site (same sign, one-sided p < 0.05); both
       directions. C_nc treated the same way as a negative control.
    5. Drivers: for each v3 call, per receptor unit j, the receiver-side contrast
       G_j = [log(mean real-receiver count + e_j) - log(mean look-alike count + e_j)] in the
       niche minus the same in the reference niches, counts per 10,000 library, one-sample t
       over patients; and the same for receiver library size.

  --robust   (after --analyse; written after its results were seen, so descriptive):
    6. Denominator: each call with the look-alike denominator null_local2, and with the mean
       of null_local and null_local2 (the four SMCs/Pericytes -> Venous calls had C_nc t 2.1-3.5,
       i.e. part of their Delta may be null_local noise shared by C and C_nc).
    7. Sender dose-response (communication vs co-location): in the call's niche, per patient,
       real-vs-look-alike contrast of the receiver's program receptors (per 10,000 library)
       on edges whose sender expresses the program's ligands (sum > 0) minus edges whose sender
       does not; one-sample t over patients. Co-location alone predicts no difference.
       Also the sender ligand units' mean expression (niche vs reference) for context.

  --state    (after --robust; design fixed here before its results were seen, still post hoc
             relative to the v3 calls): shared-state control for the calls in STATE_NICHES (the
             T3 CEACAM calls, the only ones with a sender dose-response in step 7). CEACAM5 is
             both a ligand and a receptor unit, so neighbouring cells sharing an epithelial
             state would also produce step 7's pattern.
    8. State markers, from the full panel (cells.h5ad, raw counts), excluding every gene of any
       ligand or receptor unit and the CEACAM family, expressed (> 0) in >= MARKER_MIN_SHARE
       of the cells used, top N_MARKERS by Pearson correlation of log1p(per 10,000 library):
         sender markers   - with the program-ligand sum, over sender-type cells in the niche;
         receiver markers - with the program-receptor sum, over receiver-type cells in the niche.
       (a) Sender control: step 7 with the sender split by marker > 0 instead of ligands > 0
           (outcome still the receiver program receptors); plus the per-patient paired
           difference, ligand split minus marker split.
       (b) Receiver control: step 7's ligand split, with the outcome the receiver marker
           instead of the program receptors.
       Reading: communication predicts ligand > marker in (a) and no excess in (b); a shared
       state predicts similar values in (a) and a positive excess in (b). Limitation for (a):
       a marker is a noisier proxy of the state than CEACAM5 itself, so (b) is the cleaner test.
       Step 7's ligand row is recomputed as a consistency check.

RESULTS (--analyse, job 5983583, git 3f369e5)
  Reproduction: refit C calls 13 = v3 13 (t correlation 1.000); C_nc 0. Site replication: 13 of
  13 (pooled sign, one-sided p < 0.05 in TILD and in VUILD); leave-one-patient-out min |t| 4.0,
  sign kept in all. Cross-site discovery: TILD -> 1 call, VUILD -> 2, all 3 replicated; C_nc 0;
  model_free 0. Drivers: every T12 call is carried by receiver ACKR1 (t 3.0-5.3); the two T3
  calls by receiver CEACAM6 / CEACAM5.

Outputs: results_tniche_followup/{scores_*.npz, reproduction.csv, calls_followup.csv,
         site_tests.csv, cross_site.csv, drivers.csv, report.md, robust.csv, dose.csv,
         robust.md, state.csv, state.md}

Usage:
  python experiments/cellpair/tniche_followup.py --fit
  python experiments/cellpair/tniche_followup.py --analyse
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import niche_study as ns  # noqa: E402

OUT = HERE / "results_tniche_followup"
V3_TESTS = HERE / "results_niche_contact_v3" / "real_xenium_pf_TNiche" / "tests.csv.gz"
NICHE_COL = "TNiche"
SITES = ("TILD", "VUILD")
P_REP = 0.05
LIB_SCALE = 1e4
STATE_NICHES = ("T3",)
N_MARKERS = 5
MARKER_MIN_SHARE = 0.10


def site_of(unit_name: str) -> str:
    for s in sorted(SITES, key=len, reverse=True):
        if unit_name.startswith(s):
            return s
    raise ValueError(unit_name)


def one_sided(t, n, sign):
    p2 = 2 * stats.t.sf(np.abs(t), np.maximum(n - 1, 1))
    return np.where(np.sign(t) == sign, p2 / 2, 1 - p2 / 2)


def load():
    data, info = ns.real_data(NICHE_COL)
    names = [nm.split("|")[0] for nm, m in zip(data.unit_names, data.unit_mask) if m]
    if names != info["units"]:
        raise ValueError("analysed units differ from v3")
    return data, info, names


def fit(device: str):
    import seedtopic_ccc as st

    data, info, _ = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for est in cs.ESTIMATORS:
        t0 = time.time()
        sc, est_info = cs.estimator_scores(est, data, OUT / f"work_{est}", device,
                                           st.CANONICAL["n_epochs"])
        np.savez(OUT / f"scores_{est}.npz", **{k: v.astype(np.float32) for k, v in sc.items()})
        (OUT / f"scores_{est}.json").write_text(json.dumps(
            {"info": est_info, "git": cs.git_commit(), "canonical": st.CANONICAL,
             "seeds_path": data.seeds_path, "edges_path": data.edges_path}, default=str))
        print(f"{est}: scores in {time.time() - t0:.0f}s {est_info.get('n_epochs_run', '')}",
              flush=True)


def unit_components(data, sc):
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    keep = data.unit_mask[data.unit[data.src]]
    src, dst = data.src[keep], data.dst[keep]
    S_ = {k: v[keep] for k, v in sc.items()}
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    unit = np.where(data.unit_mask[data.unit], remap[data.unit], 0)
    U, G = int(data.unit_mask.sum()), data.n_groups
    comp = cs.components(S_["real"], S_["null_local"], S_["null_local2"], src, dst, data.ct,
                         unit * G + data.group, data.n_types, U * G, eps)
    return comp, U, G


def delta(comp, c, U, G, k, ref):
    V = comp[c].reshape((U, G) + comp[c].shape[1:])
    return V[:, k] - V[:, ref]


def ttest(x):
    x = x[np.isfinite(x)]
    if len(x) < cs.MIN_UNITS or x.std(ddof=1) == 0:
        return len(x), np.nan, np.nan, np.nan
    t, p = stats.ttest_1samp(x, 0.0)
    return len(x), float(x.mean()), float(t), float(p)


def analyse():
    data, info, names = load()
    site = np.array([site_of(n) for n in names])
    dis = info["disease_niches"]
    ref = data.ref
    S, D = data.n_types, len(data.program_names)
    tn, pn = data.type_names, data.program_names
    v3t = pd.read_csv(V3_TESTS)
    v3calls = v3t[(v3t.estimator == "seedtopic") & (v3t.component == "C") & v3t.call]
    keys = list(zip(v3calls.niche, v3calls.s, v3calls.r, v3calls.d))
    lines = ["# TNiche follow-up of the v3 seedtopic calls (xenium_pf)", "",
             f"Sites: {', '.join(f'{s} {int((site == s).sum())} patients' for s in SITES)}."]
    comps, tabs = {}, {}
    for est in cs.ESTIMATORS:
        z = np.load(OUT / f"scores_{est}.npz")
        sc = {k: z[k].astype(np.float64) for k in ("real", "null_local", "null_local2")}
        comps[est] = unit_components(data, sc)
        comp, U, G = comps[est]
        df = ns.niche_tests(comp, U, G, data.niches, ref, cs.MIN_UNITS)
        df.insert(0, "estimator", est)
        tabs[est] = v3.contact_table(df)

    # 1. reproduction
    new = tabs["seedtopic"]
    m = new.merge(v3t[v3t.estimator == "seedtopic"], on=["component", "niche", "s", "r", "d"],
                  suffixes=("", "_v3"))
    rep_rows = []
    for c in ("C", "C_nc"):
        g = m[m.component == c]
        rep_rows.append({"component": c, "tests": len(g), "calls_refit": int(g.call.sum()),
                         "calls_v3": int(g.call_v3.sum()),
                         "calls_both": int((g.call & g.call_v3).sum()),
                         "t_correlation": float(np.corrcoef(g.t, g.t_v3)[0, 1])})
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(OUT / "reproduction.csv", index=False)
    lines += ["", "## 1. Reproduction with a fresh canonical fit", "", md(rep)]
    newcalls = new[(new.component == "C") & new.call]
    lines += ["", "Refit calls:", "",
              md(named(newcalls, dis, tn, pn)[["niche_name", "sender", "receiver", "program",
                                               "n_units", "effect", "t", "q"]])]

    # 2-3. per call
    rows, site_rows = [], []
    for (k, s, r, d) in keys:
        comp, U, G = comps["seedtopic"]
        x = delta(comp, "C", U, G, k, ref)[:, s, r, d]
        xn = delta(comp, "C_nc", U, G, k, ref)[:, s, r, d]
        cm, Um, Gm = comps["model_free"]
        xm = delta(cm, "C", Um, Gm, k, ref)[:, s, r, d]
        n, mean, t, p = ttest(x)
        sign = np.sign(t)
        loo = [ttest(np.delete(x, i))[2] for i in np.flatnonzero(np.isfinite(x))]
        fin = x[np.isfinite(x)]
        row = {"niche": dis[k], "sender": tn[s], "receiver": tn[r], "program": pn[d],
               "n": n, "mean_delta": mean, "t": t, "p": p,
               "share_same_sign": float((np.sign(fin) == sign).mean()),
               "loo_min_abs_t": float(np.nanmin(np.abs(loo))),
               "loo_sign_kept": bool(np.all(np.sign(loo) == sign)),
               "C_nc_t": ttest(xn)[2], "model_free_t": ttest(xm)[2]}
        rep_all = True
        for st_ in SITES:
            ns_, ms_, ts_, ps_ = ttest(x[site == st_])
            p1 = float(one_sided(ts_, ns_, sign)) if np.isfinite(ts_) else np.nan
            ok = bool(np.isfinite(p1) and p1 < P_REP)
            rep_all &= ok
            row.update({f"{st_}_n": ns_, f"{st_}_mean": ms_, f"{st_}_t": ts_,
                        f"{st_}_p_one_sided": p1, f"{st_}_ok": ok})
            site_rows.append({"niche": dis[k], "sender": tn[s], "receiver": tn[r],
                              "program": pn[d], "site": st_, "n": ns_, "mean_delta": ms_,
                              "t": ts_, "p_one_sided": p1, "ok": ok})
        row["replicates"] = rep_all
        rows.append(row)
    calls = pd.DataFrame(rows)
    calls.to_csv(OUT / "calls_followup.csv", index=False)
    pd.DataFrame(site_rows).to_csv(OUT / "site_tests.csv", index=False)
    lines += ["", "## 2-3. The 13 v3 calls: robustness and site replication",
              "", f"Replicates (pooled sign, one-sided p < {P_REP} in each site): "
              f"{int(calls.replicates.sum())} of {len(calls)}.", "", md(calls)]

    # 4. cross-site discovery
    cross = []
    lines += ["", "## 4. Cross-site discovery and replication", ""]
    for est in cs.ESTIMATORS:
        comp, U, G = comps[est]
        for disc, test in ((SITES[0], SITES[1]), (SITES[1], SITES[0])):
            for c in ("C", "C_nc"):
                recs = []
                for k in data.niches:
                    V = delta(comp, c, U, G, k, ref).reshape(U, -1)
                    rd = ns.one_sample(V[site == disc], cs.MIN_UNITS)
                    rt = ns.one_sample(V[site == test], cs.MIN_UNITS)
                    idx = np.flatnonzero(rd["tested"])
                    for j in idx:
                        recs.append((k, j, rd["t"][j], rd["p"][j], rd["n"][j], rt["t"][j],
                                     rt["n"][j], bool(rt["tested"][j])))
                f = pd.DataFrame(recs, columns=["k", "j", "t_disc", "p_disc", "n_disc",
                                                "t_test", "n_test", "tested_test"])
                f["q_disc"] = cs.bh(f.p_disc.to_numpy())
                hit = f[f.q_disc < v3.FDR_CALL].copy()
                hit["p_test"] = [float(one_sided(a, b, np.sign(c_))) if ok else np.nan
                                 for a, b, c_, ok in zip(hit.t_test, hit.n_test, hit.t_disc,
                                                         hit.tested_test)]
                hit["replicated"] = hit.p_test < P_REP
                for _, h in hit.iterrows():
                    s_, rr, dd = int(h.j) // (S * D), (int(h.j) // D) % S, int(h.j) % D
                    cross.append({"estimator": est, "component": c, "discovery": disc,
                                  "replication": test, "niche": dis[int(h.k)],
                                  "sender": tn[s_], "receiver": tn[rr], "program": pn[dd],
                                  "t_disc": h.t_disc, "q_disc": h.q_disc, "t_test": h.t_test,
                                  "n_test": h.n_test, "p_test": h.p_test,
                                  "replicated": bool(h.replicated)})
                lines.append(f"- {est} {c}: discovery {disc} -> {len(hit)} calls of {len(f)} "
                             f"tests; replicated in {test}: {int(hit.replicated.sum())}")
    cx = pd.DataFrame(cross)
    cx.to_csv(OUT / "cross_site.csv", index=False)
    if len(cx):
        lines += ["", md(cx)]

    # 5. drivers
    L_lib = data.lib
    Rn = data.R / np.maximum(L_lib, 1)[:, None] * LIB_SCALE
    rec_units = [f.split(":", 1)[1] for f in data.feats if f.startswith("R:")]
    if len(rec_units) != data.R.shape[1]:
        raise ValueError("receptor features and R columns differ")
    prog_rec = {pn[i]: {f.split(":", 1)[1] for f in data.seeds[pn[i]]["features"]
                        if f.startswith("R:")} for i in range(D)}
    keep = data.unit_mask[data.unit[data.src]]
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    eu = remap[data.unit[data.src]]
    grp = data.group[data.src]
    drv = []
    for (k, s, r, d) in keys:
        e_all = np.flatnonzero(keep & (data.ct[data.src] == s) & (data.ct[data.dst] == r)
                               & ((grp == k) | (grp == ref)))
        U = int(data.unit_mask.sum())
        feats = {**{u: Rn[:, j] for j, u in enumerate(rec_units)}, "library": L_lib}
        for fname, vals in feats.items():
            e_j = 0.01 * max(vals.mean(), 1e-12)
            G_u = np.full(U, np.nan)
            for u in range(U):
                parts = []
                for g in (k, ref):
                    e = e_all[(eu[e_all] == u) & (grp[e_all] == g)]
                    if len(e) < cs.MIN_EDGES:
                        break
                    parts.append(np.log(vals[data.dst[e]].mean() + e_j)
                                 - np.log(vals[data.nl_dst[e]].mean() + e_j))
                if len(parts) == 2:
                    G_u[u] = parts[0] - parts[1]
            n, mean, t, p = ttest(G_u)
            drv.append({"niche": dis[k], "sender": tn[s], "receiver": tn[r], "program": pn[d],
                        "feature": fname, "in_program": fname in prog_rec[pn[d]],
                        "n": n, "mean_G": mean, "t": t, "p": p})
    dv = pd.DataFrame(drv)
    dv.to_csv(OUT / "drivers.csv", index=False)
    lines += ["", "## 5. Receiver-side drivers (top 5 receptor units by |t| per call, plus "
              "library)", ""]
    for key, g in dv.groupby(["niche", "sender", "receiver", "program"], sort=False):
        top = pd.concat([g[g.feature != "library"].reindex(
            g[g.feature != "library"].t.abs().sort_values(ascending=False).index).head(5),
            g[g.feature == "library"]])
        lines += [f"### {' / '.join(key)}", "", md(top[["feature", "in_program", "n", "mean_G",
                                                         "t", "p"]]), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def robust():
    data, info, names = load()
    dis, ref = info["disease_niches"], data.ref
    tn, pn = data.type_names, data.program_names
    v3t = pd.read_csv(V3_TESTS)
    v3calls = v3t[(v3t.estimator == "seedtopic") & (v3t.component == "C") & v3t.call]
    keys = list(zip(v3calls.niche, v3calls.s, v3calls.r, v3calls.d))
    z = np.load(OUT / "scores_seedtopic.npz")
    sc = {k: z[k].astype(np.float64) for k in ("real", "null_local", "null_local2")}
    alt = {"null_local": sc,
           "null_local2": {"real": sc["real"], "null_local": sc["null_local2"],
                           "null_local2": sc["null_local"]},
           "mean_of_two": {"real": sc["real"],
                           "null_local": 0.5 * (sc["null_local"] + sc["null_local2"]),
                           "null_local2": sc["null_local2"]}}
    comps = {nm: unit_components(data, s) for nm, s in alt.items()}
    rows = []
    for (k, s, r, d) in keys:
        row = {"niche": dis[k], "sender": tn[s], "receiver": tn[r], "program": pn[d]}
        for nm, (comp, U, G) in comps.items():
            n, mean, t, p = ttest(delta(comp, "C", U, G, k, ref)[:, s, r, d])
            row.update({f"{nm}_n": n, f"{nm}_mean": mean, f"{nm}_t": t, f"{nm}_p": p})
        rows.append(row)
    rb = pd.DataFrame(rows)
    rb.to_csv(OUT / "robust.csv", index=False)

    lib = np.maximum(data.lib, 1)
    lig_units = [f.split(":", 1)[1] for f in data.feats if f.startswith("L:")]
    rec_units = [f.split(":", 1)[1] for f in data.feats if f.startswith("R:")]
    if len(lig_units) != data.L.shape[1] or len(rec_units) != data.R.shape[1]:
        raise ValueError("feature names and L / R columns differ")
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    keep = data.unit_mask[data.unit[data.src]]
    eu = remap[data.unit[data.src]]
    grp = data.group[data.src]
    U = int(data.unit_mask.sum())
    dose, ligs = [], []
    for (k, s, r, d) in keys:
        f = data.seeds[pn[d]]["features"]
        li = [lig_units.index(x[2:]) for x in f if x.startswith("L:")]
        ri = [rec_units.index(x[2:]) for x in f if x.startswith("R:")]
        Ls = data.L[:, li].sum(1)
        Rr = data.R[:, ri].sum(1) / lib * LIB_SCALE
        e_ty = keep & (data.ct[data.src] == s) & (data.ct[data.dst] == r)
        e_k = np.flatnonzero(e_ty & (grp == k))
        e_ref = np.flatnonzero(e_ty & (grp == ref))
        e_j = 0.01 * max(Rr[data.dst[e_k]].mean(), 1e-12)
        D_u, share = np.full(U, np.nan), np.full(U, np.nan)
        for u in range(U):
            e = e_k[eu[e_k] == u]
            hi = Ls[data.src[e]] > 0
            if hi.sum() < cs.MIN_EDGES // 2 or (~hi).sum() < cs.MIN_EDGES // 2:
                continue
            c = [np.log(Rr[data.dst[e[g]]].mean() + e_j) - np.log(Rr[data.nl_dst[e[g]]].mean()
                                                                  + e_j) for g in (hi, ~hi)]
            D_u[u], share[u] = c[0] - c[1], hi.mean()
        n, mean, t, p = ttest(D_u)
        dose.append({"niche": dis[k], "sender": tn[s], "receiver": tn[r], "program": pn[d],
                     "ligands": ",".join(lig_units[i] for i in li),
                     "receptors": ",".join(rec_units[i] for i in ri), "n": n,
                     "share_senders_expressing": float(np.nanmean(share)),
                     "mean_diff_expressing_minus_not": mean, "t": t, "p": p})
        for i in li:
            x = data.L[:, i] / lib * LIB_SCALE
            a_k = x[np.unique(data.src[e_k])].mean() if len(e_k) else np.nan
            a_r = x[np.unique(data.src[e_ref])].mean() if len(e_ref) else np.nan
            ligs.append({"niche": dis[k], "sender": tn[s], "program": pn[d],
                         "ligand": lig_units[i], "mean_in_niche": a_k, "mean_in_reference": a_r,
                         "share_expressing_in_niche": float((x[np.unique(data.src[e_k])] > 0)
                                                            .mean()) if len(e_k) else np.nan})
    ds = pd.DataFrame(dose)
    ds.to_csv(OUT / "dose.csv", index=False)
    lg = pd.DataFrame(ligs).drop_duplicates(["niche", "sender", "ligand"])
    lg.to_csv(OUT / "sender_ligands.csv", index=False)
    lines = ["# TNiche follow-up: denominators and sender dose-response (descriptive)", "",
             "## 6. Each call with three look-alike denominators", "", md(rb), "",
             "## 7. Sender dose-response: receiver program-receptor contact excess, senders "
             "expressing the program ligands minus senders not expressing them (in the niche)",
             "", md(ds), "", "## Sender ligand expression (per 10,000 library)", "", md(lg)]
    (OUT / "robust.md").write_text("\n".join(lines))
    print("\n".join(lines))


def expression(data):
    import anndata as ad

    a = ad.read_h5ad(data.input_path)
    X = a.X.tocsc().astype(np.float64)
    if not np.allclose(np.asarray(X.sum(1)).ravel(), data.lib):
        raise ValueError("panel row sums differ from data.lib")
    return X, list(map(str, a.var_names))


def dose_diff(split, y, e, eu, U, data):
    """Per patient: contrast of y (receiver vs look-alike) on edges with split[src] minus
    edges without; step 7's rule (>= MIN_EDGES // 2 edges in each part)."""
    e_j = 0.01 * max(y[data.dst[e]].mean(), 1e-12)
    D = np.full(U, np.nan)
    for u in range(U):
        eu_ = e[eu[e] == u]
        hi = split[data.src[eu_]]
        if hi.sum() < cs.MIN_EDGES // 2 or (~hi).sum() < cs.MIN_EDGES // 2:
            continue
        c = [np.log(y[data.dst[eu_[g]]].mean() + e_j) - np.log(y[data.nl_dst[eu_[g]]].mean()
                                                               + e_j) for g in (hi, ~hi)]
        D[u] = c[0] - c[1]
    return D


def top_markers(X, genes, cells, score, lib, exclude):
    Z = np.log1p(X[cells].toarray() / lib[cells, None] * LIB_SCALE)
    s = np.log1p(score[cells] / lib[cells] * LIB_SCALE)
    share = (Z > 0).mean(0)
    Zc, sc_ = Z - Z.mean(0), s - s.mean()
    den = np.sqrt((Zc ** 2).sum(0) * (sc_ ** 2).sum())
    r = np.where(den > 0, Zc.T @ sc_ / np.where(den > 0, den, 1), np.nan)
    ok = [i for i in range(len(genes)) if genes[i] not in exclude
          and not genes[i].startswith("CEACAM") and share[i] >= MARKER_MIN_SHARE
          and np.isfinite(r[i])]
    ok = sorted(ok, key=lambda i: -r[i])[:N_MARKERS]
    return [(genes[i], float(r[i]), float(share[i])) for i in ok]


def state():
    data, info, names = load()
    dis, ref = info["disease_niches"], data.ref
    tn, pn = data.type_names, data.program_names
    v3t = pd.read_csv(V3_TESTS)
    v3calls = v3t[(v3t.estimator == "seedtopic") & (v3t.component == "C") & v3t.call]
    keys = [kk for kk in zip(v3calls.niche, v3calls.s, v3calls.r, v3calls.d)
            if dis[kk[0]] in STATE_NICHES]
    if not keys:
        raise ValueError(f"no v3 calls in {STATE_NICHES}")
    X, genes = expression(data)
    lib = np.maximum(data.lib, 1).astype(np.float64)
    lig_units = [f.split(":", 1)[1] for f in data.feats if f.startswith("L:")]
    rec_units = [f.split(":", 1)[1] for f in data.feats if f.startswith("R:")]
    exclude = {g for u in lig_units + rec_units for g in u.split("_")}
    remap = np.full(data.n_units, -1)
    remap[np.flatnonzero(data.unit_mask)] = np.arange(int(data.unit_mask.sum()))
    keep = data.unit_mask[data.unit[data.src]]
    eu = remap[data.unit[data.src]]
    grp = data.group[data.src]
    U = int(data.unit_mask.sum())
    cell_ok = data.unit_mask[data.unit]
    ref_dose = pd.read_csv(OUT / "dose.csv")
    rows, mk_rows = [], []
    for (k, s, r, d) in keys:
        f = data.seeds[pn[d]]["features"]
        li = [lig_units.index(x[2:]) for x in f if x.startswith("L:")]
        ri = [rec_units.index(x[2:]) for x in f if x.startswith("R:")]
        Ls = data.L[:, li].sum(1).astype(np.float64)
        Rs = data.R[:, ri].sum(1).astype(np.float64)
        Rr = Rs / lib * LIB_SCALE
        e_k = np.flatnonzero(keep & (data.ct[data.src] == s) & (data.ct[data.dst] == r)
                             & (grp == k))
        base = {"niche": dis[k], "sender": tn[s], "receiver": tn[r], "program": pn[d]}
        D_lig = dose_diff(Ls > 0, Rr, e_k, eu, U, data)
        n, mean, t, p = ttest(D_lig)
        rows.append({**base, "control": "ligand split (step 7)", "marker": "",
                     "n": n, "mean": mean, "t": t, "p": p})
        chk = ref_dose[(ref_dose.niche == dis[k]) & (ref_dose.sender == tn[s])
                       & (ref_dose.receiver == tn[r]) & (ref_dose.program == pn[d])]
        if len(chk) != 1 or not np.isclose(chk.t.iloc[0], t, equal_nan=True):
            raise ValueError(f"step 7 not reproduced for {base}")
        c_s = np.flatnonzero(cell_ok & (data.ct == s) & (data.group == k))
        c_r = np.flatnonzero(cell_ok & (data.ct == r) & (data.group == k))
        for side, cells, score in (("sender", c_s, Ls), ("receiver", c_r, Rs)):
            for g, rho, share in top_markers(X, genes, cells, score, lib, exclude):
                mk_rows.append({**base, "side": side, "marker": g, "pearson_r": rho,
                                "share_expressing": share, "n_cells": len(cells)})
                x = np.asarray(X[:, genes.index(g)].todense()).ravel()
                if side == "sender":
                    D_m = dose_diff(x > 0, Rr, e_k, eu, U, data)
                    n, mean, t, p = ttest(D_m)
                    rows.append({**base, "control": "(a) sender split by marker", "marker": g,
                                 "n": n, "mean": mean, "t": t, "p": p})
                    n, mean, t, p = ttest(D_lig - D_m)
                    rows.append({**base, "control": "(a) ligand split minus marker split",
                                 "marker": g, "n": n, "mean": mean, "t": t, "p": p})
                else:
                    D_m = dose_diff(Ls > 0, x / lib * LIB_SCALE, e_k, eu, U, data)
                    n, mean, t, p = ttest(D_m)
                    rows.append({**base, "control": "(b) receiver marker as outcome",
                                 "marker": g, "n": n, "mean": mean, "t": t, "p": p})
    st_ = pd.DataFrame(rows)
    mk = pd.DataFrame(mk_rows)
    st_.to_csv(OUT / "state.csv", index=False)
    mk.to_csv(OUT / "state_markers.csv", index=False)
    lines = ["# TNiche follow-up: shared-state control for the CEACAM calls (descriptive)", "",
             "## 8. Markers", "", md(mk), "", "## 8. Controls", "", md(st_)]
    (OUT / "state.md").write_text("\n".join(lines))
    print("\n".join(lines))


def named(df, dis, tn, pn):
    d = df.copy()
    d["niche_name"] = [dis[k] for k in d.niche]
    d["sender"], d["receiver"] = [tn[x] for x in d.s], [tn[x] for x in d.r]
    d["program"] = [pn[x] for x in d.d]
    return d


def md(df: pd.DataFrame) -> str:
    from summarize_condition_study import md as _md

    return _md(df.reset_index(drop=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit", action="store_true")
    g.add_argument("--analyse", action="store_true")
    g.add_argument("--robust", action="store_true")
    g.add_argument("--state", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.fit:
        fit(args.device)
    elif args.robust:
        robust()
    elif args.state:
        state()
    else:
        analyse()


if __name__ == "__main__":
    main()
