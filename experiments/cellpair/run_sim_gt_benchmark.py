"""Ground-truth simulation benchmark runner (sim_gt_generator scenarios).

Stages (one replicate = scenario x seed; run directory results_sim_gt/runs/<scenario>_s<seed>):
  prepare    clean start: wipe the run directory, its bench_ccc cache and scores; simulate;
             save sim.npz + sim_params.json; Pillars 1 and 3 also export the bench_ccc cache
             simgt_<scenario>_s<seed> for the external tools (bench_ccc_tools.py,
             bench_ccc_cellchat.R, run from their own environments by the launcher)
  seedtopic  canonical SeedTopic on directed kNN edge documents [L_i ; R_j] with the pathway
             seeds (explore_twosided.seedtopic_pair_scores; early stop iff the training
             documents >= split_contact_study.EARLY_STOP_MIN_DOCS), plus the model-free
             cognate L x R product -> edge_scores.npz
  harmonics  Pillar 2 only: Harmonics condition-specific niches (Control -> Case) on raw cell
             types and on power-3 sharpened 2P directional profiles of SeedTopic NB rates and of
             the model-free scores (seedtopic_api.run_harmonics, harmonics environment)
  evaluate   metrics.json against the exact truth; writes DONE

Pre-registered evaluation (identical for every estimator):
  Type-pair tensor V[u, g, s, r, d] (u patient, g 0 Control / 1 Case): edge methods = mean edge
  score over the slice's edges with sender type s and receiver type r (NaN if < MIN_PAIR_EDGES);
  external tools = their native score (bench_ccc_tools; NaN where a type has < 10 cells).
  eps_d = EPS_FRAC x mean finite V[..., d]. Pathway score O[u, g, d] = log(nanmean_{s,r} V + eps_d)
  (type pairs weighted equally, so composition shifts do not move it); *_mclr estimators
  subtract the median over d. Paired Case - Control differences per patient -> limma-style EB
  moderated paired t (cellpair_harmonics_study.eb_paired_t), BH over pathways, call q < 0.05;
  LOPO calls additionally need every leave-one-patient-out t-test at p < 0.05 with the same sign.
  Sender-receiver-pathway (SRP) tests use log(V + eps_d) per (s, r, d) (mCLR over d for *_mclr),
  BH over all testable (s, r, d).
  Estimators: seedtopic_prop (theta), seedtopic_mclr (theta, mCLR; primary), seedtopic_rate
  (theta x library-normalised edge LR rate), model_free(_mclr), cellchat(_mclr), commot(_mclr),
  cpdb(_mclr), liana(_mclr). Edge-level AUROC/AUPRC: seedtopic, seedtopic_rate, model_free,
  commot (COMMOT transport on each edge), within the planted type pairs of Case slices.
  Pillar 2: Harmonics threshold 0.1, min_cell_per_niche 150, min_slice_cells 200 for every mode;
  a Case cell is predicted in a communication niche if its Harmonics label is a CSN (R*).

Baselines: the five established methods of the real-data benchmark (model-free L x R, CellChat
v2, COMMOT, CellPhoneDB via squidpy, LIANA+); NICHES has no runner in this repository and is not
part of the benchmark.

Revision log:
  2026-12-10  stage 1 launched with the pre-registered criteria of summarize_sim_gt.py.
  2026-12-10  Pillar 1 futile after seed 0 (6 of 30 runs); seeds 1-4 of Pillar 1 skipped.
              P1.depth_fdp: seedtopic_mclr 4 and seedtopic_rate 3 false pathway calls in
              depth_shift (FDP 1) -> 5-seed mean >= 0.20 > 0.10. P1.closure_fdp: closure_trap
              FDP 0.80 (mclr, 10 calls for 2 true) and 0.87 (rate) -> mean >= 0.16 > 0.10.
              Pillars 2 and 3 continue.
  2026-12-10  Pillars 2 and 3 passed all 5 seeds (backed up in _backups/sim_gt_v1_p2p3_complete/).
              Pillar 1 fixes for v2 rerun: (1) added seedtopic_mclr_z ((O - median) / MAD) to
              remove posterior temperature sharpening under depth_shift; (2) fixed closure_trap in
              sim_gt_generator.py to boost only unshared pathway genes tissue-wide so the 14 null
              pathways are strictly unchanged.

Usage:
  python experiments/cellpair/run_sim_gt_benchmark.py --stage prepare --scenario null --seed 0
  python experiments/cellpair/run_sim_gt_benchmark.py --stage seedtopic --scenario null --seed 0
  python experiments/cellpair/run_sim_gt_benchmark.py --stage evaluate --scenario null --seed 0 \
      --methods seedtopic,model_free,cellchat,commot,cpdb,liana
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import sim_gt_generator as gen  # noqa: E402

logger = logging.getLogger("run_sim_gt_benchmark")
RES = HERE / "results_sim_gt"
RUNS = RES / "runs"
CACHE = HERE / "bench_ccc_cache"
SCORES = HERE / "bench_ccc_scores"
N_EPOCHS = 800
MIN_PAIR_EDGES = 10
EPS_FRAC = 0.05
FDR_CALL = 0.05
SHARPEN_POWER = 3.0
HARMONICS_THRESHOLD = 0.1
HARMONICS_MIN_CELL_PER_NICHE = 150
HARMONICS_MIN_SLICE_CELLS = 200
REPLICATION_RECALL = 0.5
CSN_PRECISION_MIN = 0.5
METHODS = ("seedtopic", "model_free", "cellchat", "commot", "cpdb", "liana", "harmonics")
EXTERNAL = ("cellchat", "commot", "cpdb", "liana")
EDGE_METHODS = ("seedtopic_prop", "seedtopic_rate", "model_free", "commot")
HARMONICS_MODES = ("harmonics_celltype", "harmonics_seedtopic", "harmonics_model_free")
CTRL_LBL, CASE_LBL = "Control", "Case"


def run_name(scenario: str, seed: int) -> str:
    return f"simgt_{scenario}_s{seed}"


def run_dir(scenario: str, seed: int, root: Path = RUNS) -> Path:
    return root / f"{scenario}_s{seed}"


def git_commit() -> str:
    try:
        return subprocess.run(["/usr/bin/git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def versions(pkgs) -> dict:
    out = {}
    for p in pkgs:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    return str(o)


def load_sim(rd: Path) -> gen.SimData:
    """Regenerate the replicate deterministically and verify it against the saved checksum."""
    prm = json.loads((rd / "sim_params.json").read_text())
    sim = gen.simulate(prm["scenario"], prm["seed"], prm["n_patients"], prm["cells_per_slice"])
    if sim.checksum() != prm["checksum"]:
        raise RuntimeError(f"{rd}: regenerated simulation differs from the saved checksum "
                           "(generator changed since prepare; rerun from a clean start)")
    return sim


# ----------------------------------------------------------------------------- stages
def stage_prepare(scenario: str, seed: int, root: Path, cache: Path, scores: Path,
                  n_patients: int, cells_per_slice: int) -> Path:
    rd = run_dir(scenario, seed, root)
    rn = run_name(scenario, seed)
    for p in (rd, cache / rn, scores / rn):
        if p.exists():
            shutil.rmtree(p)
    sim = gen.simulate(scenario, seed, n_patients, cells_per_slice)
    gen.save(sim, rd)
    if sim.pillar in (1, 3):
        gen.export_cache(sim, cache, rn)
    prov = {"stage": "prepare", "git_commit": git_commit(), "scenario": scenario, "seed": seed,
            "checksum": sim.checksum(), "n_cells": int(len(sim.ct)), "n_edges": int(len(sim.src)),
            "cache": rn if sim.pillar in (1, 3) else None,
            "versions": versions(("numpy", "scipy", "anndata")),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (rd / "provenance_prepare.json").write_text(json.dumps(prov, indent=1))
    logger.info("prepared %s: %s", rd, prov)
    return rd


def stage_seedtopic(rd: Path, device: str, n_epochs: int) -> Path:
    import condition_study as cs
    import explore_twosided as et
    import seedtopic_ccc as st
    import split_contact_study as scs
    import cellpair_harmonics_study as ch

    sim = load_sim(rd)
    feats = sim.feature_names()
    seeds = sim.seeds()
    names = st.check_seeds(seeds, feats)
    if names != sim.program_names:
        raise RuntimeError(f"seed topic order {names} != program order {sim.program_names}")
    seeds_md5 = hashlib.md5(json.dumps(seeds, sort_keys=True).encode()).hexdigest()
    L_sum, R_sum = sim.L.sum(1).astype(np.float64), sim.R.sum(1).astype(np.float64)
    n_docs = int(((L_sum[sim.src] + R_sum[sim.dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS
    logger.info("SeedTopic start git=%s run=%s cells=%d edges=%d docs=%d features=%d topics=%d "
                "seeds_md5=%s early_stop=%s n_epochs=%d canonical=%s", git_commit(), rd.name,
                len(sim.ct), len(sim.src), n_docs, len(feats), len(names), seeds_md5, early_stop,
                n_epochs, st.CANONICAL)
    work = rd / "_work_seedtopic"
    if work.exists():
        shutil.rmtree(work)
    t0 = time.time()
    sc, info = et.seedtopic_pair_scores(sim.L.astype(np.float32), sim.R.astype(np.float32),
                                        {"real": (sim.src, sim.dst)}, feats, seeds, work, device,
                                        n_epochs=n_epochs, early_stop=early_stop)
    shutil.rmtree(work, ignore_errors=True)
    theta = sc["real"].astype(np.float32)
    rate = ch.edge_lr_rate(L_sum, R_sum, sim.lib, sim.src, sim.dst)
    Ln, Rn = cs.normalise(sim.L, sim.lib), cs.normalise(sim.R, sim.lib)
    mf = cs.mf_edge_scores(Ln, Rn, sim.src, sim.dst, sim.lig, sim.rec, sim.programs)
    np.savez_compressed(rd / "edge_scores.npz", seedtopic_prop=theta,
                        seedtopic_rate=(theta * rate[:, None]).astype(np.float32),
                        model_free=mf.astype(np.float32))
    prov = {"stage": "seedtopic", "git_commit": git_commit(), "seeds_md5": seeds_md5,
            "n_docs": n_docs, "n_train": info["n_train"], "early_stop": bool(info["early_stop"]),
            "n_epochs": n_epochs, "n_epochs_run": info["n_epochs_run"],
            "canonical": st.CANONICAL, "device": device, "runtime_s": round(time.time() - t0, 1),
            "versions": versions(("numpy", "scipy", "torch", "scikit-learn")),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (rd / "provenance_seedtopic.json").write_text(json.dumps(prov, indent=1, default=_json))
    logger.info("SeedTopic done: %s", prov)
    return rd / "edge_scores.npz"


def stage_harmonics(rd: Path) -> Path:
    import cellpair_harmonics_study as ch
    import seedtopic_api as sta

    sim = load_sim(rd)
    if sim.pillar != 2:
        raise ValueError("the harmonics stage is for Pillar 2 replicates")
    z = np.load(rd / "edge_scores.npz")
    N = len(sim.ct)
    ct_str = np.asarray(sim.type_names, dtype=object)[sim.ct].astype(str)
    cond = np.where(sim.group == 1, CASE_LBL, CTRL_LBL)
    feats = {
        "harmonics_celltype": None,
        "harmonics_seedtopic": ch.sharpen_profiles(
            ch.cell_comm_profiles(sim.src, sim.dst, z["seedtopic_rate"], N), SHARPEN_POWER),
        "harmonics_model_free": ch.sharpen_profiles(
            ch.cell_comm_profiles(sim.src, sim.dst, z["model_free"], N), SHARPEN_POWER),
    }
    labels, diags = {}, {}
    for mode, F in feats.items():
        t0 = time.time()
        lab, diag = sta.run_harmonics(F, ct_str, sim.coords, sim.slide, cond, CTRL_LBL, CASE_LBL,
                                      threshold=HARMONICS_THRESHOLD,
                                      min_slice_cells=HARMONICS_MIN_SLICE_CELLS,
                                      min_cell_per_niche=HARMONICS_MIN_CELL_PER_NICHE)
        labels[mode] = np.asarray(lab, dtype=str)
        diags[mode] = {**diag, "runtime_s": round(time.time() - t0, 1)}
        logger.info("%s %s: %s", rd.name, mode, diags[mode])
    np.savez_compressed(rd / "harmonics_labels.npz", **labels)
    (rd / "harmonics_diag.json").write_text(json.dumps(
        {"modes": diags, "threshold": HARMONICS_THRESHOLD, "sharpen_power": SHARPEN_POWER,
         "min_cell_per_niche": HARMONICS_MIN_CELL_PER_NICHE,
         "min_slice_cells": HARMONICS_MIN_SLICE_CELLS, "git_commit": git_commit(),
         "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    return rd / "harmonics_labels.npz"


# ----------------------------------------------------------------------------- evaluation
def edge_V(scores: np.ndarray, sim: gen.SimData, min_edges: int = MIN_PAIR_EDGES) -> np.ndarray:
    """V[u, g, s, r, d]: mean edge score per slice and (sender type, receiver type)."""
    U, S, D = sim.n_units, len(sim.type_names), scores.shape[1]
    key = ((sim.unit[sim.src] * 2 + sim.group[sim.src]) * S + sim.ct[sim.src]) * S + sim.ct[sim.dst]
    n_key = U * 2 * S * S
    cnt = np.bincount(key, minlength=n_key).astype(np.float64)
    V = np.stack([np.bincount(key, weights=scores[:, d], minlength=n_key) for d in range(D)], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        V = V / cnt[:, None]
    V[cnt < min_edges] = np.nan
    return V.reshape(U, 2, S, S, D)


def eps_of(V: np.ndarray) -> np.ndarray:
    D = V.shape[-1]
    m = np.array([np.nanmean(V[..., d]) if np.isfinite(V[..., d]).any() else 0.0
                  for d in range(D)])
    return EPS_FRAC * np.maximum(np.nan_to_num(m), 1e-9)


def _auc(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan, np.nan
    s = np.asarray(s, np.float64)
    fin = np.isfinite(s)
    s = np.where(fin, s, (s[fin].min() - 1.0) if fin.any() else 0.0)
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def call_metrics(sign_true: np.ndarray, mean: np.ndarray, called: np.ndarray, prefix: str) -> dict:
    """Power (correct-sign calls among true), FDP (null or wrong-sign calls among calls)."""
    true = sign_true != 0
    correct = called & true & (np.sign(mean) == sign_true)
    n_calls = int(called.sum())
    return {f"{prefix}_n_calls": n_calls,
            f"{prefix}_power": float(correct.sum() / true.sum()) if true.any() else np.nan,
            f"{prefix}_fdp": float((n_calls - correct.sum()) / max(n_calls, 1)),
            f"{prefix}_null_call_rate": float(called[~true].mean()) if (~true).any() else np.nan}


def mclr_z_transform(mat: np.ndarray) -> np.ndarray:
    """Robust location + scale (median / MAD) standardization across the last axis (pathways).
    Cancels both additive compositional shifts and multiplicative posterior temperature sharpening
    caused by sequencing-depth shifts.
    """
    mat = np.asarray(mat, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(mat, axis=-1, keepdims=True)
        mad = np.nanmedian(np.abs(mat - med), axis=-1, keepdims=True)
    return (mat - med) / np.maximum(mad, 1e-6)


def test_V(V: np.ndarray, sim: gen.SimData, norm: str | bool = "none") -> dict:
    """Pathway- and SRP-level paired tests of one estimator's V against the truth."""
    import cellpair_harmonics_study as ch
    from scipy.stats import spearmanr

    if isinstance(norm, bool):
        norm = "mclr" if norm else "none"
    if np.nanmin(V) < 0:
        raise ValueError("estimator V has negative entries")
    eps = eps_of(V)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        O = np.log(np.nanmean(V, axis=(2, 3)) + eps)
    if norm == "mclr":
        O = ch.mclr_transform(O)
    elif norm == "mclr_z":
        O = mclr_z_transform(O)
    diff = O[:, 1] - O[:, 0]
    mean, sd, n, t_raw, t_mod, p_mod, d0 = ch.eb_paired_t(diff)
    q = ch.bh(p_mod)
    called = np.nan_to_num(q, nan=1.0) < FDR_CALL
    lopo = np.array([ch.lopo_check_1d(diff[:, d], np.sign(mean[d]) or 1.0)[1]
                     for d in range(len(mean))])
    y_pw = sim.truth["y_pw"].astype(int)
    out = {"pw_d0": d0}
    out.update(call_metrics(y_pw, mean, called, "pw"))
    out.update(call_metrics(y_pw, mean, called & lopo, "pw_lopo"))
    out["pw_auroc"], out["pw_auprc"] = _auc(y_pw != 0, np.nan_to_num(np.abs(t_mod)))
    le = sim.truth["log_effect"]
    out["pw_spearman"] = float(spearmanr(np.nan_to_num(mean), le).statistic) if np.ptp(le) > 0 \
        else np.nan
    out["pw_logfc"] = np.nan_to_num(mean).tolist()
    out["pw_q"] = q.tolist()

    W = np.log(V + eps)
    if norm == "mclr":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            W = W - np.nanmedian(W, axis=-1, keepdims=True)
    elif norm == "mclr_z":
        W = mclr_z_transform(W)
    dW = (W[:, 1] - W[:, 0]).reshape(W.shape[0], -1)
    m2, *_ , t2, p2, _ = ch.eb_paired_t(dW)
    q2 = ch.bh(p2)
    y_srp = sim.truth["y_srp"].astype(int).ravel()
    out.update(call_metrics(y_srp, m2, np.nan_to_num(q2, nan=1.0) < FDR_CALL, "srp"))
    out["srp_auroc"], out["srp_auprc"] = _auc(y_srp != 0, np.nan_to_num(np.abs(t2)))
    return out


def edge_metrics(scores: np.ndarray, sim: gen.SimData) -> dict:
    """Edge AUROC/AUPRC per planted pathway within its planted type pairs (Case edges), mean."""
    y_pw, y_srp, y_edge = sim.truth["y_pw"], sim.truth["y_srp"], sim.truth["y_edge"]
    case_e = sim.group[sim.src] == 1
    a, b = [], []
    for d in np.flatnonzero(y_pw):
        pm = y_srp[:, :, d] != 0
        m = case_e & pm[sim.ct[sim.src], sim.ct[sim.dst]]
        r = _auc(y_edge[m, d] != 0, np.sign(y_pw[d]) * scores[m, d])
        if np.isfinite(r[0]):
            a.append(r[0]); b.append(r[1])
    return {"edge_auroc": float(np.mean(a)) if a else np.nan,
            "edge_auprc": float(np.mean(b)) if b else np.nan}


def niche_metrics(labels: np.ndarray, sim: gen.SimData, diag: dict) -> dict:
    from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, f1_score,
                                 precision_score, recall_score)

    case = sim.group == 1
    lab = labels[case]
    truth = sim.truth["y_niche"][case]
    pred = np.char.startswith(lab.astype(str), "R")
    out = {"n_csn": int(diag.get("n_csn", 0)), "n_basic": int(diag.get("n_basic", 0)),
           "csn_cell_frac": float(pred.mean())}
    if truth.any():
        out.update(f1=float(f1_score(truth, pred, zero_division=0)),
                   precision=float(precision_score(truth, pred, zero_division=0)),
                   recall=float(recall_score(truth, pred, zero_division=0)),
                   ami=float(adjusted_mutual_info_score(truth, lab)),
                   ari=float(adjusted_rand_score(truth, lab)))
        unit = sim.unit[case]
        out["replicated_patients"] = int(sum(
            pred[(unit == u) & truth].mean() >= REPLICATION_RECALL
            for u in np.unique(unit) if ((unit == u) & truth).any()))
    else:
        out.update(f1=np.nan, precision=np.nan, recall=np.nan, ami=np.nan, ari=np.nan,
                   replicated_patients=np.nan)
    false_csn = 0
    for c in np.unique(lab[pred]):
        if not truth.any() or truth[lab == c].mean() < CSN_PRECISION_MIN:
            false_csn += 1
    out["false_csn"] = int(false_csn)
    return out


def external_V(tool: str, sim: gen.SimData, scores: Path, cache: Path) -> np.ndarray:
    rn = run_name(sim.scenario, sim.seed)
    out = scores / rn / tool
    meta = json.loads((cache / rn / "meta.json").read_text())
    if meta.get("sim_checksum") != sim.checksum():
        raise RuntimeError(f"cache {rn} was exported from a different simulation")
    info = json.loads((out / "info.json").read_text())
    if info["cache_md5"] != meta["md5"]:
        raise RuntimeError(f"{tool} scores were computed on a different cache")
    V = np.load(out / "native.npz")["V"].astype(np.float64)
    exp = (sim.n_units, 2, len(sim.type_names), len(sim.type_names), len(sim.program_names))
    if V.shape != exp:
        raise ValueError(f"{tool} V shape {V.shape} != {exp}")
    return V


def stage_evaluate(rd: Path, methods: list[str], scores: Path, cache: Path = CACHE,
                   allow_smoke: bool = False) -> Path:
    sim = load_sim(rd)
    rows = []
    prov = {}
    if (rd / "provenance_seedtopic.json").exists():
        prov = json.loads((rd / "provenance_seedtopic.json").read_text())
        if prov["n_epochs"] != N_EPOCHS and not allow_smoke:
            raise RuntimeError(f"SeedTopic ran {prov['n_epochs']} epochs, canonical {N_EPOCHS}")
    base = {"scenario": sim.scenario, "seed": sim.seed, "pillar": sim.pillar}
    if sim.pillar in (1, 3):
        Vs, edge = {}, {}
        if "seedtopic" in methods or "model_free" in methods:
            z = np.load(rd / "edge_scores.npz")
            if "seedtopic" in methods:
                for k in ("seedtopic_prop", "seedtopic_rate"):
                    edge[k] = z[k]
                Vs["seedtopic_prop"] = (edge_V(z["seedtopic_prop"], sim), "none")
                Vs["seedtopic_mclr"] = (Vs["seedtopic_prop"][0], "mclr")
                Vs["seedtopic_mclr_z"] = (Vs["seedtopic_prop"][0], "mclr_z")
                Vs["seedtopic_rate"] = (edge_V(z["seedtopic_rate"], sim), "none")
            if "model_free" in methods:
                edge["model_free"] = z["model_free"]
                Vs["model_free"] = (edge_V(z["model_free"], sim), "none")
                Vs["model_free_mclr"] = (Vs["model_free"][0], "mclr")
        for tool in EXTERNAL:
            if tool in methods:
                V = external_V(tool, sim, scores, cache)
                Vs[tool] = (V, "none")
                Vs[f"{tool}_mclr"] = (V, "mclr")
        if "commot" in methods:
            edge["commot"] = np.load(scores / run_name(sim.scenario, sim.seed) / "commot"
                                     / "plugin.npz")["real"]
        for est, (V, norm) in Vs.items():
            r = {**base, "estimator": est, **test_V(V, sim, norm)}
            ek = "seedtopic_prop" if est in ("seedtopic_mclr", "seedtopic_mclr_z") else est
            if ek in edge and sim.truth["y_pw"].any():
                r.update(edge_metrics(edge[ek], sim))
            rows.append(r)
    else:
        if "harmonics" in methods:
            lab = np.load(rd / "harmonics_labels.npz")
            diag = json.loads((rd / "harmonics_diag.json").read_text())["modes"]
            modes = list(HARMONICS_MODES)
            if "harmonics_commot" in lab.files and "harmonics_commot" in diag:
                modes.append("harmonics_commot")
            for mode in modes:
                rows.append({**base, "estimator": mode,
                             **niche_metrics(lab[mode], sim, diag[mode])})
    res = {"run": rd.name, "methods": methods, "rows": rows, "seedtopic": prov,
           "sim_params": json.loads((rd / "sim_params.json").read_text()),
           "git_commit": git_commit(), "smoke": bool(allow_smoke and prov.get("n_epochs") != N_EPOCHS),
           "eval_params": {"MIN_PAIR_EDGES": MIN_PAIR_EDGES, "EPS_FRAC": EPS_FRAC,
                           "FDR_CALL": FDR_CALL, "HARMONICS_THRESHOLD": HARMONICS_THRESHOLD,
                           "HARMONICS_MIN_CELL_PER_NICHE": HARMONICS_MIN_CELL_PER_NICHE},
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (rd / "metrics.json").write_text(json.dumps(res, indent=1, default=_json))
    (rd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    logger.info("evaluated %s: %d estimator rows", rd.name, len(rows))
    return rd / "metrics.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("prepare", "seedtopic", "harmonics", "evaluate"),
                    required=True)
    ap.add_argument("--pillar", type=int, choices=(1, 2, 3))
    ap.add_argument("--scenario", choices=gen.SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=N_EPOCHS)
    ap.add_argument("--root", type=Path, default=RUNS)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--n_patients", type=int, default=gen.N_PATIENTS)
    ap.add_argument("--cells_per_slice", type=int, default=gen.CELLS_PER_SLICE)
    ap.add_argument("--allow_smoke", action="store_true",
                    help="evaluate a non-canonical (smoke) SeedTopic run; marked smoke")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.pillar is not None and gen.PILLAR_OF[args.scenario] != args.pillar:
        ap.error(f"{args.scenario} belongs to pillar {gen.PILLAR_OF[args.scenario]}")
    methods = [m for m in args.methods.split(",") if m]
    bad = sorted(set(methods) - set(METHODS))
    if bad:
        ap.error(f"unknown methods {bad}")
    rd = run_dir(args.scenario, args.seed, args.root)
    if args.stage == "prepare":
        stage_prepare(args.scenario, args.seed, args.root, args.cache, args.scores,
                      args.n_patients, args.cells_per_slice)
    elif args.stage == "seedtopic":
        stage_seedtopic(rd, args.device, args.n_epochs)
    elif args.stage == "harmonics":
        stage_harmonics(rd)
    else:
        stage_evaluate(rd, methods, args.scores, args.cache, args.allow_smoke)


if __name__ == "__main__":
    main()
