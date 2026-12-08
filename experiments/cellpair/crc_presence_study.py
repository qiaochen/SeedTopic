"""Pre-registered study: presence of contact-specific co-activity on crc_wtx (both ends,
FOV units, patient replication), validated on simulation first.

WHY
  Every real test so far asked a differential question (niche vs reference, or condition) and
  none called on real tissue (xenium_pf, cosmx_nsclc, crc_wtx FOV: 0 both-rule calls), so
  differential contact communication is stopped (crc_fov_study DECISION RULE). The question
  those nulls leave open is whether contact-specific co-activity is detectable on real tissue
  at all: real neighbours more co-active than look-alike neighbours on both ends, consistently
  across patients. This is not a differential test and uses no further dataset.

DESIGN (identical to crc_fov_study except the test)
  Same data (crc_wtx cells.h5ad, edges, null_local, seeds_F1.json), same units (patient x FOV
  x domain, 539), same canonical seedtopic fit (bcs.scores; deterministic, same documents as
  crc_fov_study stage 2), same edge sets and contrasts per unit (cs.components on the unit of
  the sender, all domains pooled):
    receiver side  C_R = real vs (s, r0);  C_nc_R = (s, r1) vs (s, r0)
    sender side    C_S = real vs (s0, r);  C_nc_S = (s1, r) vs (s0, r)
TEST (per sender type s, receiver type r, program d; component C, and C_nc likewise)
  Per side: one-sample t-test of the unit values (df = units - 1), one-sided for enrichment
  (contact above look-alike); tested if >= MIN_PATIENTS patients have an eligible unit
  (>= cs.MIN_EDGES s -> r edges). Consistency gate: if the patient mean is positive in fewer
  than (informative patients - MAX_DISCORDANT) patients, p = 1.
  Rule "both" (primary): p = max(p_R, p_S) over cells tested on both sides; BH over all such
  cells of an estimator (confirmatory family: every testable cell); call at q < FDR_CALL.
  Descriptive rules: receiver (C_R alone), sender (C_S alone).
  Patient check of every both-rule call: refit without each patient in turn; holds if both
  sides keep one-sided p < LOPO_P (call_checks.csv), with per-patient means.
  Spillover flag (descriptive, real data): segmentation spillover between touching cells can
  mimic both ends when the sender type expresses the program's receptors or the receiver type
  its ligands at least as much as the proper end (type means of library-normalised ligand /
  receptor sums of the program; always set for s = r). Flagged calls are not interpreted as
  communication.
  Testable from labels and edge counts only (no score computed): 104 of 400 (s, r) pairs x 20
  programs = 2,080 C tests per side; median 66.5 eligible units per testable pair; e.g. DC /
  macrophage / B -> T_CD4 in 7 of 7 patients (28 / 20 / 33 units), CAF -> epi_stem 6 (26).

SIMULATION (stage 1): crc_fov_study.FovSim / FovOneEndSim unchanged (anchoring, look-alikes,
patient effects). Base programs 0-2 are planted on both ends of their type-pair edges in every
patient (cs.BASE_PROG_RATE), so they are the presence truth in every scenario.
  Scenarios: null, expr, comp, depth, contact_16 (contact program on both ends, niche only),
  recvonly_16, sendonly_16 (contact program on one end only: no communication).
  Truth (rule both, component C): true = (s_d, r_d, d) for every planted program d (base
  programs; plus the contact program in contact_16). Affected (neither true nor false) =
  (s_d, r_d, d') for programs d' sharing a ligand or a receptor gene with d. Trap cell in
  recvonly_16 / sendonly_16 = (s_c, r_c, contact program), false if called. Every other call
  is false (compositional side effects lower the other programs, i.e. the opposite sign).
  The simulated programs share genes widely (smoke seed: 18 of the 21 other program cells at
  the 3 planted type pairs are affected), so a false call is in practice a call at an
  unplanted type pair: the simulation validates type-pair specificity, not program
  specificity among programs sharing genes; real calls are read at the type-pair level first.
  Fresh SEEDS 100-104; SMOKE_SEED 95 (separate root, plumbing only).
CRITERIA (rule both, per estimator)
  P1  every scenario: mean over seeds of FDP <= FDP_BAR; null: at most MAX_SEEDS_FALSE of 5
      seeds with any false call.
  P2  contact_16: the contact cell (contact program on both ends across the niche, 8 of the
      17 FOV blocks of every patient) called in >= MIN_SEEDS_CALLED (3) of 5 seeds. Base
      programs are true (calls allowed) but not required: each lives in one 0.3 mm disk per
      patient, about one FOV block, which a test pooled over units cannot be expected to see.
      So a real-data null means no contact-specific co-activity spread over a substantial
      share of the patients' FOVs, not absence of very local communication.
  P3  recvonly_16 and sendonly_16: trap cell called in at most MAX_SEEDS_TRAP of 5 seeds.
  P4  every scenario: at most MAX_SEEDS_NC of 5 seeds with any C_nc call.
  Usable on real data: P1-P4 all pass. Futility stop (seed-major launcher, --futility after
  every finished run) when every estimator has a criterion that can no longer pass.

DECISION RULE (fixed now, before any crc_wtx presence score is computed)
  Stage 1 fails for every estimator: presence cannot be validated with this design; no real
  run. Stage 2: a finding = a both-rule call that holds in the patient check and is not
  spillover-flagged. No finding: SeedTopic detects no contact-specific communication on
  crc_wtx; the contact-communication goal is closed for SeedTopic's contact rule. Findings:
  reported with per-patient means, the patient check and crc_contact_study.KNOWN_BIOLOGY.

REVISION LOG
  2026-12-07 smoke (seed 95, 30 epochs, job 6011639, git 390c5fa): plumbing OK (240,000 cells,
    102 units, 1,224 C tests per side). Design error found: P2 required the base programs, but
    they are planted in one 0.3 mm disk per patient (simulate.place_program), so the pooled
    unit test has no power for them (t_R / t_S 0.46-1.41 seedtopic, -0.71-1.27 model_free;
    0 of 3 called by any rule or estimator); stage 1 could not have passed. Null: no call by
    any rule. recvonly_16: both rule 0 calls, receiver rule 2 false calls incl. the trap cell
    (both estimators). Stage-1 jobs 6011640-45 cancelled before any run finished (no result
    read). P2 moved to the contact_16 contact cell (>= 3 of 5 seeds), base programs true but
    not required; contact_16 smoke before relaunch.
  2026-12-07 contact_16 smoke (seed 95, 30 epochs, job 6011827, git 8aec1d2): seedtopic both
    rule 1 call, the contact cell (t 8.13), 0 false, C_nc 0; model_free both rule 0 calls
    (contact cell t 3.65). Stage 1 launched (seeds 100-104), stage 2 chained afterok.
  2026-12-07 stage 1 PASSED for seedtopic and model_free (35 of 35 runs, jobs 6011877-81, git
    74788fe): rule both, no false call and no C_nc call in any run; trap cell never called;
    contact_16 contact cell called 5 of 5 (seedtopic, t 6.26-7.99) and 3 of 5 (model_free). Receiver
    rule alone called the recvonly_16 trap, sender rule alone the sendonly_16 trap.
  2026-12-07 stage 2 (job 6011882, git 74788fe; seedtopic early stop at 168 of 800 epochs):
    rule both 0 of 2,080 C calls for seedtopic and model_free; C_nc 0. Descriptive: seedtopic
    receiver rule 65 calls, sender rule 128 (model_free 0 / 1); 2 cells are called by each
    side's own BH (fibroblast -> epi_prolif COLLAGEN, t_R 3.58 / t_S 4.07, p_both 4.2e-4;
    plasma -> epi_prolif MHC-II, 4.62 / 3.12, p_both 1.9e-3) but not by the pre-registered
    both rule (smallest q_both 0.87). Under the DECISION RULE: no finding; SeedTopic's contact
    rule detects no contact-specific communication on crc_wtx, and the contact-communication
    goal is closed for it. The two cells are hypotheses only (testable on an independent
    cohort, not claims).

Outputs: results_crc_presence/{sim_<scenario>_s<seed>,real_crc_wtx_presence}/
         {tests.csv.gz, summary.json[, call_checks.csv]}; summary/STAGE1.md, STAGE2.md

Usage:
  python experiments/cellpair/crc_presence_study.py --sim --scenario null --seed 100
  python experiments/cellpair/crc_presence_study.py --futility
  python experiments/cellpair/crc_presence_study.py --summarize 1
  python experiments/cellpair/crc_presence_study.py --real
  python experiments/cellpair/crc_presence_study.py --summarize 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import bothends_contact_study as bcs  # noqa: E402
import condition_study as cs  # noqa: E402
import crc_contact_study as crc  # noqa: E402
import crc_fov_study as cf  # noqa: E402
import explore_bothends as eb  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import split_contact_study as scs  # noqa: E402

OUT = HERE / "results_crc_presence"
REAL_NAME = "real_crc_wtx_presence"
SEEDS = (100, 101, 102, 103, 104)
SMOKE_SEED = 95
ESTIMATORS = bcs.ESTIMATORS
SCENARIOS = ("null", "expr", "comp", "depth", "contact_16", "recvonly_16", "sendonly_16")
TRAPS = bcs.TRAPS
POWER_SCENARIO = "contact_16"
MIN_SEEDS_CALLED = bcs.MIN_SEEDS_CALLED
FDP_BAR = 0.10
MAX_SEEDS_FALSE = 1
MAX_SEEDS_TRAP = 1
MAX_SEEDS_NC = 1
FDR_CALL = v3.FDR_CALL
MIN_PATIENTS = cf.MIN_PATIENTS
MAX_DISCORDANT = cf.MAX_DISCORDANT
LOPO_P = cf.LOPO_P
RULES = ("both", "receiver", "sender")
KEY = ["estimator", "component", "s", "r", "d"]
logger = logging.getLogger("crc_presence_study")


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "SCENARIOS": SCENARIOS,
            "POWER_SCENARIO": POWER_SCENARIO, "MIN_SEEDS_CALLED": MIN_SEEDS_CALLED,
            "FDP_BAR": FDP_BAR,
            "MAX_SEEDS_FALSE": MAX_SEEDS_FALSE, "MAX_SEEDS_TRAP": MAX_SEEDS_TRAP,
            "MAX_SEEDS_NC": MAX_SEEDS_NC, "FDR_CALL": FDR_CALL, "MIN_PATIENTS": MIN_PATIENTS,
            "MAX_DISCORDANT": MAX_DISCORDANT, "LOPO_P": LOPO_P, "RULES": RULES,
            "MIN_EDGES": cs.MIN_EDGES, "EPS_FRAC": cs.EPS_FRAC,
            "BASE_PROGRAMS": cs.BASE_PROGRAMS, "BASE_PROG_RATE": cs.BASE_PROG_RATE,
            "EARLY_STOP_MIN_DOCS": scs.EARLY_STOP_MIN_DOCS,
            "KNOWN_BIOLOGY": crc.KNOWN_BIOLOGY, "crc_fov_study": cf.constants()}


# ----------------------------------------------------------------------------- test
def presence_test(Y: np.ndarray, pat: np.ndarray, min_patients: int | None = None,
                  max_discordant: int | None = None) -> dict:
    """Y [N, J] unit values (NaN = ineligible), pat [N]: one-sample t per column, one-sided
    p for a positive mean, consistency-gated. Defaults: MIN_PATIENTS, MAX_DISCORDANT."""
    min_patients = MIN_PATIENTS if min_patients is None else min_patients
    max_discordant = MAX_DISCORDANT if max_discordant is None else max_discordant
    fin = np.isfinite(Y)
    Y0 = np.where(fin, Y, 0.0)
    n = fin.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = Y0.sum(0) / n
        var = np.where(fin, (Y0 - mean) ** 2, 0.0).sum(0) / (n - 1)
        t = mean / np.sqrt(var / n)
    n_inf, n_pos = np.zeros(Y.shape[1], int), np.zeros(Y.shape[1], int)
    for p in np.unique(pat):
        m = pat == p
        k = fin[m].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pm = Y0[m].sum(0) / k
        n_inf += k > 0
        n_pos += (k > 0) & (pm > 0)
    df = n - 1
    tested = (n_inf >= min_patients) & (n >= 2) & (var > 0) & np.isfinite(t)
    p = np.full(Y.shape[1], np.nan)
    p[tested] = t_dist.sf(t[tested], df[tested])
    p[tested & (n_pos < n_inf - max_discordant)] = 1.0
    return {"effect": mean, "t": t, "df": df, "p": p, "n": n, "n_inf": n_inf, "n_pos": n_pos,
            "tested": tested}


def side_components(data, sc: dict, den: str, nc: str) -> dict:
    """Per-unit C and C_nc [U, S*S*D] of one side (unit of the sender, domains pooled)."""
    if not np.asarray(data.unit_mask).all():
        raise ValueError("presence study expects every unit analysed")
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    if (eps <= 0).any():
        raise ValueError("program with zero mean real score")
    comp = cs.components(sc["real"], sc[den], sc[nc], data.src, data.dst, data.ct,
                         np.asarray(data.unit), data.n_types, data.n_units, eps)
    return {c: comp[c].reshape(data.n_units, -1) for c in ("C", "C_nc")}


def with_calls(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    df["q"] = np.nan
    for _, g in df.groupby(["estimator", "component"]):
        df.loc[g.index, "q"] = cs.bh(g["p"].to_numpy())
    df["call"] = df["q"] < FDR_CALL
    return df


def presence_tables(data, sc: dict, est: str) -> dict:
    pat = np.asarray(data.tile_patient)
    S, D = data.n_types, sc["real"].shape[1]
    s_, r_, d_ = np.unravel_index(np.arange(S * S * D), (S, S, D))
    side = {}
    for nm, (den, nc) in eb.SIDES.items():
        comp = side_components(data, sc, den, nc)
        frames = []
        for c in ("C", "C_nc"):
            r = presence_test(comp[c], pat)
            f = pd.DataFrame({"estimator": est, "component": c, "s": s_, "r": r_, "d": d_,
                              "n_units": r["n"], "n_patients": r["n_inf"], "n_pos": r["n_pos"],
                              "effect": r["effect"], "t": r["t"], "p": r["p"]})
            frames.append(f[r["tested"]])
        side[nm] = with_calls(pd.concat(frames))
    cols = ["t", "p", "effect", "n_units", "n_patients", "n_pos"]
    m = side["R"][KEY + cols].merge(side["S"][KEY + cols], on=KEY, suffixes=("_R", "_S"))
    m["p"] = np.maximum(m.p_R, m.p_S)
    m["t"] = np.minimum(m.t_R, m.t_S)
    return {"both": with_calls(m), "receiver": side["R"], "sender": side["S"]}


# ----------------------------------------------------------------------------- simulation
def presence_truth(sim) -> tuple[set, set, set, set]:
    """(true, affected, trap, contact) cells (s, r, d) of rule both, component C
    (docstring)."""
    scen = sim.scenario
    planted = list(cs.BASE_PROGRAMS) + ([cs.CONTACT_PROGRAM] if scen.startswith("contact_")
                                        else [])
    genes = [(set(sim.lig[P].tolist()), set(sim.rec[P].tolist())) for P in sim.programs]
    true, aff = set(), set()
    for d in planted:
        s, r = sim.type_pairs[d]
        true.add((int(s), int(r), d))
        for d2, (gl, gr) in enumerate(genes):
            if d2 != d and (gl & genes[d][0] or gr & genes[d][1]):
                aff.add((int(s), int(r), d2))
    s, r = sim.type_pairs[cs.CONTACT_PROGRAM]
    cell = {(int(s), int(r), cs.CONTACT_PROGRAM)}
    trap = cell if scen.split("_")[0] in eb.ONE_END else set()
    contact = cell if scen.startswith("contact_") else set()
    return true, aff - true - trap, trap, contact


def evaluate(tb: pd.DataFrame, truth) -> dict:
    true, aff, trap, contact = truth
    g = tb[tb.component == "C"]
    keys = list(zip(g.s.astype(int), g.r.astype(int), g.d.astype(int)))
    is_true = np.array([k in true for k in keys], bool)
    ok = is_true | np.array([k in aff for k in keys], bool)
    is_trap = np.array([k in trap for k in keys], bool)
    is_cc = np.array([k in contact for k in keys], bool)
    call = g.call.to_numpy(bool)
    n_calls, n_false = int(call.sum()), int((call & ~ok).sum())
    return {"n_tests": int(len(g)), "n_calls": n_calls, "n_false": n_false,
            "fdp": n_false / max(n_calls, 1), "n_true": len(true),
            "n_true_tested": int(is_true.sum()), "n_true_called": int((call & is_true).sum()),
            "power": float((call & is_true).sum() / len(true)) if true else None,
            "trap_called": int((call & is_trap).any()),
            "contact_called": int((call & is_cc).any()),
            "t_contact_cell": float(g.t[is_cc].iloc[0]) if is_cc.any() else None,
            "C_nc_calls": int(tb[tb.component == "C_nc"].call.sum())}


# ----------------------------------------------------------------------------- real checks
def program_type_expression(data) -> tuple[np.ndarray, np.ndarray]:
    """[S, D] type means of library-normalised ligand and receptor sums per program."""
    lib = np.maximum(np.asarray(data.lib, dtype=np.float64), 1e-12)
    S, D = data.n_types, len(data.programs)
    cnt = np.bincount(data.ct, minlength=S).astype(np.float64)
    out = []
    for M, idx in ((data.L, data.lig), (data.R, data.rec)):
        M = sparse.csc_matrix(M)
        E = np.zeros((S, D))
        for d, P in enumerate(data.programs):
            v = np.asarray(M[:, np.unique(idx[P])].sum(1)).ravel() / lib * cs.LIB_SCALE
            E[:, d] = np.bincount(data.ct, weights=v, minlength=S) / np.maximum(cnt, 1)
        out.append(E)
    return out[0], out[1]


def call_checks(data, sc: dict, both: pd.DataFrame) -> pd.DataFrame:
    calls = both[(both.component == "C") & both.call]
    if calls.empty:
        return pd.DataFrame()
    pat = np.asarray(data.tile_patient)
    C = {nm: side_components(data, sc, den, nc)["C"] for nm, (den, nc) in eb.SIDES.items()}
    Lp, Rp = program_type_expression(data)
    S, D = data.n_types, sc["real"].shape[1]
    rows = []
    for _, c in calls.iterrows():
        s, r, d = int(c.s), int(c.r), int(c.d)
        j = (s * S + r) * D + d
        per, worst, holds = [], 0.0, True
        for p in np.unique(pat):
            m = pat == p
            vals = {nm: v[m, j][np.isfinite(v[m, j])] for nm, v in C.items()}
            if len(vals["R"]):
                per.append(f"{p}: n {len(vals['R'])}, R {vals['R'].mean():.3g}, "
                           f"S {vals['S'].mean():.3g}")
            ps = [float(presence_test(v[~m, j:j + 1], pat[~m], min_patients=1,
                                      max_discordant=10 ** 6)["p"][0]) for v in C.values()]
            ps = [x if np.isfinite(x) else 1.0 for x in ps]
            worst = max(worst, max(ps))
            holds &= max(ps) < LOPO_P
        spill = bool(s == r or Rp[s, d] >= Rp[r, d] or Lp[r, d] >= Lp[s, d])
        prog, snd, rcv = data.program_names[d], data.type_names[s], data.type_names[r]
        rows.append({"estimator": c.estimator, "s": s, "r": r, "d": d, "sender": snd,
                     "receiver": rcv, "program": prog, "t_R": c.t_R, "t_S": c.t_S,
                     "q_both": c.q, "lopo_worst_p": worst, "lopo_holds": bool(holds),
                     "L_sender": Lp[s, d], "L_receiver": Lp[r, d], "R_sender": Rp[s, d],
                     "R_receiver": Rp[r, d], "spillover_risk": spill,
                     "known_biology": crc.known_biology(prog, snd, rcv, 1.0),
                     "finding": bool(holds and not spill), "per_patient": "; ".join(per)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- run
def run(name: str, data, info: dict, estimators, out_root: Path, device: str, n_epochs: int,
        sd: np.ndarray, truth=None):
    import comm_niche_study as cns
    import seedtopic_ccc as st

    out, work = out_root / name, out_root / "work" / name
    for p in (out, work):
        if p.exists():
            shutil.rmtree(p)
    out.mkdir(parents=True)
    work.mkdir(parents=True)
    t0 = time.time()
    seeds_md5 = hashlib.md5(json.dumps(data.seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s cells=%d edges=%d units=%d types=%d seeds_md5=%s "
                "canonical=%s constants=%s", name, cns.git_commit(), len(data.ct),
                len(data.src), data.n_units, data.n_types, seeds_md5, st.CANONICAL,
                constants())
    pairs = bcs.edge_sets(data, sd)
    frames, summ, checks = [], {}, []
    for est in estimators:
        t1 = time.time()
        sc, est_info = bcs.scores(est, data, pairs, work / est, device, n_epochs)
        shutil.rmtree(work / est, ignore_errors=True)
        sc = {k: v.astype(np.float64) for k, v in sc.items()}
        tabs = presence_tables(data, sc, est)
        s = {"runtime_s": None, **est_info}
        for rule in RULES:
            tb = tabs[rule]
            frames.append(tb.assign(rule=rule))
            s[f"n_tests_{rule}"] = int((tb.component == "C").sum())
            s[f"n_calls_{rule}"] = int(tb.loc[tb.component == "C", "call"].sum())
            s[f"n_calls_C_nc_{rule}"] = int(tb.loc[tb.component == "C_nc", "call"].sum())
            if truth is not None:
                s[f"evaluation_{rule}"] = evaluate(tb, truth)
        if getattr(data, "is_real", False):
            checks.append(call_checks(data, sc, tabs["both"]))
        s["runtime_s"] = round(time.time() - t1, 1)
        summ[est] = s
        logger.info("%s %s done in %.0fs: %s", name, est, time.time() - t1,
                    {r: s.get(f"evaluation_{r}", s[f"n_calls_{r}"]) for r in RULES})
    shutil.rmtree(work, ignore_errors=True)
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    if getattr(data, "is_real", False):
        ck = [c for c in checks if len(c)]
        (pd.concat(ck, ignore_index=True) if ck else pd.DataFrame(
            columns=["estimator", "s", "r", "d", "finding"])).to_csv(
            out / "call_checks.csv", index=False)
    (out / "summary.json").write_text(scs.jdump({
        "name": name, "estimators": summ, "info": info, "constants": constants(),
        "canonical": st.CANONICAL, "n_epochs": n_epochs, "seeds_md5": seeds_md5,
        "git_commit": cns.git_commit(), "edges_path": getattr(data, "edges_path", None),
        "packages": cns.pkg_versions(("numpy", "scipy", "torch", "pyro-ppl", "scikit-learn")),
        "runtime_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}))


# ----------------------------------------------------------------------------- summaries
def load_runs(out_root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(out_root.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        scen, seed = s["info"]["scenario"], int(s["info"]["seed"])
        if seed not in SEEDS:
            continue
        for est, e in s["estimators"].items():
            for rule in RULES:
                rows.append({"scenario": scen, "seed": seed, "estimator": est, "rule": rule,
                             **e[f"evaluation_{rule}"]})
    return pd.DataFrame(rows)


def verdicts(runs: pd.DataFrame, n_seeds: int = len(SEEDS)) -> dict:
    """Per estimator (rule both): every criterion's observed value, pass (all runs) and
    whether it can still pass if every remaining run comes out perfectly."""
    out = {}
    both = runs[runs.rule == "both"] if len(runs) else runs
    for est in ESTIMATORS:
        g = both[both.estimator == est] if len(both) else both
        crit = {}
        for scen in SCENARIOS:
            h = g[g.scenario == scen] if len(g) else g
            n = len(h)
            fdp = float(h.fdp.sum()) if n else 0.0
            crit[f"P1_fdp_{scen}"] = {"value": fdp / n if n else None, "n": n,
                                      "pass": n == n_seeds and fdp / n_seeds <= FDP_BAR,
                                      "reachable": fdp / n_seeds <= FDP_BAR}
            nc = int((h.C_nc_calls > 0).sum()) if n else 0
            crit[f"P4_nc_{scen}"] = {"value": nc, "n": n,
                                     "pass": n == n_seeds and nc <= MAX_SEEDS_NC,
                                     "reachable": nc <= MAX_SEEDS_NC}
            if scen == "null":
                fs = int((h.n_false > 0).sum()) if n else 0
                crit["P1_null_false_seeds"] = {"value": fs, "n": n,
                                               "pass": n == n_seeds and fs <= MAX_SEEDS_FALSE,
                                               "reachable": fs <= MAX_SEEDS_FALSE}
            if scen == POWER_SCENARIO:
                cc = int(h.contact_called.sum()) if n else 0
                crit["P2_power"] = {"value": cc, "n": n,
                                    "pass": n == n_seeds and cc >= MIN_SEEDS_CALLED,
                                    "reachable": cc + n_seeds - n >= MIN_SEEDS_CALLED}
            if scen in TRAPS:
                tc = int(h.trap_called.sum()) if n else 0
                crit[f"P3_trap_{scen}"] = {"value": tc, "n": n,
                                           "pass": n == n_seeds and tc <= MAX_SEEDS_TRAP,
                                           "reachable": tc <= MAX_SEEDS_TRAP}
        out[est] = {"criteria": crit,
                    "complete": all(c["n"] == n_seeds for c in crit.values()),
                    "usable": all(c["pass"] for c in crit.values()),
                    "futile": not all(c["reachable"] for c in crit.values())}
    return out


def stage1_passing(out_root: Path) -> list:
    f = out_root / "summary" / "stage1_verdicts.json"
    if not f.exists():
        return []
    return [e for e, v in json.loads(f.read_text()).items() if v.get("usable")]


def fmt(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "none\n"
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def summarize_stage1(out_root: Path) -> dict:
    runs = load_runs(out_root)
    v = verdicts(runs)
    d = out_root / "summary"
    d.mkdir(parents=True, exist_ok=True)
    runs.to_csv(d / "stage1_runs.csv", index=False)
    (d / "stage1_verdicts.json").write_text(json.dumps(v, indent=1))
    txt = ["# Presence of contact-specific co-activity, stage 1: simulation\n",
           f"{len(runs) // max(len(RULES) * len(ESTIMATORS), 1)} of "
           f"{len(SCENARIOS) * len(SEEDS)} runs\n"]
    for est, e in v.items():
        txt.append(f"## {est}: usable {e['usable']} (complete {e['complete']}, futile "
                   f"{e['futile']})\n")
        txt.append(md_table(pd.DataFrame([{"criterion": k, "value": c["value"], "runs": c["n"],
                                           "pass": c["pass"], "reachable": c["reachable"]}
                                          for k, c in e["criteria"].items()])))
    cols = ["scenario", "seed", "estimator", "rule", "n_tests", "n_calls", "n_false", "fdp",
            "n_true", "n_true_tested", "n_true_called", "contact_called", "t_contact_cell",
            "trap_called", "C_nc_calls"]
    if len(runs):
        txt.append("## Every run\n")
        txt.append(md_table(runs.sort_values(["scenario", "estimator", "rule", "seed"])[cols]))
    (d / "STAGE1.md").write_text("\n".join(txt))
    return v


def futility(out_root: Path) -> bool:
    """True when every estimator has a criterion that can no longer pass."""
    v = verdicts(load_runs(out_root))
    for est, e in v.items():
        closed = [k for k, c in e["criteria"].items() if not c["reachable"]]
        print(f"{est}: closed {closed if closed else 'none'}")
    return all(e["futile"] for e in v.values())


def summarize_stage2(out_root: Path, name: str = REAL_NAME):
    d = out_root / name
    s = json.loads((d / "summary.json").read_text())
    tn, pn = s["info"]["type_names"], s["info"]["program_names"]
    df = pd.read_csv(d / "tests.csv.gz")
    ck = pd.read_csv(d / "call_checks.csv")
    txt = [f"# Presence of contact-specific co-activity, stage 2: crc_wtx\n",
           f"git {s['git_commit']}, estimators {list(s['estimators'])}\n", "## Calls per rule\n"]
    rows = []
    for (est, rule, comp), g in df.groupby(["estimator", "rule", "component"]):
        rows.append({"estimator": est, "rule": rule, "component": comp, "tests": len(g),
                     "calls": int(g.call.sum())})
    txt.append(md_table(pd.DataFrame(rows)))
    for rule in RULES:
        g = df[(df.rule == rule) & df.call].copy()
        g["sender"] = [tn[int(i)] for i in g.s]
        g["receiver"] = [tn[int(i)] for i in g.r]
        g["program"] = [pn[int(i)] for i in g.d]
        cols = ["estimator", "component", "sender", "receiver", "program"] + (
            ["t_R", "t_S", "effect_R", "effect_S", "n_units_R", "n_patients_R", "n_pos_R",
             "n_pos_S", "q"] if rule == "both" else
            ["t", "effect", "n_units", "n_patients", "n_pos", "q"])
        txt.append(f"## Calls by rule {rule}\n")
        txt.append(md_table(g.sort_values(["component", "q"])[cols]))
    txt.append("## Patient check, spillover flag and known biology of both-rule calls\n")
    txt.append(md_table(ck.drop(columns=[c for c in ("s", "r", "d") if c in ck])))
    n_find = int(ck["finding"].sum()) if len(ck) else 0
    txt.append(f"Findings (both-rule call, patient check holds, no spillover flag): {n_find}\n")
    (out_root / "summary").mkdir(parents=True, exist_ok=True)
    (out_root / "summary" / "STAGE2.md").write_text("\n".join(txt))


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--real", action="store_true")
    g.add_argument("--futility", action="store_true")
    g.add_argument("--summarize", type=int, choices=(1, 2))
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.futility:
        sys.exit(3 if futility(args.out_root) else 0)
    if args.summarize == 1:
        print(json.dumps({e: {"usable": v["usable"], "complete": v["complete"],
                              "futile": v["futile"]}
                          for e, v in summarize_stage1(args.out_root).items()}))
        return
    if args.summarize == 2:
        summarize_stage2(args.out_root)
        return
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    smoke = args.sim and args.seed == SMOKE_SEED
    if n_epochs != st.CANONICAL["n_epochs"] and not smoke:
        ap.error("non-canonical epochs are for smoke runs only")
    if smoke and args.out_root.resolve() == OUT.resolve():
        ap.error("smoke runs must use a separate --out_root")
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        if args.seed not in SEEDS and not smoke:
            ap.error(f"seed {args.seed} is neither a validation seed {SEEDS} nor the smoke seed")
        if args.seed in SEEDS and tuple(args.estimators) != ESTIMATORS:
            ap.error("validation runs use both estimators")
        sim = cf.make_sim(args.scenario, args.seed)
        sd = cf.sim_sender_draws(sim, args.seed)
        truth = presence_truth(sim)
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "n_edges": int(len(sim.src)), "n_units": int(sim.n_units),
                "crop_tries": sim.crop_tries, "type_names": sim.ct_names,
                "type_pairs": sim.type_pairs, "true": sorted(truth[0]),
                "affected": sorted(truth[1]), "trap": sorted(truth[2]),
                "contact_cell": sorted(truth[3])}
        run(bcs.run_name(args.scenario, args.seed), sim, info, args.estimators,
            args.out_root, args.device, n_epochs, sd, truth=truth)
    else:
        ok = stage1_passing(args.out_root)
        est = [e for e in args.estimators if e in ok]
        if not est:
            ap.error(f"no requested estimator passed stage 1 (passing: {ok})")
        data, info = cf.real_data()
        run(REAL_NAME, data, info, est, args.out_root, args.device, n_epochs,
            bcs.real_sender_draws(data))


if __name__ == "__main__":
    main()
