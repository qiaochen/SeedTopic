"""Pre-registered study: a both-ends call rule for the known-niche contact contrast
(niche_contact_v3), validated on simulation with one-end traps; real data (xenium_pf) only for an
estimator that passes.

WHY
  v3 has the power (seedtopic called contact_4 in 5 of 5 seeds 10-14, t 6.2-8.6) but its
  look-alike keeps the sender, so its contrast C measures only the receiver side. On xenium_pf
  the 11 T12 calls were carried by receiver ACKR1 with no sender dose-response
  (tniche_followup.py --robust, job 5984292): a receiver state at contacts, which C cannot tell
  from communication. NicheSim never tested this, since every planted contact raises both the
  sender's ligands and the receiver's receptors.
  Exploration (explore_bothends.py, job 5985234, spent v3 seeds 10 and 11; seedtopic):
    recvonly_16  v3 rule 4 and 5 false calls (contact cell t 10.39, 10.22); both rule 0 and 0.
    sendonly_16  sender-side rule 7 false calls; v3 0; both 0.
    contact_4    both rule called in both seeds (t 6.30, 5.33); contact_16 called (t 11.43);
                 null and expr seed 10: no call by any rule. model_free: contact_4 not called.

DESIGN (one canonical seedtopic fit on the real documents scores every edge set, early stopping
by the size rule scs.EARLY_STOP_MIN_DOCS as in the later contact studies (v3 itself ran with
st.CANONICAL early_stop False); model_free likewise; cs.components, ns.niche_tests and the v3
BH / call threshold unchanged)
  receiver side  C_R = real vs (s, r0);  C_nc_R = (s, r1) vs (s, r0)          (= v3)
  sender side    C_S = real vs (s0, r);  C_nc_S = (s1, r) vs (s0, r)
  Simulation: r0, r1 = NicheSim's nl_dst, nl2_dst; s0, s1 = look-alike senders (sender type and
  spatial block kept, partner = the real receiver so s0 != r; simulate_ccc.null_local_edges with
  the roles swapped; per patient seed*1000 + u + j*100000, j = 2, 3).
  Real data: r0 = edges.npz null_local_dst, r1 = run_directions_real contrast draw (as v3);
  s0, s1 = build_edges_ccc strata with the roles swapped (sender type x sample x spatial block,
  stratified permutation of senders, repair against the real receiver), seeds NULL_LOCAL_SEED +
  REAL_SENDER_OFFSETS.
  PRIMARY RULE "both" (intersection-union test per niche x sender type x receiver type x program):
    p = max(p_R, p_S) if t_R and t_S have the same sign, else 1; BH over cells tested on both
    sides; call at q < v3.FDR_CALL (0.05); C_nc likewise from C_nc_R and C_nc_S.
  Descriptive rules (same runs): v3 (C_R alone), sender (C_S alone).

SIMULATION (stage 1): fresh SEEDS 50-54; scenarios null, expr, comp, depth, contact_4,
contact_16, contact_64 (NicheSim, default pathology, as v3) and the one-end traps recvonly_16,
sendonly_16 (explore_bothends.OneEndSim: contact_16 with the contact program added to the
receiver's receptors only / the sender's ligands only; no communication truth, so every call
there is false). Truth otherwise as niche_contact_study (true and affected cells allowed).
CRITERIA (rule "both", per estimator):
  V1  null, expr, comp, depth: at most 1 of 5 seeds with any C call; contact_4/16/64: mean FDP
      <= 0.10.
  V2  contact_16: the contact cell called in >= 3 of 5 seeds.
  V3  recvonly_16 and sendonly_16: at most 1 of 5 seeds with any C call.
  V4  every scenario: at most 1 of 5 seeds with any C_nc call.
  Usable on real data: V1-V4 all pass. Descriptive: contact_4 calls; v3 and sender rules.
  Early stop for futility: seed-major launcher (run_bothends_contact_sim.sh), --futility after
  every finished run; stop only when every estimator has a criterion (V1-V4) that can no longer
  pass. Smoke runs (SMOKE_SEED 96, separate output root) check the plumbing only.
REAL DATA (stage 2): xenium_pf TNiche, then CNiche, estimators passing stage 1 only; report the
three rules side by side for every v3 call.

REVISION LOG
  2026-12-06 stage 1 PASSED for seedtopic and model_free (45 of 45 runs, git 132ad59; launcher
    first submitted without --sim, every run exited at argument parsing, no results; fixed and
    relaunched). Rule both, seedtopic: no call in null / expr / comp / depth or either trap
    (0 of 5 seeds each); contact FDP 0; contact_16 called 5 of 5 (mean t 10.9); contact_4 3 of 5
    (descriptive); no C_nc call. Same runs, v3 rule: recvonly_16 called in 5 of 5 seeds (mean 4.0
    false calls), depth 2 of 5; sender rule: sendonly_16 5 of 5. model_free both: contact_4 0 of 5.
    Stage 2 submitted (job 5988390).
  2026-12-06 stage 2 done (job 5988389, git eb06645; a second copy, job 5988390, shared the work
    directory and crashed when 5988389 removed it; the fits are in memory and deterministic, so
    5988389's results stand). Rule both: 0 calls in TNiche and CNiche for both estimators; C_nc 0.
    TNiche v3 rule (this refit, early stopping at 299 epochs): 14 seedtopic calls; their sender
    side is flat for the T12 Capillary / Venous calls, significantly negative for Venous ->
    Venous and Venous -> Capillary CXCL (t -4.0, -4.2), and positive only for T3 AT2 -> AT2
    CEACAM (receiver t 4.78, sender t 3.36, p_both 0.003) and T12 SMCs/Pericytes -> Venous CCL
    and CXCL (p_both 0.011, 0.013), none surviving BH over 848 cells. Sender rule alone: 328
    seedtopic / 57 model_free TNiche calls (C_nc 0). CNiche: no call by any rule.

Outputs: results_bothends_contact/{sim_<scenario>_s<seed>,real_xenium_pf_<niche>}/
         {tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/bothends_contact_study.py --sim --scenario contact_16 --seed 50
  python experiments/cellpair/bothends_contact_study.py --real --niche TNiche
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import explore_bothends as eb  # noqa: E402
import explore_twosided as et  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import niche_study as ns  # noqa: E402
import split_contact_study as scs  # noqa: E402

OUT = HERE / "results_bothends_contact"
SEEDS = (50, 51, 52, 53, 54)
SMOKE_SEED = 96
ESTIMATORS = ("seedtopic", "model_free")
SCENARIOS = ("null", "expr", "comp", "depth", "contact_4", "contact_16", "contact_64",
             "recvonly_16", "sendonly_16")
NO_TRUTH = ("null", "expr", "comp", "depth")
CONTACT = ("contact_4", "contact_16", "contact_64")
TRAPS = ("recvonly_16", "sendonly_16")
POWER_SCENARIO = "contact_16"
MIN_SEEDS_CALLED = 3
MAX_SEEDS_WITH_CALLS = 1
FDP_BAR = 0.10
RULES = ("both", "v3", "sender")
REAL_SENDER_OFFSETS = (5000, 6000)
logger = logging.getLogger("bothends_contact_study")


def constants() -> dict:
    return {"SEEDS": SEEDS, "SMOKE_SEED": SMOKE_SEED, "SCENARIOS": SCENARIOS,
            "NO_TRUTH": NO_TRUTH, "TRAPS": TRAPS, "POWER_SCENARIO": POWER_SCENARIO,
            "MIN_SEEDS_CALLED": MIN_SEEDS_CALLED, "MAX_SEEDS_WITH_CALLS": MAX_SEEDS_WITH_CALLS,
            "FDP_BAR": FDP_BAR, "FDR_CALL": v3.FDR_CALL, "RULES": RULES,
            "REAL_SENDER_OFFSETS": REAL_SENDER_OFFSETS,
            "EARLY_STOP_MIN_DOCS": scs.EARLY_STOP_MIN_DOCS, "MIN_EDGES": cs.MIN_EDGES,
            "MIN_UNITS": cs.MIN_UNITS, "EPS_FRAC": cs.EPS_FRAC,
            "MAX_TRAIN_DOCS": cs.MAX_TRAIN_DOCS, "niche_study": ns.constants()}


def real_sender_draws(data) -> np.ndarray:
    """[2, E] look-alike senders for real data: build_edges_ccc strata with the roles swapped."""
    from build_edges_ccc import (NULL_LOCAL_SEED, null_strata, repair_null, spatial_blocks,
                                 stratified_permutation)

    z = np.load(data.edges_path, allow_pickle=False)
    if not (np.array_equal(z["src"], data.src) and np.array_equal(z["dst"], data.dst)):
        raise ValueError("edges.npz differs from the loaded edges")
    coords, sample, dist = z["coords"], z["sample"], z["dist"]
    med = {s: float(np.median(dist[sample[data.src] == s])) for s in np.unique(sample)}
    strata = null_strata(data.src, sample, data.ct, spatial_blocks(coords, sample, med))
    out = np.empty((len(REAL_SENDER_OFFSETS), len(data.src)), dtype=np.int64)
    for i, off in enumerate(REAL_SENDER_OFFSETS):
        seed = NULL_LOCAL_SEED + off
        out[i], rep = repair_null(data.dst, stratified_permutation(data.src, strata, seed),
                                  strata, None, seed)
        logger.info("real sender draw %d: seed %d repair %s", i, seed, rep)
    check_sender_draws(out, data.src, data.dst, data.ct, sample)
    return out


def check_sender_draws(sd, src, dst, ct, sample=None):
    if not (ct[sd] == ct[src][None]).all():
        raise ValueError("look-alike senders must keep the sender type")
    if (sd == dst[None]).any():
        raise ValueError("look-alike sender equals the receiver")
    if sample is not None and not (sample[sd] == sample[src][None]).all():
        raise ValueError("look-alike senders must stay in the sample")


def edge_sets(data, sd) -> dict:
    return {"real": (data.src, data.dst), "os0": (data.src, data.nl_dst),
            "os1": (data.src, data.nl2_dst), "ss0": (sd[0], data.dst), "ss1": (sd[1], data.dst)}


def scores(est: str, data, pairs: dict, out_dir: Path, device: str, n_epochs: int):
    L, R = data.L, data.R
    if est == "model_free":
        lib = data.lib if hasattr(data, "lib") else L.sum(1) + R.sum(1)
        Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
        return {k: cs.mf_edge_scores(Ln, Rn, s, d, data.lig, data.rec, data.programs)
                for k, (s, d) in pairs.items()}, {}
    Lf = L.astype(np.float32) if isinstance(L, np.ndarray) else L
    Rf = R.astype(np.float32) if isinstance(R, np.ndarray) else R
    n_docs = int(((np.asarray(L.sum(1)).ravel()[data.src]
                   + np.asarray(R.sum(1)).ravel()[data.dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= scs.EARLY_STOP_MIN_DOCS
    sc, info = et.seedtopic_pair_scores(Lf, Rf, pairs, data.feats, data.seeds, out_dir, device,
                                        n_epochs, early_stop)
    if info["n_train"] != n_train or info["early_stop"] is not early_stop:
        raise RuntimeError(f"training size / early stop mismatch: {info} vs {n_train}")
    logger.info("seedtopic fit: %d training documents, early_stop %s, %d of %d epochs",
                n_train, early_stop, info["n_epochs_run"], n_epochs)
    return sc, info


def rule_tables(data, sc: dict, est: str) -> dict:
    sc = {k: v.astype(np.float64) for k, v in sc.items()}
    tabs = {"v3": eb.side_table(data, sc, "os0", "os1", est),
            "sender": eb.side_table(data, sc, "ss0", "ss1", est)}
    tabs["both"] = eb.both_table(tabs["v3"], tabs["sender"])
    return tabs


def run_name(scenario: str, seed: int) -> str:
    return f"sim_{scenario}_s{seed}"


def run(name: str, data, info: dict, estimators, out_root: Path, device: str, n_epochs: int,
        sd: np.ndarray, truth=None, contact_cell=None):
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
    logger.info("Start %s git=%s cells=%d edges=%d units=%d analysed=%d groups=%d types=%d "
                "seeds_md5=%s canonical=%s constants=%s", name, cns.git_commit(), len(data.ct),
                len(data.src), data.n_units, int(data.unit_mask.sum()), data.n_groups,
                data.n_types, seeds_md5, st.CANONICAL, constants())
    pairs = edge_sets(data, sd)
    frames, summ = [], {}
    for est in estimators:
        t1 = time.time()
        sc, est_info = scores(est, data, pairs, work / est, device, n_epochs)
        shutil.rmtree(work / est, ignore_errors=True)
        tabs = rule_tables(data, sc, est)
        s = {"runtime_s": None, **est_info}
        for rule in RULES:
            tb = tabs[rule]
            frames.append(tb.assign(rule=rule))
            s[f"n_calls_{rule}"] = int(tb.loc[tb.component == "C", "call"].sum())
            s[f"n_calls_C_nc_{rule}"] = int(tb.loc[tb.component == "C_nc", "call"].sum())
            if truth is not None:
                s[f"evaluation_{rule}"] = eb.evaluate(tb, truth, contact_cell)
        s["runtime_s"] = round(time.time() - t1, 1)
        summ[est] = s
        logger.info("%s %s done in %.0fs: %s", name, est, time.time() - t1,
                    {r: s.get(f"evaluation_{r}", s[f"n_calls_{r}"]) for r in RULES})
    shutil.rmtree(work, ignore_errors=True)
    pd.concat(frames, ignore_index=True).to_csv(out / "tests.csv.gz", index=False,
                                                float_format="%.6g")
    (out / "summary.json").write_text(scs.jdump({
        "name": name, "estimators": summ, "info": info, "constants": constants(),
        "canonical": st.CANONICAL, "n_epochs": n_epochs, "seeds_md5": seeds_md5,
        "git_commit": cns.git_commit(), "edges_path": getattr(data, "edges_path", None),
        "packages": cns.pkg_versions(("numpy", "scipy", "torch", "pyro-ppl", "scikit-learn")),
        "runtime_s": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}))


def stage1_passing(out_root: Path) -> list:
    f = out_root / "summary" / "stage1_verdicts.json"
    if not f.exists():
        return []
    return [e for e, v in json.loads(f.read_text()).items() if v.get("usable")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--niche", choices=("TNiche", "CNiche"), default="TNiche")
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS), choices=ESTIMATORS)
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    ap.add_argument("--cells_per_patient", type=int, default=None, help="smoke only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    smoke = args.sim and args.seed == SMOKE_SEED
    if (n_epochs != st.CANONICAL["n_epochs"] or args.cells_per_patient) and not smoke:
        ap.error("non-canonical epochs / size are for smoke runs only")
    if smoke and args.out_root.resolve() == OUT.resolve():
        ap.error("smoke runs must use a separate --out_root")
    if args.sim:
        if args.scenario is None or args.seed is None:
            ap.error("--sim needs --scenario and --seed")
        if args.seed not in SEEDS and not smoke:
            ap.error(f"seed {args.seed} is neither a validation seed {SEEDS} nor the smoke seed")
        if args.seed in SEEDS and tuple(args.estimators) != ESTIMATORS:
            ap.error("validation runs use both estimators")
        if args.cells_per_patient:
            orig = ns.NicheSim.__init__
            ns.NicheSim.__init__ = lambda self, *a, **k: orig(
                self, *a, **{**k, "cells_per_patient": args.cells_per_patient})
        sim = eb.make_sim(args.scenario, args.seed)
        sd = eb.receiver_kept_sender_draws(sim, args.seed)
        check_sender_draws(sd, sim.src, sim.dst, sim.ct)
        info = {"scenario": args.scenario, "seed": args.seed, "n_cells": int(len(sim.ct)),
                "n_edges": int(len(sim.src)), "crop_tries": sim.crop_tries,
                "niche_frac": sim.niche_frac, "type_names": sim.ct_names,
                "type_pairs": sim.type_pairs, "pathology": sim.pathology.tolist(),
                "contact_cell": sorted(sim.contact_cell[0])}
        run(run_name(args.scenario, args.seed), sim, info, args.estimators, args.out_root,
            args.device, n_epochs, sd, truth=sim.truth()["N"]["C"],
            contact_cell=sim.contact_cell)
    else:
        ok = stage1_passing(args.out_root)
        est = [e for e in args.estimators if e in ok]
        if not est:
            ap.error(f"no requested estimator passed stage 1 (passing: {ok})")
        data, info = ns.real_data(args.niche)
        sd = real_sender_draws(data)
        run(f"real_{ns.TAG}_{args.niche}", data, info, est, args.out_root, args.device,
            n_epochs, sd)


if __name__ == "__main__":
    main()
