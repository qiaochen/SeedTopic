"""EXPLORATORY (not pre-registered): a both-ends call rule for the known-niche contact contrast
(niche_contact_v3), and one-end traps it should reject.

WHY
  v3 has the power (seedtopic called contact_4 in 5 of 5 seeds, t 6.2-8.6) but its look-alike
  keeps the sender, so C measures only the receiver side. On xenium_pf the 11 T12 calls were
  carried by receiver ACKR1 with no sender dose-response (tniche_followup.py --robust): a
  receiver state at contacts, which C cannot tell from communication. NicheSim never tests
  this: every planted contact raises both the sender's ligands and the receiver's receptors.

DESIGN
  Components (cs.components, niche tests and BH exactly as v3; one canonical seedtopic fit on the
  real documents scores every edge set; model_free likewise):
    receiver side  C_R = real vs (s, r0); C_nc_R = (s, r1) vs (s, r0)      (= v3)
    sender side    C_S = real vs (s0, r); C_nc_S = (s1, r) vs (s0, r)
  r0, r1 = NicheSim's nl_dst, nl2_dst; s0, s1 = look-alike senders (sender type and block kept;
  simulate_ccc.null_local_edges with the roles swapped; per patient seed*1000 + u + j*100000,
  j = 2, 3).
  Rules: v3 (C_R calls), sender (C_S calls), both = intersection-union test per cell:
  p = max(p_R, p_S) if t_R and t_S have the same sign, else 1; BH over cells tested on both
  sides; call at q < 0.05; C_nc_both likewise from C_nc_R and C_nc_S.
  Traps (OneEndSim): recvonly_16 / sendonly_16 = contact_16 with the contact program added to the
  receiver's receptors only / the sender's ligands only. Truth for communication: none, so a
  call of the contact cell is a false call there.

RUNS (submit_explore_bothends.sbatch), spent v3 seeds 10 and 11 (exploration only):
contact_4, contact_16, recvonly_16, sendonly_16 on seed 10; null, expr on seed 10; contact_4,
recvonly_16 on seed 11.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import explore_twosided as et  # noqa: E402
import niche_contact_v3 as v3  # noqa: E402
import niche_study as ns  # noqa: E402
import split_contact_study as scs  # noqa: E402

ESTIMATORS = ("seedtopic", "model_free")
ONE_END = {"recvonly": "R", "sendonly": "L"}
SIDES = {"R": ("os0", "os1"), "S": ("ss0", "ss1")}


class OneEndSim(ns.NicheSim):
    """contact_<rate> with the contact program added to one end only."""

    def __init__(self, scenario: str, seed: int, **kw):
        end, rate = scenario.split("_")
        self.one_end = ONE_END[end]
        super().__init__(f"contact_{rate}", seed, **kw)
        self.contact_cell = super().truth()["N"]["C"]
        self.scenario = scenario

    def _counts_cells(self, src, dst, rates, base_L, base_R, lib, rng):
        N, K = len(base_L), 6
        prog_L = self.member.astype(float) @ self.A_L.T
        prog_L /= np.maximum(prog_L.sum(1, keepdims=True), 1e-12)
        prog_R = self.member.astype(float) @ self.A_R.T
        prog_R /= np.maximum(prog_R.sum(1, keepdims=True), 1e-12)
        rate_L, rate_R = base_L.copy(), base_R.copy()
        for d, (rate, a) in rates.items():
            one = d == cs.CONTACT_PROGRAM
            if not one or self.one_end == "L":
                rate_L += rate * (np.bincount(src[a], minlength=N) / K)[:, None] * prog_L[d][None]
            if not one or self.one_end == "R":
                rate_R += rate * (np.bincount(dst[a], minlength=N) / K)[:, None] * prog_R[d][None]
        mu_L = rate_L / rate_L.sum(1, keepdims=True) * lib[:, None]
        mu_R = rate_R / rate_R.sum(1, keepdims=True) * lib[:, None]
        return rng.poisson(mu_L).astype(np.float32), rng.poisson(mu_R).astype(np.float32)

    def truth(self):
        return {"N": {"C": (set(), set())}}


def make_sim(scenario: str, seed: int):
    if scenario.split("_")[0] in ONE_END:
        return OneEndSim(scenario, seed)
    sim = ns.NicheSim(scenario, seed)
    sim.contact_cell = sim.truth()["N"]["C"] if scenario.startswith("contact_") else (set(), set())
    return sim


def receiver_kept_sender_draws(sim, seed: int) -> np.ndarray:
    """[2, E] look-alike senders for (s', r) documents; et.sender_draws keeps the real receiver
    as the partner, so s' != r."""
    out = et.sender_draws(sim, seed)
    if (out == sim.dst[None]).any():
        raise ValueError("look-alike sender equals the receiver")
    return out


def side_table(sim, sc, den, nc, est):
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    if (eps <= 0).any():
        raise ValueError(f"{est}: program with zero mean real score")
    keep = sim.unit_mask[sim.unit[sim.src]]
    src, dst = sim.src[keep], sim.dst[keep]
    S_ = {k: v[keep] for k, v in sc.items()}
    remap = np.full(sim.n_units, -1)
    remap[np.flatnonzero(sim.unit_mask)] = np.arange(int(sim.unit_mask.sum()))
    unit = np.where(sim.unit_mask[sim.unit], remap[sim.unit], 0)
    U, G = int(sim.unit_mask.sum()), sim.n_groups
    comp = cs.components(S_["real"], S_[den], S_[nc], src, dst, sim.ct, unit * G + sim.group,
                         sim.n_types, U * G, eps)
    df = ns.niche_tests(comp, U, G, sim.niches, sim.ref, cs.MIN_UNITS)
    df.insert(0, "estimator", est)
    return v3.contact_table(df)


def both_table(tR: pd.DataFrame, tS: pd.DataFrame) -> pd.DataFrame:
    key = ["estimator", "component", "niche", "s", "r", "d"]
    m = tR[key + ["t", "p", "effect"]].merge(tS[key + ["t", "p", "effect"]], on=key,
                                               suffixes=("_R", "_S"))
    same = np.sign(m.t_R) == np.sign(m.t_S)
    m["p"] = np.where(same, np.maximum(m.p_R, m.p_S), 1.0)
    m["t"] = np.where(same, np.sign(m.t_R) * np.minimum(m.t_R.abs(), m.t_S.abs()), 0.0)
    m["q"] = np.nan
    for _, g in m.groupby(["estimator", "component"]):
        m.loc[g.index, "q"] = cs.bh(g["p"].to_numpy())
    m["call"] = m["q"] < v3.FDR_CALL
    return m


def evaluate(df: pd.DataFrame, truth, contact_cell) -> dict:
    true, aff = truth
    g = df[df.component == "C"]
    keys = list(zip(g.s, g.r, g.d))
    ok = np.array([k in true or k in aff for k in keys], bool)
    is_cc = np.array([k in contact_cell[0] for k in keys], bool)
    call = g.call.to_numpy(bool)
    nc = df[df.component == "C_nc"]
    cc = g[is_cc]
    return {"n_tests": int(len(g)), "n_calls": int(call.sum()),
            "n_false": int((call & ~ok).sum()), "true_called": int((call & is_cc & ok).sum()),
            "contact_cell_called": int((call & is_cc).sum()),
            "t_contact_cell": float(cc.t.iloc[0]) if len(cc) else None,
            "C_nc_calls": int(nc.call.sum())}


def main():
    import seedtopic_ccc as st

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--cells_per_patient", type=int, default=None, help="smoke only")
    args = ap.parse_args()
    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    if args.cells_per_patient:
        orig = ns.NicheSim.__init__
        ns.NicheSim.__init__ = lambda self, *a, **k: orig(
            self, *a, **{**k, "cells_per_patient": args.cells_per_patient})
    tag = f"{args.scenario}_s{args.seed}"
    t0 = time.time()
    sim = make_sim(args.scenario, args.seed)
    sd = receiver_kept_sender_draws(sim, args.seed)
    pairs = {"real": (sim.src, sim.dst), "os0": (sim.src, sim.nl_dst),
             "os1": (sim.src, sim.nl2_dst), "ss0": (sd[0], sim.dst), "ss1": (sd[1], sim.dst)}
    truth = sim.truth()["N"]["C"]
    print(f"=== {tag}: {len(sim.ct)} cells, {len(sim.src)} edges, contact cell "
          f"{sorted(sim.contact_cell[0])}, truth {sorted(truth[0])}, n_epochs {n_epochs} "
          f"git={cs.git_commit()}", flush=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    L, R = sim.L.astype(np.float32), sim.R.astype(np.float32)
    rows, frames = [], []
    for est in ESTIMATORS:
        t1 = time.time()
        if est == "model_free":
            lib = L.sum(1) + R.sum(1)
            Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
            sc = {k: cs.mf_edge_scores(Ln, Rn, s, d, sim.lig, sim.rec, sim.programs)
                  for k, (s, d) in pairs.items()}
            info = {}
        else:
            n_docs = int(((L.sum(1)[sim.src] + R.sum(1)[sim.dst]) > 0).sum())
            early_stop = min(n_docs, cs.MAX_TRAIN_DOCS) >= scs.EARLY_STOP_MIN_DOCS
            sc, info = et.seedtopic_pair_scores(L, R, pairs, sim.feats, sim.seeds,
                                                args.save_dir / f"model_{tag}", args.device,
                                                n_epochs, early_stop)
        np.savez(args.save_dir / f"scores_{tag}_{est}.npz",
                 **{k: v.astype(np.float32) for k, v in sc.items()}, s0=sd[0], s1=sd[1])
        sc = {k: v.astype(np.float64) for k, v in sc.items()}
        tabs = {side: side_table(sim, sc, den, nc, est) for side, (den, nc) in SIDES.items()}
        tabs["both"] = both_table(tabs["R"], tabs["S"])
        for rule, tb in (("v3", tabs["R"]), ("sender", tabs["S"]), ("both", tabs["both"])):
            ev = evaluate(tb, truth, sim.contact_cell)
            rows.append({"scenario": args.scenario, "seed": args.seed, "estimator": est,
                         "rule": rule, **ev})
            frames.append(tb.assign(rule=rule))
            tc = "" if ev["t_contact_cell"] is None else f" | contact cell t {ev['t_contact_cell']:.2f}"
            print(f"  {est:10s} {rule:6s} | tests {ev['n_tests']:4d} calls {ev['n_calls']:2d} "
                  f"false {ev['n_false']} contact cell called {ev['contact_cell_called']} | "
                  f"C_nc {ev['C_nc_calls']}{tc}", flush=True)
        (args.save_dir / f"both_{tag}_{est}.json").write_text(json.dumps(
            {"info": info, "git": cs.git_commit(), "canonical": st.CANONICAL,
             "n_epochs": n_epochs}, default=str))
        print(f"  {est} done ({time.time() - t1:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(args.save_dir / f"both_{tag}.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(args.save_dir / f"tests_{tag}.csv.gz",
                                                index=False, float_format="%.6g")
    print(f"=== {tag} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
