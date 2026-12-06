"""EXPLORATORY (not pre-registered): two-sided look-alike for the locate-then-test contact
contrast of tile_contact_study.

WHY
  NicheSim plants a contact effect on BOTH ends of an edge: the sender's program ligands and the
  receiver's program receptors rise with the number of contact edges (NicheSim._counts_cells).
  The current look-alike keeps the sender and swaps only the receiver, so the sender-side rise is
  in the numerator and the denominator alike and cancels: only half of the planted signal is
  tested. The pre-registered two-draw study stopped for futility because contact_4 was not
  called in seeds 45, 46 and 49 (seedtopic one-draw H t 0.11, 1.22, 1.39).
  Here the look-alike also replaces the sender, by a same-type cell from the same spatial block
  (simulate_ccc.null_local_edges with sender and receiver roles swapped: a permutation of the
  senders within sender-type x block strata, so look-alike senders have the real senders'
  degree distribution, as look-alike receivers do).

ARMS (same fit, same usable edges)
  one_sided  C = real vs (s, r0);   C_nc = (s, r1) vs (s, r0)          (tile_contact_study)
  two_sided  C = real vs (s0, r0);  C_nc = (s1, r1) vs (s0, r0)
  r0, r1 = NicheSim's nl_dst, nl2_dst; s0, s1 = sender look-alikes, per patient u seeds
  seed*1000 + u + 2*DRAW_OFFSET and + 3*DRAW_OFFSET. Usable edge: sender, receiver and all four
  look-alikes on one checkerboard colour, and neither look-alike sender equal to its look-alike
  receiver (possible in same-type pairs; those edges are excluded from both arms). One canonical SeedTopic fit on the real documents
  scores every edge set; model_free likewise. Locator, K_NEIGH, FRAC, H / DvC, BH and
  scs.evaluate as tile_contact_study; plus the oracle region (planted niche) for contact runs.

RUNS (submit_explore_twosided.sbatch): contact_4 on seeds 45, 46, 49 (the failures),
contact_16 seed 46, and null / expr / comp / depth seed 45 (false-call traps). Seeds 45-49 are
spent validation seeds, so this is exploration; any arm worth keeping gets a pre-registered
study on fresh seeds.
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
import explore_locate_diag as eld  # noqa: E402
import split_contact_study as scs  # noqa: E402
import tile_contact_study as tcs  # noqa: E402

DRAW_OFFSET = 100_000
ESTIMATORS = ("seedtopic", "model_free")


def sender_draws(sim, seed: int, js=(2, 3)) -> np.ndarray:
    """[len(js), E] look-alike senders (sender type and block kept), per patient u seed
    seed*1000 + u + j*DRAW_OFFSET."""
    from simulate_ccc import null_local_edges

    out = np.empty((len(js), len(sim.src)), dtype=np.int64)
    for u in range(int(sim.unit.max()) + 1):
        cells = np.flatnonzero(sim.unit == u)
        off = int(cells[0])
        if not np.array_equal(cells, np.arange(off, off + len(cells))):
            raise ValueError("patient cells are not contiguous")
        e = np.flatnonzero(sim.unit[sim.src] == u)
        if (sim.unit[sim.dst[e]] != u).any():
            raise ValueError("edges cross patients")
        s, d = sim.src[e] - off, sim.dst[e] - off
        for i, j in enumerate(js):
            ns_, _, _ = null_local_edges(sim.coords[cells], sim.ct[cells], d, s,
                                         seed * 1000 + u + j * DRAW_OFFSET)
            out[i, e] = ns_ + off
    if not (sim.ct[out] == sim.ct[sim.src][None]).all():
        raise ValueError("look-alike senders must keep the sender type")
    return out


def seedtopic_pair_scores(L, R, pairs: dict, feats, seeds, out_dir: Path, device: str,
                          n_epochs: int, early_stop: bool):
    """cs.seedtopic_scores with a sender array per edge set; trains on pairs['real'] only."""
    import ccc_ext_real as cer
    import seedtopic_ccc as st
    from run_directions_real import train_indices

    names = sorted(seeds, key=lambda k: seeds[k]["topic_index"])
    blocks, mods = [], {}
    for es, (s, d) in pairs.items():
        Y = st.edge_documents(L, R, s, d)
        mods[es] = Y.sum(1) > 0
        blocks.append(Y[mods[es]])
    sizes = [len(b) for b in blocks]
    E = len(pairs["real"][0])
    order = np.random.default_rng(cs.TRAIN_SEED).permutation(E)
    tr = train_indices(order, mods["real"], cs.MAX_TRAIN_DOCS)
    out = cer.fit_ext_subset(np.concatenate(blocks), feats, seeds, out_dir, ext={},
                             n_background=0, train_idx=tr, device=device, n_epochs=n_epochs,
                             early_stop=early_stop)
    if out["topic_names"] != names:
        raise RuntimeError("topic order differs from the seed topic_index order")
    scores, a = {}, 0
    for (es, m), k in zip(mods.items(), sizes):
        full = np.zeros((E, len(names)), dtype=np.float32)
        full[m] = out["theta"][a:a + k]
        scores[es] = full
        a += k
    return scores, {"n_train": int(len(tr)), "early_stop": out["early_stop"],
                    "n_epochs_run": out["n_epochs_run"]}


def main():
    import comm_niche_study as cns
    import niche_study as ns
    import seedtopic_ccc as st

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--analyse", action="store_true",
                    help="locator comparison from saved scores only (CPU)")
    args = ap.parse_args()
    if args.analyse:
        analyse(args.scenario, args.seed, args.save_dir)
        return
    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    tag = f"{args.scenario}_s{args.seed}"
    t0 = time.time()
    sim = ns.NicheSim(args.scenario, args.seed, pathology=cns.pathology())
    sd = sender_draws(sim, args.seed)
    clash = (sd[0] == sim.nl_dst) | (sd[1] == sim.nl2_dst)
    sd[:, clash] = sim.src[clash]
    pairs = {"real": (sim.src, sim.dst), "os0": (sim.src, sim.nl_dst),
             "os1": (sim.src, sim.nl2_dst), "ts0": (sd[0], sim.nl_dst),
             "ts1": (sd[1], sim.nl2_dst)}
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = tcs.background_cells(sim.type_pairs, S)
    case = np.arange(sim.n_units) < tcs.N_CASE
    planted = sim.group == 0
    col = tcs.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    ok = ((col[sim.src] == col[sim.dst]) & (col[sim.nl_dst] == col[sim.dst])
          & (col[sim.nl2_dst] == col[sim.dst]) & (col[sd] == col[sim.src][None]).all(0)
          & ~clash)
    e = np.flatnonzero(ok)
    print(f"=== {tag}: {len(sim.ct)} cells, {len(sim.src)} edges, look-alike sender = "
          f"look-alike receiver {clash.mean():.3f} (excluded), usable {ok.mean():.3f}, "
          f"n_epochs {n_epochs} git={cs.git_commit()}", flush=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    L, R = sim.L.astype(np.float32), sim.R.astype(np.float32)
    src, dst, d0, d1 = sim.src[e], sim.dst[e], sim.nl_dst[e], sim.nl2_dst[e]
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
            sc, info = seedtopic_pair_scores(L, R, pairs, sim.feats, sim.seeds,
                                             args.save_dir / f"model_{tag}", args.device,
                                             n_epochs, early_stop)
        np.savez(args.save_dir / f"scores_{tag}_{est}.npz", e=e,
                 **{k: v[e].astype(np.float32) for k, v in sc.items()})
        sc = {k: v[e].astype(np.float64) for k, v in sc.items()}
        eps = cs.EPS_FRAC * sc["real"].mean(0)
        rows = []
        for arm, (den, nc) in {"one_sided": ("os0", "os1"), "two_sided": ("ts0", "ts1")}.items():
            frames = []
            for comp, num in (("C", sc["real"]), ("C_nc", sc[nc])):
                V, _ = tcs.locate_test(num, sc[den], eps, sim.ct, src, dst, d0, d1, sim.unit,
                                       sim.coords, col, S, tcs.K_NEIGH, tcs.FRAC)
                frames.append(scs.test_table(V, case, S, D, est, comp))
            ev = scs.evaluate(pd.concat(frames, ignore_index=True), true, aff, base)
            o_t = None
            if args.scenario.startswith("contact_"):
                Vo, _ = eld.cross_fit("oracle_cf", None, None, sc["real"], sc[den], eps, sim.ct,
                                      src, d0, d1, dst, sim.unit, sim.coords, col, planted, S)
                to = scs.test_table(Vo, case, S, D, est, "C")
                to = to[(to.question == "H") & [k in true for k in zip(to.s, to.r, to.d)]]
                o_t = float(to.t.iloc[0]) if len(to) else None
            rows.append({"scenario": args.scenario, "seed": args.seed, "estimator": est,
                         "arm": arm, "oracle_t": o_t,
                         **{f"{q}_{k}": v for q in ("H", "DvC") for k, v in ev[q].items()}})
            for qn in ("H", "DvC"):
                h = ev[qn]
                tt = "" if h["t_true"] is None else \
                    f" | true cell t {h['t_true']:.2f} q {h['q_true']:.3g}"
                print(f"  {est:10s} {arm:9s} {qn:3s} | tests {h['n_tests']:4d} calls "
                      f"{h['n_calls']:2d} false {h['n_false']} background "
                      f"{h['n_background_calls']} | C_nc {h['C_nc_calls']}/{h['C_nc_tests']}{tt}",
                      flush=True)
            if o_t is not None:
                print(f"  {est:10s} {arm:9s} oracle H true cell t {o_t:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(args.save_dir / f"two_{tag}_{est}.csv", index=False)
        (args.save_dir / f"two_{tag}_{est}.json").write_text(json.dumps(
            {"info": info, "git": cs.git_commit(), "canonical": st.CANONICAL,
             "n_epochs": n_epochs, "usable": float(ok.mean())}, default=str))
        print(f"  {est} done ({time.time() - t1:.0f}s)", flush=True)
    print(f"=== {tag} done ({time.time() - t0:.0f}s)", flush=True)


ARMS = {"one_sided": ("os0", "os1"), "two_sided": ("ts0", "ts1")}
LOCATORS = {"real": ("knn", 100, 0.05, "real"), "residual": ("knn", 100, 0.05, "res")}


def analyse(scenario: str, seed: int, save_dir: Path):
    """Locator x arm grid from saved scores. Locator 'real' smooths the numerator alone
    (tile_contact_study's rule, checked against tcs.locate_test); 'residual' smooths numerator
    minus denominator. C_nc uses its own numerator in both. Same cross-fitting, test and BH."""
    import comm_niche_study as cns
    import niche_study as ns

    tag = f"{scenario}_s{seed}"
    sim = ns.NicheSim(scenario, seed, pathology=cns.pathology())
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = tcs.background_cells(sim.type_pairs, S)
    case = np.arange(sim.n_units) < tcs.N_CASE
    planted = sim.group == 0
    col = tcs.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    s_c, r_c = sim.type_pairs[cs.CONTACT_PROGRAM]
    loc_cell = (int(s_c), int(r_c), cs.CONTACT_PROGRAM)
    rows = []
    for est in ESTIMATORS:
        z = np.load(save_dir / f"scores_{tag}_{est}.npz")
        e = z["e"]
        sc = {k: z[k].astype(np.float64) for k in ("real", "os0", "os1", "ts0", "ts1")}
        src, dst, d0, d1 = sim.src[e], sim.dst[e], sim.nl_dst[e], sim.nl2_dst[e]
        eps = cs.EPS_FRAC * sc["real"].mean(0)
        checked = False
        for arm, (den, nc) in ARMS.items():
            for lname, (rule, par, frac, how) in LOCATORS.items():
                frames, pr = [], []
                for comp, num in (("C", sc["real"]), ("C_nc", sc[nc])):
                    V, p_ = eld.cross_fit(rule, par, frac, num, sc[den], eps, sim.ct, src, d0,
                                          d1, dst, sim.unit, sim.coords, col, planted, S,
                                          loc_cell=loc_cell if comp == "C" else None,
                                          locate=how)
                    if comp == "C" and how == "real" and not checked:
                        V0, _ = tcs.locate_test(num, sc[den], eps, sim.ct, src, dst, d0, d1,
                                                sim.unit, sim.coords, col, S, par, frac)
                        if not np.allclose(V, V0, equal_nan=True):
                            raise RuntimeError("cross_fit 'real' differs from tcs.locate_test")
                        checked = True
                    frames.append(scs.test_table(V, case, S, D, est, comp))
                    pr += p_
                ev = scs.evaluate(pd.concat(frames, ignore_index=True), true, aff, base)
                loc = tcs.localisation(np.array(pr, dtype=np.int64).reshape(-1, 6)) \
                    if scenario.startswith("contact_") else {}
                rows.append({"scenario": scenario, "seed": seed, "estimator": est, "arm": arm,
                             "locator": lname, "purity": loc.get("purity_median"),
                             "recall": loc.get("recall_median"),
                             **{f"{q}_{k}": v for q in ("H", "DvC") for k, v in ev[q].items()}})
                h = ev["H"]
                tt = "" if h["t_true"] is None else \
                    f" | true t {h['t_true']:.2f} q {h['q_true']:.3g}"
                print(f"  {est:10s} {arm:9s} {lname:8s} H | calls {h['n_calls']:2d} false "
                      f"{h['n_false']} | C_nc {h['C_nc_calls']}{tt} | purity "
                      f"{loc.get('purity_median')} recall {loc.get('recall_median')}", flush=True)
    pd.DataFrame(rows).to_csv(save_dir / f"locators_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
