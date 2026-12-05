"""EXPLORATORY (not pre-registered): more look-alike (null_local) draws in the contrast
denominator of tile_contact_study, on seed 20 only.

explore_power.py (seed 20) showed that averaging the two existing draws raised the located
contact_4 t from 3.78 to 5.72 with no false calls, but used up null_local2, the numerator of the
negative control C_nc. Here each patient gets N_DRAWS null_local draws (draws 0 and 1 are the
simulator's nl_dst and nl2_dst, checked; draws j >= 2 use seed offset j * 100_000, as
condition_study.null_edges does for draw 1), and ONE canonical full-count SeedTopic fit scores the
real edges and every draw (training on the real documents only, as cs.seedtopic_scores does).

Arms, on the edges usable under all draws (src, dst and every decoy receiver on one colour):
  m decoys (m in DENOMS)  C    = real vs mean of draws [0, m)
                          C_nc = mean of draws [m, 2m) vs mean of draws [0, m)   (when 2m <= N_DRAWS)
Everything else as tile_contact_study: real-score locator (C_nc: its numerator), K_NEIGH 100,
FRAC 0.05, H over 26 disease patients, DvC 26 vs 9, BH per question, scs.evaluate with the
background-spillover rule; plus the oracle region (planted niche, test-colour edges).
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

N_DRAWS = 4
DENOMS = (1, 2, 4)
DRAW_OFFSET = 100_000


def decoy_draws(sim, n_draws: int = N_DRAWS) -> np.ndarray:
    """[n_draws, E] decoy receivers; per patient, draw j uses seed*1000 + u + j*DRAW_OFFSET."""
    from simulate_ccc import null_local_edges

    out = np.empty((n_draws, len(sim.src)), dtype=np.int64)
    for u in range(sim.n_units):
        cells = np.flatnonzero(sim.unit == u)
        off = int(cells[0])
        if not np.array_equal(cells, np.arange(off, off + len(cells))):
            raise ValueError("patient cells are not contiguous")
        e = np.flatnonzero(sim.unit[sim.src] == u)
        s, d = sim.src[e] - off, sim.dst[e] - off
        for j in range(n_draws):
            nd, _, _ = null_local_edges(sim.coords[cells], sim.ct[cells], s, d,
                                        sim.seed * 1000 + u + j * DRAW_OFFSET)
            out[j, e] = nd + off
    if not (np.array_equal(out[0], sim.nl_dst) and np.array_equal(out[1], sim.nl2_dst)):
        raise ValueError("draws 0 and 1 do not reproduce the simulator's nl_dst and nl2_dst")
    if not (sim.ct[out] == sim.ct[sim.dst][None]).all():
        raise ValueError("decoys must keep the receiver type")
    return out


def main():
    import comm_niche_study as cns
    import niche_study as ns
    import seedtopic_ccc as st

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--load", action="store_true")
    args = ap.parse_args()
    seed = 20
    tag = f"{args.scenario}_s{seed}"
    t0 = time.time()
    sim = ns.NicheSim(args.scenario, seed, pathology=cns.pathology())
    sim.seed = seed
    draws = decoy_draws(sim)
    print(f"=== {tag}: {len(sim.ct)} cells, {len(sim.src)} edges, {N_DRAWS} draws "
          f"({time.time() - t0:.0f}s) git={cs.git_commit()}", flush=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    f = args.save_dir / f"multi_{tag}_seedtopic.npz"
    keys = ["real"] + [f"d{j}" for j in range(N_DRAWS)]
    if not args.load:
        L, R = sim.L.astype(np.float32), sim.R.astype(np.float32)
        sets = dict(zip(keys, [sim.dst, *draws]))
        n_docs = int(((L.sum(1)[sim.src] + R.sum(1)[sim.dst]) > 0).sum())
        early_stop = min(n_docs, cs.MAX_TRAIN_DOCS) >= scs.EARLY_STOP_MIN_DOCS
        sc, info = cs.seedtopic_scores(L, R, sim.src, sets, sim.feats, sim.seeds,
                                       args.save_dir / f"multi_model_{tag}", args.device,
                                       st.CANONICAL["n_epochs"], early_stop=early_stop)
        np.savez(f, **{k: v.astype(np.float32) for k, v in sc.items()})
        (args.save_dir / f"multi_{tag}_seedtopic.json").write_text(json.dumps(
            {"info": info, "git": cs.git_commit(), "canonical": st.CANONICAL}, default=str))
        print(f"  seedtopic fit: {info['n_train']} training documents, early_stop "
              f"{info['early_stop']}, {info['n_epochs_run']} of {st.CANONICAL['n_epochs']} "
              f"epochs ({time.time() - t0:.0f}s)", flush=True)
    z = np.load(f)
    sc = {k: z[k].astype(np.float64) for k in keys}
    S, D = sim.n_types, sim.mask.shape[0]
    true, aff = sim.truth()["N"]["C"]
    base = tcs.background_cells(sim.type_pairs, S)
    case = np.arange(sim.n_units) < tcs.N_CASE
    planted = sim.group == 0
    col = tcs.tile_colour(sim.coords, sim.src, sim.dst, sim.unit)
    ok = (col[sim.src] == col[sim.dst]) & (col[draws] == col[sim.dst][None]).all(0)
    print(f"  usable under all draws {ok.mean():.3f} (under draws 0-1 "
          f"{((col[sim.src] == col[sim.dst]) & (col[draws[:2]] == col[sim.dst]).all(0)).mean():.3f})",
          flush=True)
    e = np.flatnonzero(ok)
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    src, dst, d0, d1 = sim.src[e], sim.dst[e], draws[0, e], draws[1, e]
    D_ = np.stack([sc[f"d{j}"][e] for j in range(N_DRAWS)])
    real = sc["real"][e]
    rows = []
    for m in DENOMS:
        den = D_[:m].mean(0)
        comps = {"C": real}
        if 2 * m <= N_DRAWS:
            comps["C_nc"] = D_[m:2 * m].mean(0)
        frames = []
        for comp, num in comps.items():
            V, _ = tcs.locate_test(num, den, eps, sim.ct, src, dst, d0, d1, sim.unit, sim.coords,
                                   col, S, tcs.K_NEIGH, tcs.FRAC)
            frames.append(scs.test_table(V, case, S, D, "seedtopic", comp))
        ev = scs.evaluate(pd.concat(frames, ignore_index=True), true, aff, base)
        row = {"arm": f"{m} decoy{'s' if m > 1 else ''}", "control": "C_nc" in comps}
        if args.scenario.startswith("contact_"):
            Vo, _ = eld.cross_fit("oracle_cf", None, None, real, den, eps, sim.ct, src, d0, d1,
                                  dst, sim.unit, sim.coords, col, planted, S)
            to = scs.test_table(Vo, case, S, D, "seedtopic", "C")
            to = to[(to.question == "H")]
            tr = to[[k in true for k in zip(to.s, to.r, to.d)]]
            row["oracle_t"] = float(tr.t.iloc[0]) if len(tr) else None
        rows.append((row, ev))
    for row, ev in rows:
        for qn in ("H", "DvC"):
            h = ev[qn]
            t_true = "" if h["t_true"] is None else f" | true cell t {h['t_true']:.2f} q {h['q_true']:.3g}"
            nc = f"C_nc {h['C_nc_calls']}/{h['C_nc_tests']}" if row["control"] else "C_nc n/a"
            print(f"  {row['arm']:9s} {qn:3s} | tests {h['n_tests']:4d} calls {h['n_calls']:2d} "
                  f"false {h['n_false']} background {h['n_background_calls']} | {nc}{t_true}",
                  flush=True)
        if "oracle_t" in row:
            print(f"  {row['arm']:9s} oracle H true cell t {row['oracle_t']}", flush=True)
    print(f"=== {tag} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
