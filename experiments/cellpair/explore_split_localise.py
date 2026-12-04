"""EXPLORATORY feasibility check (not a pre-registered study; seed 20 is excluded from any future
validation): locate-then-test within slides, with count splitting.

  Data: niche_study.NicheSim with the 9 control patients of comm_niche_study (26 disease
  patients identical to the default simulation, + 9 controls with pathology 0).
  Counts of every cell are thinned into two independent halves (Poisson in the simulation:
  L1 ~ Binomial(L, 1/2), L2 = L - L1). Each estimator scores both halves separately
  (seedtopic: one canonical fit per half; model_free: no fit).
  Half 1 chooses, per patient and cell (s, r, d), a region: the top `frac` of the patient's
  s -> r edges by smoothed half-1 residual (real minus null_local score, mean over the `k`
  nearest s -> r edges by sender position). Half 2 measures Delta_u = C(region) - C(rest) (v3
  contrast).
  Two questions, BH over all tested cells, call at q < 0.05:
    H    within-slide heterogeneity: one-sample t of Delta over the 26 disease patients.
         Background programs 0-2 are planted in patches in every patient, so calls on their
         type pairs are real heterogeneity (reported separately, not counted false).
    DvC  heterogeneity stronger in disease: Welch t of Delta, 26 disease vs 9 controls.
         Background-program calls are false here (same in both groups).
  Scores are saved (--save_dir) so the analysis can be rerun without refitting (--load).
  SeedTopic training uses early stopping iff it has >= 50,000 training documents (project
  size rule; st.CANONICAL["early_stop"] = False, used by all earlier cellpair studies, is
  overridden here only). The first job (5960751, 800 epochs) was cancelled at epoch ~230
  for this reason; its replayed losses would have stopped at epochs 126-182.
  --posthoc allows a split_contact_study validation seed, only to diagnose a closed criterion
  (2026-12-04: SeedTopic false H calls in the comp scenario, seeds 30 and 31); nothing chosen
  from such a run may be validated on that seed.

  python experiments/cellpair/explore_split_localise.py --scenario contact_16 --seed 20 \
      --estimators seedtopic model_free --device cuda:0 --save_dir <dir>
  python experiments/cellpair/explore_split_localise.py --scenario contact_16 --seed 20 \
      --estimators seedtopic model_free --save_dir <dir> --load
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402

GRID_K = (25, 50, 100)
GRID_FRAC = (0.1, 0.2)
FDR_CALL = 0.05
N_CASE = 26
EARLY_STOP_MIN_DOCS = 50_000
SIM_KEYS = ("coords", "ct", "unit", "group", "src", "dst")


def half_scores(sim, L, R, est, out_dir, device, n_epochs):
    sets = {"real": sim.dst, "nl": sim.nl_dst, "nl2": sim.nl2_dst}
    if est == "model_free":
        lib = L.sum(1) + R.sum(1)
        Ln, Rn = cs.normalise(L, lib), cs.normalise(R, lib)
        return {k: cs.mf_edge_scores(Ln, Rn, sim.src, d, sim.lig, sim.rec, sim.programs)
                for k, d in sets.items()}, {}
    n_docs = int(((L.sum(1)[sim.src] + R.sum(1)[sim.dst]) > 0).sum())
    n_train = min(n_docs, cs.MAX_TRAIN_DOCS)
    early_stop = n_train >= EARLY_STOP_MIN_DOCS
    sc, info = cs.seedtopic_scores(L.astype(np.float32), R.astype(np.float32), sim.src, sets,
                                   sim.feats, sim.seeds, out_dir, device, n_epochs,
                                   early_stop=early_stop)
    if info["n_train"] != n_train or info["early_stop"] is not early_stop:
        raise RuntimeError(f"training size / early stop mismatch: {info['n_train']} vs {n_train}")
    print(f"  seedtopic fit: {n_train} training documents, early_stop {early_stop}, "
          f"{info['n_epochs_run']} of {n_epochs} epochs", flush=True)
    return sc, info


def build(scenario, seed, estimators, save_dir: Path, device, n_epochs):
    import comm_niche_study as cns
    import niche_study as ns
    import seedtopic_ccc as st

    t0 = time.time()
    sim = ns.NicheSim(scenario, seed, pathology=cns.pathology())
    rng = np.random.default_rng([seed, 77])
    L, R = sim.L.astype(np.int64), sim.R.astype(np.int64)
    L1, R1 = rng.binomial(L, 0.5), rng.binomial(R, 0.5)
    halves = ((L1, R1), (L - L1, R - R1))
    save_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scenario}_s{seed}"
    np.savez(save_dir / f"sim_{tag}.npz", **{k: getattr(sim, k) for k in SIM_KEYS},
             type_pairs=np.asarray(sim.type_pairs), pathology=sim.pathology)
    (save_dir / f"sim_{tag}.json").write_text(json.dumps({
        "ct_names": sim.ct_names, "n_types": sim.n_types, "n_programs": len(sim.programs),
        "n_epochs": n_epochs, "canonical": st.CANONICAL, "git": cs.git_commit()}))
    for est in estimators:
        t1 = time.time()
        out = [half_scores(sim, Lh, Rh, est, save_dir / f"model_{tag}_{est}_h{i + 1}", device,
                           n_epochs) for i, (Lh, Rh) in enumerate(halves)]
        s = [o[0] for o in out]
        np.savez(save_dir / f"scores_{tag}_{est}.npz",
                 **{f"s{i + 1}_{k}": v.astype(np.float32) for i in range(2)
                    for k, v in s[i].items()})
        (save_dir / f"fit_{tag}_{est}.json").write_text(json.dumps([o[1] for o in out]))
        print(f"{tag} {est}: half scores in {time.time() - t1:.0f}s", flush=True)
    print(f"{tag}: built in {time.time() - t0:.0f}s", flush=True)


def contrasts(z, S, D, s1, s2, k, frac):
    ct, src, dst, unit, coords = z["ct"], z["src"], z["dst"], z["unit"], z["coords"]
    U = int(unit.max()) + 1
    eps1, eps2 = cs.EPS_FRAC * s1["real"].mean(0), cs.EPS_FRAC * s2["real"].mean(0)
    pair = ct[src] * S + ct[dst]
    eu = unit[src]
    order = np.lexsort((pair, eu))
    bounds = np.flatnonzero(np.diff(np.r_[-1, eu[order] * S * S + pair[order], -1]))
    Dl = np.full((U, S * S, D), np.nan)
    s_c, r_c = z["type_pairs"][cs.CONTACT_PROGRAM]
    loc = []

    def C(sc, eps, e, sel, d):
        return np.log(sc["real"][e[sel], d].mean() + eps[d]) - np.log(sc["nl"][e[sel], d].mean() + eps[d])

    for a, b in zip(bounds[:-1], bounds[1:]):
        e = order[a:b]
        n = len(e)
        m = max(cs.MIN_EDGES, int(round(frac * n)))
        if n - m < cs.MIN_EDGES:
            continue
        u, p = int(eu[e[0]]), int(pair[e[0]])
        xy = coords[src[e]]
        _, nb = cKDTree(xy).query(xy, k=min(k, n))
        stat = (s1["real"][e] - s1["nl"][e])[nb].mean(1)
        top = np.argsort(-stat, axis=0, kind="stable")[:m]
        for d in range(D):
            g = np.zeros(n, bool)
            g[top[:, d]] = True
            Dl[u, p, d] = C(s2, eps2, e, g, d) - C(s2, eps2, e, ~g, d)
            if u < N_CASE and p == s_c * S + r_c and d == cs.CONTACT_PROGRAM:
                pl = z["group"][src[e]] == 0
                if pl.any() and (~pl).any():
                    loc.append((roc_auc_score(pl, stat[:, d]), pl[g].mean(), pl.mean()))
    return Dl.reshape(U, -1), np.array(loc)


def report(z, names, S, D, scenario, V, loc, k, frac):
    import niche_study as ns

    U = V.shape[0]
    case = np.arange(U) < N_CASE
    idx = np.arange(S * S * D)
    s_, r_, d_ = idx // (S * D), (idx // D) % S, idx % D
    s_c, r_c = (int(x) for x in z["type_pairs"][cs.CONTACT_PROGRAM])
    true = (s_ == s_c) & (r_ == r_c) & (d_ == cs.CONTACT_PROGRAM)
    has = scenario.startswith("contact_")
    aff = ((s_ == s_c) | (r_ == r_c)) & ~true
    base = np.zeros_like(true)
    for d in cs.BASE_PROGRAMS:
        bs, br = (int(x) for x in z["type_pairs"][d])
        base |= (s_ == bs) & (r_ == br) & (d_ == d)
    ti = int(np.flatnonzero(true)[0])
    lq = (f"localisation AUROC {np.median(loc[:, 0]):.2f}, purity {loc[:, 1].mean():.2f} vs "
          f"{loc[:, 2].mean():.2f}" if len(loc) else "")
    res = {"H": ns.one_sample(V[case], cs.MIN_UNITS), "DvC": cs.welch(V, case, cs.MIN_UNITS)}
    for nm, r in res.items():
        q = cs.bh(np.where(r["tested"], r["p"], np.nan))
        call = q < FDR_CALL
        ok = (true | aff) & has
        if nm == "H":
            ok = ok | base
        false = call & ~ok
        print(f"  k {k:3d} frac {frac:.1f} {nm:3s} | tests {int(r['tested'].sum()):4d} calls "
              f"{int(call.sum()):2d} (background-program {int((call & base).sum())}) false "
              f"{int(false.sum()):2d} | true t {r['t'][ti]:.2f} q {q[ti]:.3g}"
              + (f" | {lq}" if nm == "H" else ""))
        for j in np.flatnonzero(false):
            print(f"      false: {names[s_[j]]} -> {names[r_[j]]} program {d_[j]} "
                  f"t {r['t'][j]:.2f}")


def analyse(scenario, seed, estimators, save_dir: Path):
    tag = f"{scenario}_s{seed}"
    z = dict(np.load(save_dir / f"sim_{tag}.npz"))
    meta = json.loads((save_dir / f"sim_{tag}.json").read_text())
    S, D, names = meta["n_types"], meta["n_programs"], meta["ct_names"]
    for est in estimators:
        f = np.load(save_dir / f"scores_{tag}_{est}.npz")
        s1 = {k: f[f"s1_{k}"].astype(np.float64) for k in ("real", "nl")}
        s2 = {k: f[f"s2_{k}"].astype(np.float64) for k in ("real", "nl")}
        print(f"\n=== {scenario} seed {seed} {est}", flush=True)
        for k, frac in itertools.product(GRID_K, GRID_FRAC):
            V, loc = contrasts(z, S, D, s1, s2, k, frac)
            report(z, names, S, D, scenario, V, loc, k, frac)
            sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--estimators", nargs="+", default=["model_free"],
                    choices=["seedtopic", "model_free"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_epochs", type=int, default=None)
    ap.add_argument("--save_dir", type=Path, required=True)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--posthoc", action="store_true",
                    help="diagnose a split_contact_study validation seed after its verdict")
    args = ap.parse_args()
    import split_contact_study as scs

    if args.seed != 20 and not (args.posthoc and args.seed in scs.SEEDS):
        ap.error("exploratory checks use seed 20 (or a validation seed with --posthoc)")
    if not args.load:
        import seedtopic_ccc as st

        build(args.scenario, args.seed, args.estimators, args.save_dir, args.device,
              args.n_epochs or st.CANONICAL["n_epochs"])
    analyse(args.scenario, args.seed, args.estimators, args.save_dir)


if __name__ == "__main__":
    main()
