"""Stage C simulation: planted LR communication programs on a spatial grid.

Each sample is a grid of cells with spatially patchy cell types. Programs are
disjoint sets of cognate LR pairs. Program d is active on edges i -> j with
type(i) = s_d, type(j) = t_d *and* both cells inside a program-specific disk.
Active senders up-regulate the program's ligands, active receivers its
receptors. Cells of the same type pair outside the disk are inactive, so a
model that only learns type pairs cannot separate them.

Modes
  recovery     : one sample, seeded with the true programs' pairs; reports
                 psi cosine and edge AUROC (all edges, and within the planted
                 sender/receiver type pair only).
  differential : control samples carry programs 0..D-2, case samples carry all
                 D programs. Checks that the case-only program is recovered as
                 a new topic and has higher case usage.

Usage:
  python experiments/cellpair/simulate.py --mode recovery --clean
  python experiments/cellpair/simulate.py --mode differential --clean
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edges import REPO, git_commit, knn_edges  # noqa: E402
from pair_model import CANONICAL, PairData, concat_pair_data, differential, fit, infer  # noqa: E402

logger = logging.getLogger("simulate")
OUT_DIR = REPO / "experiments" / "cellpair" / "results" / "simulation"


def make_lr_db(n_l: int, n_r: int, n_programs: int, pairs_per_program: int,
               n_background_pairs: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Incidence A_L, A_R and program membership (n_programs x P)."""
    pairs = set()
    prog_pairs = []
    lig_pool = rng.permutation(n_l)
    rec_pool = rng.permutation(n_r)
    per_l = n_l // (n_programs + 1)
    per_r = n_r // (n_programs + 1)
    for d in range(n_programs):
        ls = lig_pool[d * per_l:(d + 1) * per_l]
        rs = rec_pool[d * per_r:(d + 1) * per_r]
        cur = []
        while len(cur) < pairs_per_program:
            p = (int(rng.choice(ls)), int(rng.choice(rs)))
            if p not in pairs:
                pairs.add(p)
                cur.append(p)
        prog_pairs.append(cur)
    while len(pairs) < n_programs * pairs_per_program + n_background_pairs:
        pairs.add((int(rng.integers(n_l)), int(rng.integers(n_r))))
    pairs = sorted(pairs)
    for l in range(n_l):
        if not any(p[0] == l for p in pairs):
            pairs.append((l, int(rng.integers(n_r))))
    for r in range(n_r):
        if not any(p[1] == r for p in pairs):
            pairs.append((int(rng.integers(n_l)), r))
    pairs = sorted(set(pairs))
    idx = {p: i for i, p in enumerate(pairs)}
    P = len(pairs)
    A_L = np.zeros((n_l, P), np.float32)
    A_R = np.zeros((n_r, P), np.float32)
    for i, (l, r) in enumerate(pairs):
        A_L[l, i] = 1
        A_R[r, i] = 1
    member = np.zeros((n_programs, P), bool)
    for d, cur in enumerate(prog_pairs):
        member[d, [idx[p] for p in cur]] = True
    return A_L, A_R, member


def place_program(coords, ct, src, dst, s_t, r_t, rng, disk_radius, min_active,
                  max_tries=200):
    """Disk centred on a random s_t -> r_t edge; retry until >= min_active edges are active."""
    cand = np.where((ct[src] == s_t) & (ct[dst] == r_t))[0]
    if len(cand) == 0:
        raise ValueError(f"no {s_t}->{r_t} edges in this layout")
    for _ in range(max_tries):
        e = rng.choice(cand)
        c = 0.5 * (coords[src[e]] + coords[dst[e]])
        inside = np.linalg.norm(coords - c, axis=1) < disk_radius
        act = (ct[src] == s_t) & (ct[dst] == r_t) & inside[src] & inside[dst]
        if act.sum() >= min_active:
            return act
    raise ValueError(f"could not place program {s_t}->{r_t} with >= {min_active} active edges")


def simulate_sample(A_L, A_R, member, active_programs, n_types, grid, k, rng,
                    sample_id=0, base_rate=0.3, prog_rate=4.0, disk_radius=0.22,
                    lib_mean=200.0, min_active=10):
    n_l, n_r = A_L.shape[0], A_R.shape[0]
    xs, ys = np.meshgrid(np.linspace(0, 1, grid), np.linspace(0, 1, grid))
    coords = np.c_[xs.ravel(), ys.ravel()] + rng.normal(0, 0.2 / grid, (grid * grid, 2))
    N = coords.shape[0]
    centers = rng.uniform(0, 1, (n_types * 3, 2))
    ct = np.argmin(((coords[:, None] - centers[None]) ** 2).sum(-1), 1) % n_types

    type_L = rng.gamma(2.0, base_rate / 2.0, (n_types, n_l))
    type_R = rng.gamma(2.0, base_rate / 2.0, (n_types, n_r))
    src, dst, dist = knn_edges(coords, k)

    n_prog = member.shape[0]
    edge_active = np.zeros((len(src), n_prog), bool)
    sender_prog = np.zeros((N, n_prog))
    recv_prog = np.zeros((N, n_prog))
    type_pairs = []
    for d in range(n_prog):
        s_t, r_t = d % n_types, (d + 1) % n_types
        type_pairs.append((s_t, r_t))
        if d not in active_programs:
            continue
        act = place_program(coords, ct, src, dst, s_t, r_t, rng, disk_radius, min_active)
        edge_active[:, d] = act
        np.add.at(sender_prog[:, d], src[act], 1.0 / k)
        np.add.at(recv_prog[:, d], dst[act], 1.0 / k)

    prog_L = (member.astype(float) @ A_L.T)
    prog_L /= np.maximum(prog_L.sum(1, keepdims=True), 1e-12)
    prog_R = (member.astype(float) @ A_R.T)
    prog_R /= np.maximum(prog_R.sum(1, keepdims=True), 1e-12)
    rate_L = type_L[ct] + prog_rate * sender_prog @ prog_L
    rate_R = type_R[ct] + prog_rate * recv_prog @ prog_R
    lib = rng.gamma(5.0, lib_mean / 5.0, N)
    L = rng.poisson(rate_L / rate_L.sum(1, keepdims=True) * lib[:, None]).astype(np.float32)
    R = rng.poisson(rate_R / rate_R.sum(1, keepdims=True) * lib[:, None]).astype(np.float32)
    data = PairData(L=L, R=R, src=src, dst=dst, dist=dist.astype(np.float32),
                    type_prop=np.eye(n_types, dtype=np.float32)[ct], A_L=A_L, A_R=A_R,
                    sample=np.full(N, sample_id))
    return data, {"edge_active": edge_active, "celltype": ct, "type_pairs": type_pairs}


def cosine(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def eval_recovery(out, data, truth, member):
    psi_true = member / member.sum(1, keepdims=True)
    C = cosine(out["psi"], psi_true)
    rows, cols = linear_sum_assignment(-C)
    res = []
    ct = truth["celltype"]
    for t, d in zip(rows, cols):
        act = truth["edge_active"][:, d]
        s_t, r_t = truth["type_pairs"][d]
        in_tp = (ct[data.src] == s_t) & (ct[data.dst] == r_t)
        score = out["pi"][:, t]
        auc_all = roc_auc_score(act, score) if 0 < act.sum() < len(act) else float("nan")
        a_tp = act[in_tp]
        auc_tp = (roc_auc_score(a_tp, score[in_tp]) if 0 < a_tp.sum() < len(a_tp)
                  else float("nan"))
        res.append({"program": int(d), "topic": int(t), "psi_cosine": float(C[t, d]),
                    "n_active_edges": int(act.sum()), "auroc_all_edges": float(auc_all),
                    "auroc_within_type_pair": float(auc_tp)})
    return res


def run_recovery(args, rng):
    A_L, A_R, member = make_lr_db(args.n_l, args.n_r, args.n_programs, 6, 30, rng)
    data, truth = simulate_sample(A_L, A_R, member, set(range(args.n_programs)),
                                  args.n_types, args.grid, 6, rng)
    model, losses = fit(data, seed_mask=member, n_epochs=args.n_epochs, device=args.device)
    out = infer(model, data, args.device)
    return {"programs": eval_recovery(out, data, truth, member),
            "final_loss": losses[-1], "length_scale": out["length_scale"]}


def run_differential(args, rng):
    A_L, A_R, member = make_lr_db(args.n_l, args.n_r, args.n_programs, 6, 30, rng)
    case_only = args.n_programs - 1
    ctrl_active = set(range(args.n_programs - 1))
    ctrl, case, n_act_ctrl, n_act_case = [], [], [], []
    for s in range(args.n_samples):
        d_c, t_c = simulate_sample(A_L, A_R, member, ctrl_active, args.n_types, args.grid,
                                   6, rng, sample_id=s)
        d_k, t_k = simulate_sample(A_L, A_R, member, set(range(args.n_programs)),
                                   args.n_types, args.grid, 6, rng, sample_id=s)
        ctrl.append(d_c)
        case.append(d_k)
        n_act_ctrl.append(t_c["edge_active"].sum(0).tolist())
        n_act_case.append(t_k["edge_active"].sum(0).tolist())
    res = differential(concat_pair_data(ctrl), concat_pair_data(case),
                       seed_mask=member[:case_only], n_new=args.n_new,
                       device=args.device, n_epochs=args.n_epochs)
    psi_true = member / member.sum(1, keepdims=True)
    C = cosine(res["psi_all"], psi_true)
    n_ctrl = res["psi_ctrl"].shape[0]
    best_new = int(n_ctrl + np.argmax(C[n_ctrl:, case_only]))
    return {
        "case_only_program": case_only,
        "n_active_edges_ctrl_per_sample": n_act_ctrl,
        "n_active_edges_case_per_sample": n_act_case,
        "best_new_topic": best_new,
        "best_new_topic_cosine": float(C[best_new, case_only]),
        "ctrl_topic_cosines": [float(C[d, d]) for d in range(n_ctrl)],
        "new_topic_case_usage": res["new_usage"].tolist(),
        "condition_specific_topics": res["condition_specific_topics"],
        "best_new_topic_flagged": best_new in res["condition_specific_topics"],
        "tests": res["tests"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["recovery", "differential"], required=True)
    ap.add_argument("--n_l", type=int, default=40)
    ap.add_argument("--n_r", type=int, default=40)
    ap.add_argument("--n_types", type=int, default=4)
    ap.add_argument("--n_programs", type=int, default=4)
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--n_samples", type=int, default=3)
    ap.add_argument("--n_new", type=int, default=2)
    ap.add_argument("--n_epochs", type=int, default=CANONICAL["n_epochs"])
    ap.add_argument("--sim_seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = args.out_dir / args.mode
    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.sim_seed)
    t0 = time.time()
    res = run_recovery(args, rng) if args.mode == "recovery" else run_differential(args, rng)
    res.update({"mode": args.mode, "git_commit": git_commit(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "args": {k: str(v) for k, v in vars(args).items()},
                "hyperparameters": {k: str(v) for k, v in CANONICAL.items()},
                "runtime_s": round(time.time() - t0, 1)})
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
