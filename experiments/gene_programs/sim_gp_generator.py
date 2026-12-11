#!/usr/bin/env python3
"""Multi-patient spatial overlapping Gene-Program (GP) Negative-Binomial ground-truth simulator.

Generates deterministic paired multi-patient spatial transcriptomics tissues with exact known
continuous spot-level gene-program usage (theta_true [N, P]), true gene-program memberships
(beta_true [P, G]), held-out seed masks (for testing learned beta recovery), optional unseeded
de novo programs, and paired Case-vs-Control differential GP ground truth.

Scenarios:
  1. gp_overlap_clean   - 12 overlapping spatial GPs at 1x depth (smooth gradients + niches)
  2. gp_sparse_02x      - Same overlapping spatial GPs at 0.2x Visium HD / Xenium sparsity
  3. gp_seed_drop_50    - 50% of each program's genes held out from input seeds (tests beta recovery)
  4. gp_diff_case_ctrl  - Paired Case vs Control differential GPs (3 up, 1 down, 8 null)
  5. gp_null            - Strict null (Case == Control, 0 differential GPs)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SCENARIOS = (
    "gp_overlap_clean",
    "gp_sparse_02x",
    "gp_seed_drop_50",
    "gp_diff_case_ctrl",
    "gp_null",
)

CELL_TYPES = ["Epi", "Fib", "Endo", "Mac", "Tcell", "Bcell"]
CELL_PROPS = np.array([0.30, 0.20, 0.12, 0.15, 0.13, 0.10], dtype=np.float64)

N_PATIENTS_DEFAULT = 6
CELLS_PER_SLICE_DEFAULT = 2000
N_PROGRAMS = 12
GENES_PER_PROGRAM = 20
N_BG_GENES = 300
NB_SIZE = 5.0
TISSUE_UM = 1000.0
N_VORONOI = 30
MIX_FRAC = 0.15
K_NEIGHBORS = 6


@dataclass
class GPSimData:
    scenario: str
    seed: int
    X: np.ndarray                 # [N, G] int32 raw NB counts
    gene_names: list[str]
    coords: np.ndarray            # [N, 2] float64 spatial coordinates (um)
    ct: np.ndarray                # [N] int64 cell-type index
    type_names: list[str]
    unit: np.ndarray              # [N] int64 patient index 0..U-1
    group: np.ndarray             # [N] int64 0=Control, 1=Case
    slide: np.ndarray             # [N] str slice ID
    program_names: list[str]
    seeds_dict: dict[str, dict]   # input seeds (may have 50% held out or 2 unseeded)
    n_unseeded: int
    theta_true: np.ndarray        # [N, P] float32 true continuous GP usage (simplex)
    beta_true: np.ndarray         # [P, G] bool true GP gene membership
    seed_mask: np.ndarray         # [P, G] bool genes provided as input seeds
    heldout_mask: np.ndarray      # [P, G] bool true GP genes withheld from seeds
    y_diff: np.ndarray            # [P] int8 (-1, 0, +1) true Case-vs-Control differential GP sign
    params: dict

    def checksum(self) -> str:
        h = hashlib.md5()
        h.update(self.X.tobytes())
        h.update(self.coords.tobytes())
        h.update(self.theta_true.tobytes())
        h.update(self.beta_true.tobytes())
        return h.hexdigest()


def _build_gene_universe() -> tuple[list[str], np.ndarray]:
    """Build 12 GPs x 20 genes with 20% cross-program overlap (4 shared genes/GP) + 300 bg genes."""
    n_unique = GENES_PER_PROGRAM - 4
    n_gp_genes = N_PROGRAMS * n_unique
    gp_names = [f"GP_G{i:03d}" for i in range(n_gp_genes)]
    bg_names = [f"BG_G{i:03d}" for i in range(N_BG_GENES)]
    gene_names = gp_names + bg_names
    G = len(gene_names)

    beta_true = np.zeros((N_PROGRAMS, G), dtype=bool)
    for p in range(N_PROGRAMS):
        start = p * n_unique
        beta_true[p, start : start + n_unique] = True
        # 2 genes shared with +1 neighbor and 2 genes shared with +2 neighbor (20% overlap)
        nxt1 = ((p + 1) % N_PROGRAMS) * n_unique
        nxt2 = ((p + 2) % N_PROGRAMS) * n_unique
        beta_true[p, nxt1 : nxt1 + 2] = True
        beta_true[p, nxt2 + 2 : nxt2 + 4] = True
    return gene_names, beta_true


def _sample_voronoi_slice(rng: np.random.Generator, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    coords = rng.uniform(0.0, TISSUE_UM, size=(n_cells, 2))
    centers = rng.uniform(0.0, TISSUE_UM, size=(N_VORONOI, 2))
    center_ct = rng.choice(len(CELL_TYPES), size=N_VORONOI, p=CELL_PROPS)
    _, nn = cKDTree(centers).query(coords, k=1)
    ct = center_ct[nn].copy()
    mix = rng.random(n_cells) < MIX_FRAC
    ct[mix] = rng.choice(len(CELL_TYPES), size=int(mix.sum()), p=CELL_PROPS)
    return coords, ct.astype(np.int64)


def _spatial_gp_usage(
    rng: np.random.Generator,
    coords: np.ndarray,
    ct: np.ndarray,
    is_case: bool,
    scenario: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth, spatially structured, overlapping GP activities [n_cells, P]."""
    n = len(coords)
    P = N_PROGRAMS
    xy = coords / TISSUE_UM
    act = np.full((n, P), 0.15, dtype=np.float64)

    # 1. Broad spatial gradients (GP00-GP03)
    act[:, 0] += 1.8 * np.clip(1.0 - xy[:, 0], 0.0, 1.0) ** 1.5
    act[:, 1] += 1.8 * np.clip(xy[:, 1], 0.0, 1.0) ** 1.5
    r_center = np.linalg.norm(xy - np.array([0.5, 0.5]), axis=1)
    act[:, 2] += 2.0 * np.exp(-((r_center / 0.30) ** 2))
    act[:, 3] += 1.6 * np.clip((xy[:, 0] + xy[:, 1]) / 2.0, 0.0, 1.0) ** 1.5

    # 2. Localized circular spatial niches (GP04-GP07)
    for p in range(4, 8):
        c = rng.uniform(0.18, 0.82, size=2)
        dist = np.linalg.norm(xy - c[None, :], axis=1)
        act[:, p] += 2.8 * np.exp(-((dist / 0.22) ** 2))

    # 3. Lineage-coupled state programs (GP08-GP11)
    lineage_map = {8: 0, 9: 1, 10: 3, 11: 4}
    for p, target_ct in lineage_map.items():
        c = rng.uniform(0.20, 0.80, size=2)
        dist = np.linalg.norm(xy - c[None, :], axis=1)
        in_region = np.exp(-((dist / 0.35) ** 2))
        act[:, p] += np.where(ct == target_ct, 2.4 * (0.4 + 0.6 * in_region), 0.10)

    y_diff = np.zeros(P, dtype=np.int8)
    if scenario == "gp_diff_case_ctrl":
        # Balanced 2-up / 2-down differential GPs (8 null) to avoid asymmetric simplex drift
        y_diff[2] = 1
        y_diff[5] = 1
        y_diff[9] = -1
        y_diff[11] = -1
        if is_case:
            act[:, 2] *= 2.8
            act[:, 5] *= 2.8
            act[:, 9] *= 0.35
            act[:, 11] *= 0.35

    act *= np.exp(rng.normal(0.0, 0.20, size=act.shape))
    theta = act / act.sum(axis=1, keepdims=True)
    return theta.astype(np.float32), y_diff


def simulate(
    scenario: str,
    seed: int = 0,
    n_patients: int = N_PATIENTS_DEFAULT,
    cells_per_slice: int = CELLS_PER_SLICE_DEFAULT,
) -> GPSimData:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")

    rng = np.random.default_rng(10000 * SCENARIOS.index(scenario) + seed + 17)
    gene_names, beta_true = _build_gene_universe()
    G = len(gene_names)
    P = N_PROGRAMS
    S = len(CELL_TYPES)
    n_gp_genes = G - N_BG_GENES
    program_names = [f"GP{p:02d}" for p in range(P)]

    # Heterogeneous gene-specific baselines and lifts + sublinear saturation (non-circular vs linear topic models)
    gene_base_scale = rng.lognormal(mean=0.0, sigma=0.45, size=(1, G))
    base_bg = np.full((S, G), 0.08, dtype=np.float64) * gene_base_scale
    markers_per_ct = N_BG_GENES // S
    for s_i in range(S):
        g0 = n_gp_genes + s_i * markers_per_ct
        base_bg[s_i, g0 : g0 + markers_per_ct] = 0.65 * gene_base_scale[0, g0 : g0 + markers_per_ct]
    base_bg[:, :n_gp_genes] = 0.03 * gene_base_scale[:, :n_gp_genes]

    gene_lift_scale = rng.lognormal(mean=np.log(2.20), sigma=0.35, size=(P, G))
    gp_lift = beta_true.astype(np.float64) * gene_lift_scale
    depth_scale = 0.20 if scenario == "gp_sparse_02x" else 1.00
    pat_eff = rng.normal(0.0, 0.20, size=(n_patients, G))

    Xs, coords_l, ct_l, unit_l, grp_l, slide_l, theta_l = [], [], [], [], [], [], []
    y_diff = np.zeros(P, dtype=np.int8)

    for u in range(n_patients):
        for g in (0, 1):
            coords_s, ct_s = _sample_voronoi_slice(rng, cells_per_slice)
            theta_s, y_diff = _spatial_gp_usage(rng, coords_s, ct_s, bool(g == 1), scenario)
            slice_eff = rng.normal(0.0, 0.10, size=(1, G))
            cell_depth = depth_scale * np.exp(rng.normal(0.0, 0.25, size=(cells_per_slice, 1)))

            lin_signal = theta_s.astype(np.float64) @ gp_lift
            # Mild sublinear saturation (Michaelis-Menten / Hill-like) so expression is not purely linear in theta
            gp_signal = lin_signal / (1.0 + 0.15 * lin_signal)
            rate = base_bg[ct_s] + gp_signal
            mu = np.clip(cell_depth * rate * np.exp(pat_eff[u : u + 1] + slice_eff), 1e-6, 1e4)
            gamma_rate = rng.gamma(shape=NB_SIZE, scale=mu / NB_SIZE)
            X_s = rng.poisson(gamma_rate).astype(np.int32)

            Xs.append(X_s)
            coords_l.append(coords_s)
            ct_l.append(ct_s)
            unit_l.append(np.full(cells_per_slice, u, dtype=np.int64))
            grp_l.append(np.full(cells_per_slice, g, dtype=np.int64))
            slide_l.append(np.full(cells_per_slice, f"P{u}_{'Case' if g else 'Ctrl'}", dtype=object))
            theta_l.append(theta_s)

    X = np.vstack(Xs)
    coords = np.vstack(coords_l)
    ct = np.concatenate(ct_l)
    unit = np.concatenate(unit_l)
    group = np.concatenate(grp_l)
    slide = np.concatenate(slide_l).astype(str)
    theta_true = np.vstack(theta_l)

    seed_mask = beta_true.copy()
    n_unseeded = 0
    if scenario == "gp_seed_drop_50":
        seed_mask = np.zeros_like(beta_true)
        for p in range(P):
            g_idx = np.flatnonzero(beta_true[p])
            keep = rng.choice(g_idx, size=len(g_idx) // 2, replace=False)
            seed_mask[p, keep] = True
    elif scenario == "gp_denovo_unseeded":
        seed_mask[10:, :] = False
        n_unseeded = 2

    heldout_mask = beta_true & (~seed_mask)
    seeds_dict: dict[str, dict] = {}
    for p in range(P - n_unseeded):
        genes_p = [gene_names[j] for j in np.flatnonzero(seed_mask[p])]
        assert len(genes_p) >= 3, f"Program {program_names[p]} has <3 seed genes"
        seeds_dict[program_names[p]] = {"topic_index": p, "genes": genes_p}

    params = {
        "scenario": scenario,
        "seed": seed,
        "n_patients": n_patients,
        "cells_per_slice": cells_per_slice,
        "n_programs": P,
        "n_unseeded": n_unseeded,
        "genes_per_program": GENES_PER_PROGRAM,
        "n_bg_genes": N_BG_GENES,
        "depth_scale": depth_scale,
        "nb_size": NB_SIZE,
    }
    return GPSimData(
        scenario=scenario,
        seed=seed,
        X=X,
        gene_names=gene_names,
        coords=coords,
        ct=ct,
        type_names=list(CELL_TYPES),
        unit=unit,
        group=group,
        slide=slide,
        program_names=program_names,
        seeds_dict=seeds_dict,
        n_unseeded=n_unseeded,
        theta_true=theta_true,
        beta_true=beta_true,
        seed_mask=seed_mask,
        heldout_mask=heldout_mask,
        y_diff=y_diff,
        params=params,
    )


def save(sim: GPSimData, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "sim_gp.npz",
        X=sim.X,
        gene_names=np.asarray(sim.gene_names, dtype=str),
        coords=sim.coords,
        ct=sim.ct,
        type_names=np.asarray(sim.type_names, dtype=str),
        unit=sim.unit,
        group=sim.group,
        slide=sim.slide,
        program_names=np.asarray(sim.program_names, dtype=str),
        theta_true=sim.theta_true,
        beta_true=sim.beta_true,
        seed_mask=sim.seed_mask,
        heldout_mask=sim.heldout_mask,
        y_diff=sim.y_diff,
        n_unseeded=np.array([sim.n_unseeded], dtype=np.int64),
    )
    (out_dir / "seeds.json").write_text(json.dumps(sim.seeds_dict, indent=2))
    (out_dir / "sim_params.json").write_text(json.dumps({**sim.params, "checksum": sim.checksum()}, indent=2))
    return out_dir / "sim_gp.npz"


def load(out_dir: Path) -> GPSimData:
    z = np.load(out_dir / "sim_gp.npz", allow_pickle=False)
    seeds_dict = json.loads((out_dir / "seeds.json").read_text())
    params = json.loads((out_dir / "sim_params.json").read_text())
    return GPSimData(
        scenario=params["scenario"],
        seed=int(params["seed"]),
        X=z["X"],
        gene_names=[str(x) for x in z["gene_names"]],
        coords=z["coords"],
        ct=z["ct"],
        type_names=[str(x) for x in z["type_names"]],
        unit=z["unit"],
        group=z["group"],
        slide=z["slide"].astype(str),
        program_names=[str(x) for x in z["program_names"]],
        seeds_dict=seeds_dict,
        n_unseeded=int(z["n_unseeded"][0]),
        theta_true=z["theta_true"],
        beta_true=z["beta_true"],
        seed_mask=z["seed_mask"],
        heldout_mask=z["heldout_mask"],
        y_diff=z["y_diff"],
        params=params,
    )
