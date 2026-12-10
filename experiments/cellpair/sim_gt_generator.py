"""Ground-truth spatial CCC simulator: paired multi-patient NB tissue with planted pathways.

Design (fixed across replicates, DESIGN_SEED): K = 6 cell types, P = 16 pathways with 4-6
ligand-receptor pairs each. Every odd pathway borrows one receptor of the preceding even pathway
(8 shared receptor genes, ~10% of LR genes), so pathway attribution is not trivial. Each pathway
has 1-2 sender types (ligands x LR_TYPE_BOOST) and 1-2 receiver types (receptors boosted); its
planted pair is (first sender, first receiver), never autocrine. 300 background genes with type
markers carry most of the library size.

Replicate (seed): 6 patients, each with a Control and a Case slice of 2,000 cells in a 1 x 1 mm
square (Voronoi type patches + 15% mixing). Patient gene offsets (sd 0.2) are shared by both
slices of a patient; slice offsets sd 0.1; cell depth log-normal sd 0.3; NB size 5. Directed
k = 6 nearest-neighbour edges within each slice.

Planting (Case slices only): a pathway with type pairs PS, effect e and active fraction f.
  contact   active senders = cells of a sender type in PS with an out-edge to the paired receiver
            type, kept with probability f; active receivers = cells of the receiver type with an
            in-edge from an active sender of the paired type, kept with probability f. Ligands of
            the pathway x e in active senders, receptors x e in active receivers.
  territory every Case cell inside a disk covering 25% of the slice (plus spillover cells) is an
            active sender and receiver for the pathway, whatever its type.

Ground truth: y_pw (P,) sign of the planted change; y_srp (K, K, P) sign per planted
(sender type, receiver type, pathway); y_edge (E, P) sign on edges i -> j with i an active sender
and j an active receiver of a planted type pair; y_niche (N,) Case cells inside the territory;
log_effect (P,) natural-log planted effect.

Scenarios
  Pillar 1 (calibration under compositional closure):
    null               no change
    depth_shift        Case library depth x 2.5, no CCC change
    comp_shift         Case abundance of type 0 x 2 (renormalised), no CCC change
    closure_trap       PW04 and PW11 x 8 on all their sender x receiver pairs, f = 1
    planted_2pw_med    PW02 and PW07 x 4 on their planted pair, f = 0.7
    planted_4pw_mixed  PW02 x 4, PW07 x 2.5 up; PW10 x 1/4, PW13 x 1/2.5 down, f = 0.7
  Pillar 2 (communication niches with identical cell-type layout; Case slice = Control layout):
    niche_null             no territory
    niche_pure_comm        PW05 and PW12 x 6 inside the territory
    niche_comm_plus_noise  as pure, depth x 0.3 in all slices, 20% of out-of-territory Case
                           cells activated (spillover, true signalling but outside y_niche)
  Pillar 3 (sparsity; planted_2pw_med truth):
    sparse_03x, sparse_01x  depth x 0.3 / x 0.1 in all slices
    gene_drop_30, gene_drop_50  30% / 50% of LR genes removed panel-wide (seed-specific choice;
                           every pathway keeps >= 1 complete pair and >= 3 seed features)

Usage:
  python experiments/cellpair/sim_gt_generator.py --scenario planted_2pw_med --seed 0 --out /tmp/x
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger("sim_gt_generator")

DESIGN_SEED = 2026
N_PATIENTS = 6
CELLS_PER_SLICE = 2000
SLICE_UM = 1000.0
K_NN = 6
TYPE_NAMES = ["Epi", "Fib", "Endo", "Mac", "Tcell", "Bcell"]
TYPE_PROPS = np.array([0.30, 0.20, 0.12, 0.15, 0.13, 0.10])
N_PATCH_CENTRES = 30
TYPE_MIX = 0.15
N_PATHWAYS = 16
PROGRAM_NAMES = [f"PW{d:02d}" for d in range(N_PATHWAYS)]
N_BG = 300
MARKERS_PER_TYPE = 25
LIB_MEAN = 1500.0
LR_BASE = 0.08
LR_TYPE_BOOST = 12.0
NB_SIZE = 5.0
PATIENT_SD = 0.2
SLICE_SD = 0.1
CELL_DEPTH_SD = 0.3
PATIENT_LIB_SD = 0.2
ACTIVE_FRAC = 0.7
TERRITORY_FRAC = 0.25
SPILLOVER_FRAC = 0.20
GROUP_NAMES = ["control", "case"]

PILLARS = {
    1: ["null", "depth_shift", "comp_shift", "closure_trap", "planted_2pw_med",
        "planted_4pw_mixed"],
    2: ["niche_null", "niche_pure_comm", "niche_comm_plus_noise"],
    3: ["sparse_03x", "sparse_01x", "gene_drop_30", "gene_drop_50"],
}
SCENARIOS = [s for v in PILLARS.values() for s in v]
PILLAR_OF = {s: p for p, v in PILLARS.items() for s in v}

# (pathway, effect, mode, active fraction); mode "planted" = planted pair, "all" = S_d x R_d
_P2_MED = [(2, 4.0, "planted", ACTIVE_FRAC), (7, 4.0, "planted", ACTIVE_FRAC)]
SCENARIO_SPEC = {
    "null": {}, "depth_shift": {"case_depth": 2.5}, "comp_shift": {"case_type0": 2.0},
    "closure_trap": {"plant": [(4, 8.0, "tissue", 1.0), (11, 8.0, "tissue", 1.0)]},
    "planted_2pw_med": {"plant": _P2_MED},
    "planted_4pw_mixed": {"plant": [(2, 4.0, "planted", ACTIVE_FRAC),
                                    (7, 2.5, "planted", ACTIVE_FRAC),
                                    (10, 1 / 4.0, "planted", ACTIVE_FRAC),
                                    (13, 1 / 2.5, "planted", ACTIVE_FRAC)]},
    "niche_null": {"same_layout": True},
    "niche_pure_comm": {"same_layout": True, "territory": [(5, 6.0), (12, 6.0)]},
    "niche_comm_plus_noise": {"same_layout": True, "territory": [(5, 6.0), (12, 6.0)],
                              "depth": 0.3, "spillover": SPILLOVER_FRAC},
    "sparse_03x": {"plant": _P2_MED, "depth": 0.3},
    "sparse_01x": {"plant": _P2_MED, "depth": 0.1},
    "gene_drop_30": {"plant": _P2_MED, "gene_drop": 0.30},
    "gene_drop_50": {"plant": _P2_MED, "gene_drop": 0.50},
}


# ----------------------------------------------------------------------------- design
@dataclass
class Design:
    lig_names: list
    rec_names: list
    lig: np.ndarray            # (n_pairs,) ligand unit of each pair
    rec: np.ndarray            # (n_pairs,) receptor unit of each pair
    programs: list             # per pathway: pair indices
    senders: list              # per pathway: sender type indices (first = planted)
    receivers: list            # per pathway: receiver type indices (first = planted)
    lig_rate: np.ndarray       # (K, n_lig) expected counts per cell at LIB_MEAN
    rec_rate: np.ndarray       # (K, n_rec)
    bg_rate: np.ndarray        # (K, N_BG), rows sum to LIB_MEAN minus the LR mean

    def pathway_ligands(self, d: int) -> np.ndarray:
        return np.unique(self.lig[self.programs[d]])

    def pathway_receptors(self, d: int) -> np.ndarray:
        return np.unique(self.rec[self.programs[d]])

    def own_ligands(self, d: int) -> np.ndarray:
        other = set(int(u) for k in range(N_PATHWAYS) if k != d for u in self.pathway_ligands(k))
        return np.array([u for u in self.pathway_ligands(d) if int(u) not in other], dtype=int)

    def own_receptors(self, d: int) -> np.ndarray:
        other = set(int(u) for k in range(N_PATHWAYS) if k != d for u in self.pathway_receptors(k))
        return np.array([u for u in self.pathway_receptors(d) if int(u) not in other], dtype=int)


def make_design() -> Design:
    rng = np.random.default_rng(DESIGN_SEED)
    K = len(TYPE_NAMES)
    lig_names, rec_names, lig, rec, programs, senders, receivers = [], [], [], [], [], [], []
    own_rec = {}
    for d in range(N_PATHWAYS):
        n_l, n_r = int(rng.integers(2, 4)), int(rng.integers(2, 4))
        li = list(range(len(lig_names), len(lig_names) + n_l))
        ri = list(range(len(rec_names), len(rec_names) + n_r))
        lig_names += [f"LIG{d:02d}{chr(65 + i)}" for i in range(n_l)]
        rec_names += [f"REC{d:02d}{chr(65 + i)}" for i in range(n_r)]
        own_rec[d] = ri
        combos = [(a, b) for a in li for b in ri]
        n_pairs = int(min(len(combos), rng.integers(4, 7)))
        pick = [combos[i] for i in sorted(rng.choice(len(combos), n_pairs, replace=False))]
        if d % 2 == 1:
            pick = pick[:max(3, n_pairs - 1)] + [(li[0], own_rec[d - 1][0])]
        start = len(lig)
        lig += [a for a, _ in pick]
        rec += [b for _, b in pick]
        programs.append(np.arange(start, len(lig)))
        types = rng.permutation(K)
        s_n, r_n = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        senders.append(types[:s_n])
        receivers.append(types[s_n:s_n + r_n])
    lig, rec = np.array(lig), np.array(rec)
    n_l, n_r = len(lig_names), len(rec_names)
    lig_rate = np.tile(LR_BASE * rng.lognormal(0, 0.3, n_l), (K, 1))
    rec_rate = np.tile(LR_BASE * rng.lognormal(0, 0.3, n_r), (K, 1))
    for d in range(N_PATHWAYS):
        own_L = [u for u in np.unique(lig[programs[d]]) if lig_names[u].startswith(f"LIG{d:02d}")]
        own_R = [u for u in np.unique(rec[programs[d]]) if rec_names[u].startswith(f"REC{d:02d}")]
        for s in senders[d]:
            lig_rate[s, own_L] *= LR_TYPE_BOOST * rng.lognormal(0, 0.3, len(own_L))
        for r in receivers[d]:
            rec_rate[r, own_R] *= LR_TYPE_BOOST * rng.lognormal(0, 0.3, len(own_R))
    bg = rng.lognormal(0, 1, (1, N_BG)).repeat(K, 0)
    for k in range(K):
        m = rng.choice(N_BG, MARKERS_PER_TYPE, replace=False)
        bg[k, m] *= rng.lognormal(np.log(6), 0.3, MARKERS_PER_TYPE)
    lr_tot = lig_rate.sum(1) + rec_rate.sum(1)
    bg = bg / bg.sum(1, keepdims=True) * (LIB_MEAN - lr_tot)[:, None]
    return Design(lig_names, rec_names, lig, rec, programs, senders, receivers, lig_rate,
                  rec_rate, bg)


# ----------------------------------------------------------------------------- data object
@dataclass
class SimData:
    scenario: str
    seed: int
    L: np.ndarray              # (N, n_lig) raw counts of retained ligand units
    R: np.ndarray              # (N, n_rec)
    lib: np.ndarray            # (N,) total counts over all genes
    ct: np.ndarray             # (N,) cell type index
    coords: np.ndarray         # (N, 2) micrometres
    unit: np.ndarray           # (N,) patient index
    group: np.ndarray          # (N,) 0 control, 1 case
    slide: np.ndarray          # (N,) slide name
    src: np.ndarray
    dst: np.ndarray
    nl_dst: np.ndarray         # within-slide shuffled receivers (cache decoys)
    nl2_dst: np.ndarray
    lig_names: list
    rec_names: list
    lig: np.ndarray
    rec: np.ndarray
    programs: list
    truth: dict
    params: dict
    type_names: list = field(default_factory=lambda: list(TYPE_NAMES))
    program_names: list = field(default_factory=lambda: list(PROGRAM_NAMES))

    @property
    def n_units(self) -> int:
        return int(self.unit.max()) + 1

    @property
    def unit_mask(self) -> np.ndarray:
        return np.ones(self.n_units, dtype=bool)

    @property
    def n_groups(self) -> int:
        return 2

    @property
    def pillar(self) -> int:
        return PILLAR_OF[self.scenario]

    def feature_names(self) -> list[str]:
        return [f"L:{u}" for u in self.lig_names] + [f"R:{u}" for u in self.rec_names]

    def seeds(self) -> dict:
        """SeedTopic seed dict: ligands and receptors of each pathway's retained pairs."""
        out = {}
        for d, name in enumerate(self.program_names):
            P = self.programs[d]
            feats = [f"L:{self.lig_names[u]}" for u in sorted(set(self.lig[P].tolist()))] + \
                    [f"R:{self.rec_names[u]}" for u in sorted(set(self.rec[P].tolist()))]
            out[name] = {"topic_index": d, "features": feats, "pairs": [int(p) for p in P]}
        return out

    def checksum(self) -> str:
        h = hashlib.md5()
        for a in (self.L, self.R, self.ct, self.src, self.dst, self.truth["y_edge"]):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


# ----------------------------------------------------------------------------- layout
def layout(rng, n: int, props: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = rng.uniform(0, SLICE_UM, (n, 2))
    centres = rng.uniform(0, SLICE_UM, (N_PATCH_CENTRES, 2))
    c_type = rng.choice(len(props), N_PATCH_CENTRES, p=props)
    _, near = cKDTree(centres).query(xy)
    ct = c_type[near]
    mix = rng.random(n) < TYPE_MIX
    ct[mix] = rng.choice(len(props), int(mix.sum()), p=props)
    # match the target proportions exactly by relabelling random cells of over-represented types
    target = np.round(props / props.sum() * n).astype(int)
    target[-1] = n - target[:-1].sum()
    for _ in range(3):
        cnt = np.bincount(ct, minlength=len(props))
        over = np.flatnonzero(cnt > target)
        under = np.flatnonzero(cnt < target)
        if not len(under):
            break
        pool = np.concatenate([rng.choice(np.flatnonzero(ct == k), cnt[k] - target[k],
                                          replace=False) for k in over])
        rng.shuffle(pool)
        a = 0
        for k in under:
            ct[pool[a:a + target[k] - cnt[k]]] = k
            a += target[k] - cnt[k]
    return xy, ct


def knn_edges(xy: np.ndarray, k: int = K_NN) -> tuple[np.ndarray, np.ndarray]:
    _, nb = cKDTree(xy).query(xy, k + 1)
    src = np.repeat(np.arange(len(xy)), k)
    return src, nb[:, 1:].ravel()


def nb_sample(rng, mu: np.ndarray) -> np.ndarray:
    mu = np.maximum(mu, 1e-12)
    return rng.negative_binomial(NB_SIZE, NB_SIZE / (NB_SIZE + mu)).astype(np.int32)


# ----------------------------------------------------------------------------- planting
def plant_contact(rng, ct, src, dst, case_cell, pairs, frac):
    """Active sender / receiver masks for a pathway on type pairs `pairs` (Case cells only)."""
    n = len(ct)
    act_s = np.zeros(n, bool)
    act_r = np.zeros(n, bool)
    for s, r in pairs:
        e = (ct[src] == s) & (ct[dst] == r) & case_cell[src]
        cand_s = np.zeros(n, bool)
        cand_s[src[e]] = True
        a_s = cand_s & (rng.random(n) < frac)
        e2 = e & a_s[src]
        cand_r = np.zeros(n, bool)
        cand_r[dst[e2]] = True
        a_r = cand_r & (rng.random(n) < frac)
        act_s |= a_s
        act_r |= a_r
    return act_s, act_r


def territory_mask(rng, xy: np.ndarray) -> np.ndarray:
    rad = np.sqrt(TERRITORY_FRAC * SLICE_UM ** 2 / np.pi)
    c = rng.uniform(rad, SLICE_UM - rad, 2)
    return np.linalg.norm(xy - c, axis=1) <= rad


def gene_drop(rng, design: Design, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Panel-wide removal of `frac` of LR genes; every pathway keeps >= 1 complete pair and
    >= 3 seed features (>= 1 ligand, >= 1 receptor). Returns kept ligand / receptor masks."""
    n_l, n_r = len(design.lig_names), len(design.rec_names)
    keep_l, keep_r = np.ones(n_l, bool), np.ones(n_r, bool)
    target = int(round(frac * (n_l + n_r)))
    order = rng.permutation(n_l + n_r)
    dropped = 0

    def ok():
        for P in design.programs:
            full = keep_l[design.lig[P]] & keep_r[design.rec[P]]
            if not full.any():
                return False
            P2 = P[full]
            if len(np.unique(design.lig[P2])) + len(np.unique(design.rec[P2])) < 3:
                return False
        return True

    for g in order:
        if dropped >= target:
            break
        m = keep_l if g < n_l else keep_r
        i = g if g < n_l else g - n_l
        m[i] = False
        if ok():
            dropped += 1
        else:
            m[i] = True
    return keep_l, keep_r


# ----------------------------------------------------------------------------- simulate
def simulate(scenario: str, seed: int, n_patients: int = N_PATIENTS,
             cells_per_slice: int = CELLS_PER_SLICE) -> SimData:
    if scenario not in SCENARIO_SPEC:
        raise ValueError(f"unknown scenario {scenario}")
    spec = SCENARIO_SPEC[scenario]
    design = make_design()
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    K, D = len(TYPE_NAMES), N_PATHWAYS
    n_l, n_r = len(design.lig_names), len(design.rec_names)

    xy_l, ct_l, unit_l, group_l, slide_l, src_l, dst_l, nl_l, nl2_l = ([] for _ in range(9))
    off = 0
    for u in range(n_patients):
        props_u = TYPE_PROPS * rng.lognormal(0, 0.1, K)
        props_u /= props_u.sum()
        base = layout(rng, cells_per_slice, props_u)
        for g in (0, 1):
            if spec.get("same_layout") and g == 1:
                xy, ct = base[0].copy(), base[1].copy()
            elif g == 0:
                xy, ct = base
            else:
                p = props_u.copy()
                if "case_type0" in spec:
                    p[0] *= spec["case_type0"]
                    p /= p.sum()
                xy, ct = layout(rng, cells_per_slice, p)
            s, d = knn_edges(xy)
            n = len(xy)
            xy_l.append(xy); ct_l.append(ct)
            unit_l.append(np.full(n, u)); group_l.append(np.full(n, g))
            slide_l.append(np.full(n, f"P{u}_{GROUP_NAMES[g]}", dtype=object))
            src_l.append(s + off); dst_l.append(d + off)
            nl_l.append(rng.permutation(d) + off); nl2_l.append(rng.permutation(d) + off)
            off += n
    xy = np.concatenate(xy_l); ct = np.concatenate(ct_l)
    unit = np.concatenate(unit_l); group = np.concatenate(group_l)
    slide = np.concatenate(slide_l).astype(str)
    src, dst = np.concatenate(src_l), np.concatenate(dst_l)
    nl_dst, nl2_dst = np.concatenate(nl_l), np.concatenate(nl2_l)
    N, E = len(ct), len(src)
    case = group == 1

    # planting: per-cell multipliers on ligand / receptor units, exact truth
    mult_l = np.ones((N, n_l)); mult_r = np.ones((N, n_r))
    y_pw = np.zeros(D, np.int8); y_srp = np.zeros((K, K, D), np.int8)
    y_edge = np.zeros((E, D), np.int8); log_eff = np.zeros(D)
    y_niche = np.zeros(N, bool)
    act_send = np.zeros((N, D), bool); act_recv = np.zeros((N, D), bool)
    for d, eff, mode, frac in spec.get("plant", []):
        sign = 1 if eff > 1 else -1
        if mode == "tissue":
            a_s, a_r = case.copy(), case.copy()
            mult_l[np.ix_(a_s, design.own_ligands(d))] *= eff
            mult_r[np.ix_(a_r, design.own_receptors(d))] *= eff
            y_srp[:, :, d] = sign
            y_pw[d] = sign; log_eff[d] = np.log(eff)
            y_edge[case[src] & case[dst], d] = sign
            act_send[:, d] |= a_s; act_recv[:, d] |= a_r
            continue
        pairs = [(design.senders[d][0], design.receivers[d][0])] if mode == "planted" else \
            [(s, r) for s in design.senders[d] for r in design.receivers[d] if s != r]
        a_s, a_r = plant_contact(rng, ct, src, dst, case, pairs, frac)
        mult_l[np.ix_(a_s, design.pathway_ligands(d))] *= eff
        mult_r[np.ix_(a_r, design.pathway_receptors(d))] *= eff
        pm = np.zeros((K, K), bool)
        for s, r in pairs:
            pm[s, r] = True
            y_srp[s, r, d] = sign
        y_pw[d] = sign; log_eff[d] = np.log(eff)
        y_edge[a_s[src] & a_r[dst] & pm[ct[src], ct[dst]], d] = sign
        act_send[:, d] |= a_s; act_recv[:, d] |= a_r
    if "territory" in spec:
        terr = np.zeros(N, bool)
        for u in range(n_patients):
            m = (unit == u) & case
            terr[m] = territory_mask(rng, xy[m])
        y_niche = terr.copy()
        active = terr.copy()
        if spec.get("spillover"):
            out = case & ~terr
            active |= out & (rng.random(N) < spec["spillover"])
        for d, eff in spec["territory"]:
            mult_l[np.ix_(active, design.pathway_ligands(d))] *= eff
            mult_r[np.ix_(active, design.pathway_receptors(d))] *= eff
            y_pw[d] = 1; log_eff[d] = np.log(eff); y_srp[:, :, d] = 1
            y_edge[active[src] & active[dst], d] = 1
            act_send[:, d] |= active; act_recv[:, d] |= active

    # expression
    p_off_l = rng.normal(0, PATIENT_SD, (n_patients, n_l))
    p_off_r = rng.normal(0, PATIENT_SD, (n_patients, n_r))
    p_off_b = rng.normal(0, PATIENT_SD, (n_patients, N_BG))
    slide_ids = unit * 2 + group
    s_off_l = rng.normal(0, SLICE_SD, (2 * n_patients, n_l))
    s_off_r = rng.normal(0, SLICE_SD, (2 * n_patients, n_r))
    s_off_b = rng.normal(0, SLICE_SD, (2 * n_patients, N_BG))
    depth = rng.lognormal(0, PATIENT_LIB_SD, n_patients)[unit] * \
        rng.lognormal(0, CELL_DEPTH_SD, N) * spec.get("depth", 1.0)
    if "case_depth" in spec:
        depth = depth * np.where(case, spec["case_depth"], 1.0)
    sf = depth[:, None]
    L = nb_sample(rng, sf * design.lig_rate[ct] * np.exp(p_off_l[unit] + s_off_l[slide_ids]) * mult_l)
    R = nb_sample(rng, sf * design.rec_rate[ct] * np.exp(p_off_r[unit] + s_off_r[slide_ids]) * mult_r)
    bg_tot = nb_sample(rng, sf * design.bg_rate[ct] * np.exp(p_off_b[unit] + s_off_b[slide_ids])).sum(1)
    lib = (bg_tot + L.sum(1) + R.sum(1)).astype(np.float64)

    lig, rec, programs = design.lig.copy(), design.rec.copy(), [p.copy() for p in design.programs]
    lig_names, rec_names = list(design.lig_names), list(design.rec_names)
    dropped = []
    if "gene_drop" in spec:
        keep_l, keep_r = gene_drop(rng, design, spec["gene_drop"])
        dropped = [lig_names[i] for i in np.flatnonzero(~keep_l)] + \
                  [rec_names[i] for i in np.flatnonzero(~keep_r)]
        new_l = np.cumsum(keep_l) - 1
        new_r = np.cumsum(keep_r) - 1
        keep_pair = keep_l[lig] & keep_r[rec]
        new_p = np.cumsum(keep_pair) - 1
        programs = [new_p[P[keep_pair[P]]] for P in programs]
        lig, rec = new_l[lig[keep_pair]], new_r[rec[keep_pair]]
        L, R = L[:, keep_l], R[:, keep_r]
        lig_names = [n for n, k in zip(lig_names, keep_l) if k]
        rec_names = [n for n, k in zip(rec_names, keep_r) if k]

    truth = {"y_pw": y_pw, "y_srp": y_srp, "y_edge": y_edge, "y_niche": y_niche,
             "log_effect": log_eff, "act_send": act_send, "act_recv": act_recv}
    params = {"scenario": scenario, "seed": seed, "pillar": PILLAR_OF[scenario],
              "spec": json.loads(json.dumps(spec, default=str)),
              "n_patients": n_patients, "cells_per_slice": cells_per_slice, "K_NN": K_NN,
              "DESIGN_SEED": DESIGN_SEED, "LIB_MEAN": LIB_MEAN, "LR_BASE": LR_BASE,
              "LR_TYPE_BOOST": LR_TYPE_BOOST, "NB_SIZE": NB_SIZE, "PATIENT_SD": PATIENT_SD,
              "SLICE_SD": SLICE_SD, "CELL_DEPTH_SD": CELL_DEPTH_SD, "N_BG": N_BG,
              "TYPE_MIX": TYPE_MIX, "ACTIVE_FRAC": ACTIVE_FRAC,
              "TERRITORY_FRAC": TERRITORY_FRAC, "dropped_genes": dropped,
              "senders": [s.tolist() for s in design.senders],
              "receivers": [r.tolist() for r in design.receivers]}
    return SimData(scenario, seed, L, R, lib, ct, xy, unit, group, slide, src, dst, nl_dst,
                   nl2_dst, lig_names, rec_names, lig, rec, programs, truth, params)


# ----------------------------------------------------------------------------- io
def save(sim: SimData, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "sim.npz", L=sim.L, R=sim.R, lib=sim.lib, ct=sim.ct, coords=sim.coords,
        unit=sim.unit, group=sim.group, slide=sim.slide, src=sim.src, dst=sim.dst,
        lig=sim.lig, rec=sim.rec, lig_names=np.array(sim.lig_names),
        rec_names=np.array(sim.rec_names),
        program_ptr=np.cumsum([0] + [len(p) for p in sim.programs]),
        program_pairs=np.concatenate(sim.programs), **sim.truth)
    (out_dir / "sim_params.json").write_text(json.dumps(
        {**sim.params, "checksum": sim.checksum(), "n_cells": int(len(sim.ct)),
         "n_edges": int(len(sim.src)), "n_lig": len(sim.lig_names),
         "n_rec": len(sim.rec_names), "n_pairs": int(len(sim.lig)),
         "type_names": sim.type_names, "program_names": sim.program_names}, indent=1))
    return out_dir / "sim.npz"


def export_cache(sim: SimData, root: Path, run_name: str) -> Path:
    """Write the tool-neutral bench_ccc cache (cells.h5ad, lr.csv, edges.npz, meta.json)."""
    import bench_ccc_export as bce

    c = bce.build(sim, sim.coords, sim.slide, sim.type_names, sim.program_names,
                  sim.lig_names, sim.rec_names)
    meta = {"run": run_name, "kind": "sim_gt", "scenario": sim.scenario, "seed": sim.seed,
            "type_names": sim.type_names, "program_names": sim.program_names,
            "n_units": sim.n_units, "n_groups": sim.n_groups, "group_names": GROUP_NAMES,
            "sim_checksum": sim.checksum()}
    out = root / run_name
    bce.write(out, c, meta)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sim = simulate(args.scenario, args.seed)
    p = save(sim, args.out)
    logger.info("wrote %s: %d cells, %d edges, %d pairs, checksum %s", p, len(sim.ct),
                len(sim.src), len(sim.lig), sim.checksum())


if __name__ == "__main__":
    main()
