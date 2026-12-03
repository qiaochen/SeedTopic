"""Plumbing check of comm_niche_study step B in the harmonics environment (no pytest there).
Synthetic patients (35, the study's split): uniform cells, 3 types, 6-NN edges, 2 programs.
In disease patients the edges sent from a central disc carry program 1 at 10x; controls have no
disc effect. Expected: every cell labelled, at least one CSN, and test-patient CSN cells mostly
inside the disc. Also: a failing condition-specific step gives basic niches only.
  micromamba run -n harmonics python experiments/cellpair/tests_ext/check_comm_niche_harmonics.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import comm_niche_study as cns  # noqa: E402
import niche_contact_harmonics as nch  # noqa: E402


def synthetic(seed=0, n=1500, zones=True):
    """zones: left half mostly types 0/1, right half mostly 1/2 (basic structure); otherwise
    uniform types (homogeneous controls)."""
    rng = np.random.default_rng(seed)
    U = cns.N_CASE + cns.N_CTRL
    coords, ct, unit, src, dst, disc = [], [], [], [], [], []
    for u in range(U):
        xy = rng.uniform(0, 1000, (n, 2))
        _, nb = cKDTree(xy).query(xy, k=7)
        coords.append(xy)
        if zones:
            left = xy[:, 0] < 500
            t = np.where(left, rng.choice(3, n, p=[0.6, 0.35, 0.05]),
                         rng.choice(3, n, p=[0.05, 0.35, 0.6]))
        else:
            t = rng.integers(0, 3, n)
        ct.append(t)
        unit.append(np.full(n, u))
        src.append(np.repeat(np.arange(n), 6) + u * n)
        dst.append(nb[:, 1:].ravel() + u * n)
        disc.append(np.linalg.norm(xy - 500, axis=1) < 200)
    coords, ct, unit = np.vstack(coords), np.concatenate(ct), np.concatenate(unit)
    src, dst, disc = np.concatenate(src), np.concatenate(dst), np.concatenate(disc)
    w = rng.gamma(5.0, 0.2, (len(src), 2))
    hit = disc[src] & (unit[src] < cns.N_CASE)
    w[hit, 1] *= 10
    return coords, ct, unit, src, dst, disc, w


def main():
    coords, ct, unit, src, dst, disc, w = synthetic()
    P = cns.comm_profiles(src, dst, ct, w, len(ct), 3)
    assert P.shape == (len(ct), 12) and np.allclose(np.asarray(P.sum(1)).ravel(), 1)
    res = cns.harmonics_niches(P, coords, unit, nch.HARMONICS)
    names, diag = res["names"], res["diag"]
    print("diagnostics:", diag)
    assert diag["status"] == "ok" and diag["csns"], "no CSN found"
    assert (names != "").all() and set(names) <= set(diag["niches"])
    role = cns.roles(unit)
    assert not np.isin(names[role == 0], diag["csns"]).any(), "control cells in a CSN"
    for r in ("discovery", "test"):
        m = role == cns.ROLE[r]
        rec = cns.recovery(disc[m], np.isin(names[m], diag["csns"]))
        print(r, rec)
        assert rec["precision"] > 0.7 and rec["recall"] > 0.5, f"{r}: CSN does not match the disc"

    from Harmonics.model import Harmonics_Model

    def fail(self, *a, **k):
        raise ValueError("forced")

    orig = Harmonics_Model.initialize_clusters_cond
    Harmonics_Model.initialize_clusters_cond = fail
    try:
        res2 = cns.harmonics_niches(P, coords, unit, nch.HARMONICS)
    finally:
        Harmonics_Model.initialize_clusters_cond = orig
    d2 = res2["diag"]
    assert d2["status"] == "no_csn_step_failed" and d2["csns"] == []
    assert all(n.startswith("B") for n in res2["names"][cns.roles(unit) == cns.ROLE["test"]])

    coords, ct, unit, src, dst, disc, w = synthetic(zones=False)
    P = cns.comm_profiles(src, dst, ct, w, len(ct), 3)
    res3 = cns.harmonics_niches(P, coords, unit, nch.HARMONICS)
    d3 = res3["diag"]
    print("homogeneous controls:", d3)
    assert (res3["names"] != "").all() and set(res3["names"]) <= set(d3["niches"])
    print("check_comm_niche_harmonics: OK")


if __name__ == "__main__":
    main()
