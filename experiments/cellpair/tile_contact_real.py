"""Pre-registered stage 2 of tile_contact_study.py: checkerboard locate-then-test on xenium_pf.

WHY
  tile_contact_study stage 1 (35 runs, seeds 40-44, git 4bec90f, results_tile_contact/summary):
  seedtopic passed V1 and V2 (contact_16 true cell called in 5/5 seeds, no trap scenario with
  more than 1 of 5 seeds with a false call, contact mean FDP <= 0.09); model_free failed V2.
  Only seedtopic is run here (the study's rule: real data only for an estimator that passes).

DATA
  results_ccc/edges/xenium_pf (build_edges_ccc.py): 1,110,995 cells, 45 slides, 26 Disease
  patients (35 slides) and 9 Control patients (10 slides), 47 cell types, 8 pathway programs
  (seeds_F1.json), 6-nearest-neighbour real edges, null_local (stored) and a second null_local
  draw (run_directions_real.Data.contrast_dst("real")), both within the receiver's slide, type
  and spatial block. condition_study.real_data loads all of it unchanged (units = patient).

WHAT DIFFERS FROM STAGE 1 (and why it is the same procedure)
  Each simulated patient was one slide. Here 9 patients have 2-3 slides whose coordinates
  overlap, so tiling and neighbour searches must stay within a slide:
    - tiles per slide = the blocks of build_edges_ccc.spatial_blocks (side BLOCK_FACTOR x the
      slide's median real-edge distance, origin at the slide's minimum coordinate), colour =
      (ix + iy) mod 2. Asserted: every block has one colour; every null_local and second-draw
      receiver has the colour of its real receiver.
    - tile_contact_study.locate_test, unchanged, with the SLIDE as its unit: Delta per slide.
    - Delta per patient = mean of its slides' Delta (slides with a value, equally weighted).
  Scores: tile_contact_study's seedtopic estimator unchanged (split_contact_study.half_scores on
  all counts: canonical SeedTopic, <= MAX_TRAIN_DOCS real edge documents, early stopping by the
  size rule). Setting unchanged: locate on the real score, K_NEIGH 100, FRAC 0.05, MIN_EDGES 50,
  MIN_SIDE 25, EPS_FRAC 0.01.

QUESTIONS (BH per question and component over tested cells; call at q < 0.05)
  H    (primary) within-slide heterogeneity of the touching vs look-alike contrast in Disease
       patients: one-sample t of Delta over the 26 Disease patients; tested if >= MIN_UNITS 6.
  DvC  (secondary) stronger in Disease than Control: Welch t, 26 Disease vs 9 Control; tested if
       >= MIN_UNITS in each group.
  C_nc (negative control, second look-alike draw vs null_local, same steps).
  Interpretation rule, fixed before the run: the H calls are reported as findings only if the
  negative control makes <= 2 H calls (the largest number in any stage-1 seedtopic run);
  otherwise the run is reported as "negative control failed" and no H call is interpreted.
  No other filtering, no re-runs with other settings.
  Plumbing smoke (120 epochs, separate root, job 5973520, git 06af92b): tile checks passed,
  84.4% of edges usable, 27 min, 25 GB; its calls are not results.

REVISION LOG
  2026-12-04 run complete (job 5974290, git f4be739; first submission 5974109 stopped
    in the sbatch before any fitting: relative snapshot path). SeedTopic fit 254 of 800 epochs
    (early stop). H: 1888 tests, 0 calls (smallest q 0.37: Monocytes/MDMs -> SMCs/Pericytes
    MHC-II, t -6.45 over 8 patients). DvC: 509 tests, 0 calls. C_nc: 0 H, 0 DvC calls
    (negative control passed). No within-slide contact hotspot is detected in xenium_pf at the
    validated sensitivity (stage 1: contact_16, mean true-cell Delta 0.016-0.022, called 5/5).

Outputs: results_tile_contact_real/xenium_pf/{tests.csv.gz, calls.csv, slide_delta.csv.gz,
         summary.json, run.log}

Usage:
  python experiments/cellpair/tile_contact_real.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import condition_study as cs  # noqa: E402
import split_contact_study as scs  # noqa: E402
import tile_contact_study as tcs  # noqa: E402

OUT = HERE / "results_tile_contact_real"
TAG = "xenium_pf"
ESTIMATOR = "seedtopic"
MAX_NC_CALLS = 2
logger = logging.getLogger("tile_contact_real")


def constants() -> dict:
    return {"TAG": TAG, "ESTIMATOR": ESTIMATOR, "MAX_NC_CALLS": MAX_NC_CALLS,
            "study": tcs.constants()}


def slide_colour(coords, sample, med: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per cell: (block id, colour) with build_edges_ccc.spatial_blocks' grid per slide."""
    from build_edges_ccc import BLOCK_FACTOR, spatial_blocks

    if BLOCK_FACTOR != tcs.BLOCK_FACTOR:
        raise ValueError("tile side differs from the look-alike block side")
    col = np.zeros(len(coords), np.int64)
    for s in np.unique(sample):
        idx = np.flatnonzero(sample == s)
        g = np.floor((coords[idx] - coords[idx].min(0)) / (BLOCK_FACTOR * med[s])).astype(np.int64)
        col[idx] = (g[:, 0] + g[:, 1]) % 2
    return spatial_blocks(coords, sample, med), col


def check_tiles(block, col, dst, nl, nl2) -> dict:
    per_block = pd.Series(col).groupby(block).nunique()
    if (per_block != 1).any():
        raise RuntimeError(f"{int((per_block != 1).sum())} blocks have two colours")
    for name, d in (("null_local", nl), ("null_local2", nl2)):
        if not np.array_equal(col[d], col[dst]):
            raise RuntimeError(f"{name} receivers change colour")
    return {"n_blocks": int(block.max() + 1), "blocks_one_colour": True,
            "null_receivers_same_colour": True}


def patient_delta(V_slide: np.ndarray, slide_unit: np.ndarray, n_units: int) -> np.ndarray:
    """Mean over each patient's slides with a value (NaN if none)."""
    out = np.full((n_units, V_slide.shape[1]), np.nan)
    for u in range(n_units):
        rows = V_slide[slide_unit == u]
        if len(rows):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[u] = np.nanmean(rows, axis=0)
    return out


def named(df: pd.DataFrame, type_names, program_names) -> pd.DataFrame:
    df = df.copy()
    df.insert(4, "sender", [type_names[i] for i in df.s])
    df.insert(5, "receiver", [type_names[i] for i in df.r])
    df.insert(6, "program", [program_names[i] for i in df.d])
    return df


def run(out_root: Path, device: str, n_epochs: int):
    import comm_niche_study as cns
    import seedtopic_ccc as st

    out = out_root / TAG
    work = out_root / "work" / TAG
    for p in (out, work):
        if p.exists():
            shutil.rmtree(p)
    out.mkdir(parents=True)
    work.mkdir(parents=True)
    fh = logging.FileHandler(out / "run.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)
    t0 = time.time()
    data = cs.real_data(TAG)
    z = np.load(data.edges_path, allow_pickle=False)
    sample, coords, dist = z["sample"], z["coords"], z["dist"]
    slide_names = [str(x) for x in z["sample_names"]]
    src, dst, nl, nl2 = data.src, data.dst, data.nl_dst, data.nl2_dst
    if not (np.array_equal(sample[src], sample[dst]) and np.array_equal(sample[src], sample[nl])
            and np.array_equal(sample[src], sample[nl2])):
        raise RuntimeError("edges cross slides")
    if not (np.array_equal(data.ct[dst], data.ct[nl]) and np.array_equal(data.ct[dst], data.ct[nl2])):
        raise RuntimeError("null edges must keep the receiver type")
    if not np.allclose(np.linalg.norm(coords[src] - coords[dst], axis=1), dist, rtol=1e-4,
                       atol=1e-3):
        raise RuntimeError("stored edge distances differ from coordinates")
    med = {s: float(np.median(dist[sample[src] == s])) for s in np.unique(sample)}
    block, col = slide_colour(coords, sample, med)
    tiles = check_tiles(block, col, dst, nl, nl2)
    usable = (col[src] == col[dst]) & (col[dst] == col[nl]) & (col[nl] == col[nl2])
    unit_of_slide = np.full(len(slide_names), -1)
    for s in np.unique(sample):
        u = np.unique(data.unit[sample == s])
        if len(u) != 1:
            raise RuntimeError(f"slide {slide_names[s]} spans patients")
        unit_of_slide[s] = u[0]
    case = np.asarray(data.case, bool)
    n_case, n_ctrl = int(case.sum()), int((~case).sum())
    if (n_case, n_ctrl) != (tcs.N_CASE, tcs.N_CTRL):
        raise RuntimeError(f"patients: {n_case} Disease, {n_ctrl} Control")
    S, D = data.n_types, len(data.programs)
    seeds_md5 = hashlib.md5(json.dumps(data.seeds, sort_keys=True).encode()).hexdigest()
    logger.info("Start %s git=%s input=%s edges=%s seeds=%s cells=%d edges=%d usable=%.3f "
                "slides=%d patients=%d (Disease %d, Control %d) types=%d programs=%d seeds_md5=%s "
                "canonical=%s constants=%s tiles=%s", TAG, cns.git_commit(), data.input_path,
                data.edges_path, data.seeds_path, len(data.ct), len(src), usable.mean(),
                len(slide_names), data.n_units, n_case, n_ctrl, S, D, seeds_md5, st.CANONICAL,
                constants(), tiles)

    sc, info = scs.half_scores(data, data.L, data.R, ESTIMATOR, work / ESTIMATOR, device, n_epochs)
    sc = {k: v.astype(np.float64) for k, v in sc.items()}
    shutil.rmtree(work, ignore_errors=True)
    eps = cs.EPS_FRAC * sc["real"].mean(0)
    if (eps <= 0).any():
        raise ValueError(f"program with zero mean real score: {eps.tolist()}")
    frames, slide_frames = [], []
    for comp, (rk, nk) in {"C": ("real", "null_local"),
                           "C_nc": ("null_local2", "null_local")}.items():
        V_slide, _ = tcs.locate_test(sc[rk], sc[nk], eps, data.ct, src, dst, nl, nl2, sample,
                                     coords, col, S, tcs.K_NEIGH, tcs.FRAC)
        V = patient_delta(V_slide, unit_of_slide, data.n_units)
        frames.append(scs.test_table(V, case, S, D, ESTIMATOR, comp))
        if comp == "C":
            keep = np.isfinite(V_slide).any(0)
            idx = np.flatnonzero(keep)
            sd = pd.DataFrame(V_slide[:, keep], columns=idx)
            sd.insert(0, "slide", slide_names)
            sd.insert(1, "patient_unit", [data.unit_names[u] for u in unit_of_slide])
            slide_frames.append(sd)
    df = named(pd.concat(frames, ignore_index=True), data.type_names, data.program_names)
    df.to_csv(out / "tests.csv.gz", index=False, float_format="%.6g")
    slide_frames[0].to_csv(out / "slide_delta.csv.gz", index=False, float_format="%.6g")
    calls = df[df.call].sort_values(["question", "component", "q"])
    calls.to_csv(out / "calls.csv", index=False, float_format="%.6g")
    counts = {f"{qn}_{c}": {"tests": int(((df.question == qn) & (df.component == c)).sum()),
                            "calls": int(((df.question == qn) & (df.component == c) & df.call).sum())}
              for qn in tcs.QUESTIONS for c in tcs.COMPONENTS}
    nc_ok = counts["H_C_nc"]["calls"] <= MAX_NC_CALLS
    logger.info("%s: %s; negative control %s (%.0fs)", TAG, counts,
                "passed" if nc_ok else "FAILED", time.time() - t0)
    (out / "summary.json").write_text(scs.jdump({
        "tag": TAG, "estimator": ESTIMATOR, "counts": counts, "negative_control_passed": nc_ok,
        "interpretable": nc_ok, "fit": info, "eps": eps.tolist(), "usable_share": float(usable.mean()),
        "tiles": tiles, "median_edge_distance": {slide_names[s]: m for s, m in med.items()},
        "slides": slide_names, "slide_patient": [data.unit_names[u] for u in unit_of_slide],
        "units": data.unit_names, "case": case.tolist(), "type_names": data.type_names,
        "program_names": data.program_names, "input_path": data.input_path,
        "edges_path": data.edges_path, "seeds_path": data.seeds_path, "seeds_md5": seeds_md5,
        "constants": constants(), "canonical": st.CANONICAL, "n_epochs": n_epochs,
        "git_commit": cns.git_commit(),
        "packages": cns.pkg_versions(("numpy", "scipy", "torch", "pyro-ppl", "scikit-learn")),
        "runtime_s": round(time.time() - t0, 1), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    ap.add_argument("--n_epochs", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import seedtopic_ccc as st

    n_epochs = args.n_epochs or st.CANONICAL["n_epochs"]
    if n_epochs != st.CANONICAL["n_epochs"] and args.out_root.resolve() == OUT.resolve():
        ap.error("non-canonical n_epochs needs a separate --out_root (smoke only)")
    run(args.out_root, args.device, n_epochs)


if __name__ == "__main__":
    main()
