#!/usr/bin/env python3
"""Add COMMOT + Harmonics (`harmonics_commot`) to already-completed Pillar 2 simulation runs.

Preserves all existing SeedTopic, Model-free, and Celltype-only Pillar 2 results bit-for-bit:
  - `--stage export`: exports `bench_ccc_cache/simgt_<scenario>_s<seed>` from the existing
    `results_sim_gt/runs/<scenario>_s<seed>/sim.npz` (with checksum provenance).
  - External step (run in `commot` env):
    `python experiments/cellpair/bench_ccc_tools.py --run simgt_<scenario>_s<seed> --tool commot --jobs 4`
  - `--stage harmonics`: builds the identical sharpened `[N, 2*D]` per-cell directional
    `[send; recv]` profile from COMMOT's `plugin.npz["real"]`, runs `seedtopic_api.run_harmonics`,
    appends `harmonics_commot` into `harmonics_labels.npz` & `harmonics_diag.json`, and
    re-runs `run_sim_gt_benchmark.stage_evaluate`.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_sim_gt_benchmark as runner
import sim_gt_generator as gen

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sim_gt_p2_commot")


def stage_export(rd: Path, cache: Path) -> Path:
    sim = runner.load_sim(rd)
    if sim.pillar != 2:
        raise ValueError(f"{rd.name}: expected Pillar 2 scenario, got pillar {sim.pillar}")
    rn = runner.run_name(sim.scenario, sim.seed)
    out = gen.export_cache(sim, cache, rn)
    logger.info("exported Pillar 2 cache %s -> %s (checksum=%s)", rd.name, out, sim.checksum()[:12])
    return out


def stage_harmonics_commot(rd: Path, scores: Path, cache: Path) -> Path:
    import cellpair_harmonics_study as ch
    import seedtopic_api as sta

    sim = runner.load_sim(rd)
    if sim.pillar != 2:
        raise ValueError(f"{rd.name}: expected Pillar 2 scenario, got pillar {sim.pillar}")
    rn = runner.run_name(sim.scenario, sim.seed)
    meta = json.loads((cache / rn / "meta.json").read_text())
    if meta.get("sim_checksum") != sim.checksum():
        raise RuntimeError(f"cache {rn} checksum mismatch vs {rd.name}")
    info = json.loads((scores / rn / "commot" / "info.json").read_text())
    if info["cache_md5"] != meta["md5"]:
        raise RuntimeError(f"commot scores for {rn} computed on stale cache")

    plug = np.load(scores / rn / "commot" / "plugin.npz")["real"].astype(np.float32)
    if plug.shape != (len(sim.src), len(sim.program_names)):
        raise ValueError(f"commot plugin shape {plug.shape} != {(len(sim.src), len(sim.program_names))}")

    N = len(sim.ct)
    ct_str = np.asarray(sim.type_names, dtype=object)[sim.ct].astype(str)
    cond = np.where(sim.group == 1, runner.CASE_LBL, runner.CTRL_LBL)
    F_commot = ch.sharpen_profiles(
        ch.cell_comm_profiles(sim.src, sim.dst, plug, N), runner.SHARPEN_POWER
    )

    t0 = time.time()
    lab_c, diag_c = sta.run_harmonics(
        F_commot, ct_str, sim.coords, sim.slide, cond, runner.CTRL_LBL, runner.CASE_LBL,
        threshold=runner.HARMONICS_THRESHOLD,
        min_slice_cells=runner.HARMONICS_MIN_SLICE_CELLS,
        min_cell_per_niche=runner.HARMONICS_MIN_CELL_PER_NICHE,
    )
    diag_entry = {**diag_c, "runtime_s": round(time.time() - t0, 1)}
    logger.info("%s harmonics_commot: %s", rd.name, diag_entry)

    # Merge into existing harmonics_labels.npz & harmonics_diag.json without altering other modes
    old_lab = np.load(rd / "harmonics_labels.npz")
    merged_lab = {k: old_lab[k] for k in old_lab.files}
    merged_lab["harmonics_commot"] = np.asarray(lab_c, dtype=str)
    np.savez_compressed(rd / "harmonics_labels.npz", **merged_lab)

    diag_doc = json.loads((rd / "harmonics_diag.json").read_text())
    diag_doc["modes"]["harmonics_commot"] = diag_entry
    (rd / "harmonics_diag.json").write_text(json.dumps(diag_doc, indent=1))

    # Re-evaluate Pillar 2 metrics.json (now includes harmonics_commot)
    return runner.stage_evaluate(rd, ["harmonics"], scores, cache)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("export", "harmonics"), required=True)
    ap.add_argument("--scenario", choices=gen.PILLARS[2], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=runner.RES)
    ap.add_argument("--cache", type=Path, default=runner.CACHE)
    ap.add_argument("--scores", type=Path, default=runner.SCORES)
    a = ap.parse_args(argv)
    rd = a.out / "runs" / f"{a.scenario}_s{a.seed}"
    if a.stage == "export":
        stage_export(rd, a.cache)
    else:
        stage_harmonics_commot(rd, a.scores, a.cache)


if __name__ == "__main__":
    main()
