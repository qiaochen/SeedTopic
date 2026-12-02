"""Pre-specified sensitivity analysis of niche_contact_study to the prior strength base_alpha.

QUESTION
  SeedTopic's within-slide contact test is more sensitive than model_free but makes extra
  calls. Does a weaker pull toward the seed prior (base_alpha below the canonical 199) keep
  the sensitivity advantage, and does it change calibration?

DESIGN (fixed before any result of this analysis; secondary report, does not change the
canonical base_alpha = 199 or the niche_contact_study verdict)
  Identical to niche_contact_study (same NicheSim, seeds 5-9, contact test, BH, truth), with
  the per-document prior weight scaled: alpha_i = BASE_ALPHA / 199 * canonical alpha_i, for
  BASE_ALPHA in ALPHAS. seedtopic only (model_free does not depend on alpha; its values come
  from niche_contact_study). Scenarios: null, depth (calibration) and contact_4/16/64 (power).
  Reproducibility check: base_alpha 199 rerun for the contact scenarios of seed 5 must equal
  the niche_contact_study runs.
  Reported per BASE_ALPHA and contact rate: seeds with the true cell called, mean t of the
  true cell, mean family FDP; per calibration scenario: seeds with any call. No verdict, no
  futility stop (descriptive).

Outputs: results_niche_alpha_sensitivity/sim_<scenario>_s<seed>_a<alpha>/{tests.csv.gz,
summary.json}

Usage:
  python experiments/cellpair/niche_alpha_sensitivity.py --scenario contact_16 --seed 5 --base_alpha 20
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import niche_contact_study as ncs  # noqa: E402
import niche_study as ns  # noqa: E402
import seedtopic_ccc as st  # noqa: E402

logger = logging.getLogger("niche_alpha_sensitivity")
OUT = HERE / "results_niche_alpha_sensitivity"
CANONICAL_ALPHA = 199
ALPHAS = (199, 20, 2)
SCENARIOS = ("null", "depth", "contact_4", "contact_16", "contact_64")
SEEDS = ncs.SEEDS


def set_base_alpha(base_alpha: float):
    """Scale the canonical per-document prior weight; st.CANONICAL itself is left unchanged."""
    if st.CANONICAL["base_alpha"] != CANONICAL_ALPHA:
        raise AssertionError("canonical base_alpha changed")
    orig = getattr(st.per_document_alpha, "_orig", st.per_document_alpha)
    factor = float(base_alpha) / CANONICAL_ALPHA

    def scaled(prior):
        return (orig(prior) * factor).astype("float32")

    scaled._orig = orig
    st.per_document_alpha = scaled
    return factor


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--base_alpha", type=float, choices=ALPHAS, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_root", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    factor = set_base_alpha(args.base_alpha)
    logger.info("SENSITIVITY: base_alpha %g (canonical %d), per-document alpha x %.4f",
                args.base_alpha, CANONICAL_ALPHA, factor)
    sim = ns.NicheSim(args.scenario, args.seed)
    info = {"scenario": args.scenario, "seed": args.seed, "base_alpha": args.base_alpha,
            "alpha_factor": factor, "n_cells": int(len(sim.ct)), "type_names": sim.ct_names,
            "type_pairs": sim.type_pairs}
    a = int(args.base_alpha)
    ncs.run(f"sim_{args.scenario}_s{args.seed}_a{a}", sim, info, ["seedtopic"], args.out_root,
            args.device, st.CANONICAL["n_epochs"], truth=sim.truth()["N"]["C"])


if __name__ == "__main__":
    main()
