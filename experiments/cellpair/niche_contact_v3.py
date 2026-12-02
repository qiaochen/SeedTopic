"""Pre-registered contact-only niche study, version 3: calls at BH 0.05, validated at FDP 0.10.

WHY (diagnosis of niche_contact_study.py stage 1, seeds 5-9; seedtopic failed V1 contact_16
with mean FDP 0.126, model_free passed)
  1. The test is calibrated. Over all C tests of every run, z = Phi^-1(p) has robust sd 1.03
     (seedtopic and model_free alike), C_nc sd 0.99-1.00, |z| > 3 in 0.3% (0.27% expected);
     seedtopic never called anything in null (0 of 5 seeds).
  2. The 11 seedtopic false calls are marginal (q 0.02-0.07) and appear when the true and
     affected calls loosen the BH threshold (R/m grows). Several are real, unplanted
     differences of the simulated tissue that the truth labels do not count: within a seed
     the same cell has a large t in every scenario, e.g. seed 7 endothelial->neutrophil
     (base program 2 pair), program 2: t = -5.6 in null, -6.6 in contact_16; seed 8
     epithelial->neutrophil, program 0: t = -4.6 in null, -7.0 in expr.
  3. A minimum-effect floor would remove power: false-call |effect| 0.009-0.017 overlaps the
     true contact_4 effect 0.006-0.011. A minimum-units floor (10, 13, 16, 20 of 26) does not
     help: BH over fewer tests admits other calls, and model_free then makes null calls.
  4. V1 required mean FDP <= 0.10 with calls made at BH 0.10: the bar equals the nominal level,
     so a calibrated, powerful procedure fails it about half the time.
  Seeds 5-9 shaped this revision and are excluded from its validation.

CHANGE (the only one; everything else is niche_contact_study.py unchanged)
  Calls: BH q < FDR_CALL = 0.05 per estimator, over C and over C_nc separately.
  Validation bar unchanged: mean family FDP <= FDP_BAR = 0.10 (V1 contact scenarios); V1
  no-truth scenarios at most 1 of 5 seeds with any call; V2 contact_16 true cell called in
  >= 3 of 5 seeds. Fresh SEEDS 10-14, both estimators, canonical SeedTopic.
  Descriptive (not a criterion): the same runs scored at BH 0.10.
  Early stop for futility as in niche_contact_study.py (.cursor/rules/early-stop-futility.mdc).
  Real data (xenium_pf, CNiche then TNiche) only for an estimator passing V1 and V2.

Outputs: results_niche_contact_v3/<run>/{tests.csv.gz, summary.json}

Usage:
  python experiments/cellpair/niche_contact_v3.py --sim --scenario contact_16 --seed 10
  python experiments/cellpair/niche_contact_v3.py --real --niche CNiche
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import condition_study as cs  # noqa: E402
import niche_contact_study as ncs  # noqa: E402

OUT = HERE / "results_niche_contact_v3"
SEEDS = (10, 11, 12, 13, 14)
FDR_CALL = 0.05
FDP_BAR = 0.10
DESCRIPTIVE_FDR = 0.10
V2_CONSTANTS = ncs.constants


def contact_table(df: pd.DataFrame) -> pd.DataFrame:
    """Within-slide niche contrast rows of C and C_nc; BH per estimator, over C and over C_nc
    separately; call at q < FDR_CALL."""
    d = df[(df["analysis"] == "N") & df["component"].isin(["C", "C_nc"])].copy()
    d["q"] = np.nan
    for _, g in d.groupby(["estimator", "component"]):
        d.loc[g.index, "q"] = cs.bh(g["p"].to_numpy())
    d["call"] = d["q"] < FDR_CALL
    return d.drop(columns="analysis").reset_index(drop=True)


def constants() -> dict:
    return {**V2_CONSTANTS(), "version": 3, "SEEDS": SEEDS, "FDR_CALL": FDR_CALL,
            "FDP_BAR": FDP_BAR, "DESCRIPTIVE_FDR": DESCRIPTIVE_FDR}


def install():
    """Route niche_contact_study.run through the v3 call threshold and constants."""
    ncs.contact_table = contact_table
    ncs.constants = constants
    ncs.SEEDS = SEEDS
    ncs.OUT = OUT


def main():
    install()
    if "--out_root" not in sys.argv:
        sys.argv += ["--out_root", str(OUT)]
    if "--sim" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        if seed not in SEEDS:
            raise SystemExit(f"seed {seed} is not a v3 validation seed {SEEDS}")
    ncs.main()


if __name__ == "__main__":
    main()
