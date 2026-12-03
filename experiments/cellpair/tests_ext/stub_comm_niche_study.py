"""Stand-in for comm_niche_study.py in launcher dry runs (no GPU, no Harmonics).
STUB_MODE=pass: no calls in trap scenarios, the true cell called in contact scenarios.
STUB_MODE=futile: contact_4 finishes first with its only call false for both estimators (FDP 1,
so the 5-seed mean is >= 0.2 > 0.10 and every estimator has a closed criterion); others are
slow."""
import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
for s in ("--score", "--niches", "--test"):
    g.add_argument(s, action="store_true")
ap.add_argument("--scenario")
ap.add_argument("--seed", type=int)
ap.add_argument("--out_root", type=Path)
ap.add_argument("--device")
a = ap.parse_args()
mode = os.environ.get("STUB_MODE", "pass")
name = f"sim_{a.scenario}_s{a.seed}"
work = a.out_root / "work" / name
fast = mode == "pass" or a.scenario == "contact_4"
if a.score:
    work.mkdir(parents=True, exist_ok=True)
    (work / "score.marker").write_text("x")
    time.sleep(1 if fast else 20)
elif a.niches:
    assert (work / "score.marker").exists()
    time.sleep(1)
else:
    assert (work / "score.marker").exists()
    out = a.out_root / name
    out.mkdir(parents=True, exist_ok=True)
    contact = a.scenario.startswith("contact_")
    false = mode == "futile" and a.scenario == "contact_4"
    ev = {"n_tests": 100, "n_calls": int(contact), "n_false": int(false),
          "fdp": float(false), "n_true": int(contact),
          "n_true_tested": int(contact), "n_true_called": int(contact and not false),
          "t_true": 5.0 if contact else None, "C_nc_tests": 100, "C_nc_calls": 0}
    rec = {"recall": 0.5, "precision": 0.9, "jaccard": 0.4}
    desc = {"oracle_planted_niche": ev,
            "niche_recovery": {"discovery": rec, "test": rec}, "per_csn": []}
    est = {e: {"runtime_s": 1.0, "evaluation": ev, "n_csn": 1,
               "niches": {"status": "ok", "n_basic": 3}} for e in ("seedtopic", "model_free")}
    (out / "summary.json").write_text(json.dumps({
        "name": name, "info": {"scenario": a.scenario, "seed": a.seed}, "estimators": est,
        "descriptive": {e: desc for e in est}}))
