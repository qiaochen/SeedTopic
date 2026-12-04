"""Stand-in for split_contact_study.py in launcher dry runs (no GPU).
STUB_MODE=pass: no false calls anywhere, the true cell called in contact scenarios.
STUB_MODE=futile: null finishes first with a false call for both estimators, then contact_16
finishes without the true cell; with 2 of 5 seeds (stub runs seeds 30 and 31) this closes V1
null (2 seeds with false calls > 1) for both estimators. Other scenarios are slow."""
import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scenario")
ap.add_argument("--seed", type=int)
ap.add_argument("--out_root", type=Path)
ap.add_argument("--device")
a = ap.parse_args()
mode = os.environ.get("STUB_MODE", "pass")
name = f"sim_{a.scenario}_s{a.seed}"
work = a.out_root / "work" / name
work.mkdir(parents=True, exist_ok=True)
(work / "marker").write_text("x")
fast = mode == "pass" or a.scenario == "null"
time.sleep(1 if fast else 30)
contact = a.scenario.startswith("contact_")
false = mode == "futile" and a.scenario == "null"
ev = {"n_tests": 100, "n_calls": int(contact) + int(false), "n_false": int(false),
      "fdp": float(false), "n_true": int(contact), "n_true_tested": int(contact),
      "n_true_called": int(contact), "n_background_calls": 0, "t_true": 5.0 if contact else None,
      "q_true": 0.01 if contact else None, "C_nc_tests": 100, "C_nc_calls": 0}
est = {e: {"evaluation": ev, "evaluation_dvc": ev, "fits": [{"n_epochs_run": 1}] * 2,
           "localisation": {"auroc_median": 0.9, "region_share_in_niche": 0.5,
                            "overall_share_in_niche": 0.1}, "runtime_s": 1.0}
       for e in ("seedtopic", "model_free")}
out = a.out_root / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps({"name": name, "estimators": est,
                                              "info": {"scenario": a.scenario, "seed": a.seed}}))
import shutil  # noqa: E402

shutil.rmtree(work)
