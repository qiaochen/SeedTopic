#!/usr/bin/env python3
"""Merge ALL (Architecture x Readout) universal SeedTopic results across:
  - B=0: k_only (results_k0_universal/)
  - B=1: unseeded & canonical-HK (results_universal_ablation/ & results_real_pathways/)
  - B>1: leiden_seeded, svd_unseeded, fixed_b3_unseeded, fixed_1hk_2unseeded (results_kb_universal/)

Produces ONE unified cross-dataset average-rank leaderboard for GP (5 datasets),
Pathways (3 cohorts), and Joint Universal (all 8 real benchmarks combined).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]

GP_SPECS = [
    ("perturbmap", "GP:Pmap(KO)", "mean_ko_auroc"),
    ("gbm", "GP:GBM(Core)", "mean_core_vs_inf_auroc"),
    ("hcc_pd1", "GP:HCC(Slide)", "mean_r_vs_nr_slide_auroc"),
    ("vhd_crc", "GP:CRC(All)", "mean_all_crc_vs_nat_auroc"),
    ("xenium_pf", "GP:Xenium(Slide)", "mean_pf_slide_auroc"),
]

PW_SPECS = [
    ("perturbmap", "PW:Pmap(KO)", "mean_ko_auroc"),
    ("perturbmap", "PW:Pmap(TN)", "mean_tn_auroc"),
    ("hcc_pd1", "PW:HCC(Slide)", "mean_r_vs_nr_slide_auroc"),
    ("gbm", "PW:GBM(Core)", "mean_core_vs_inf_auroc"),
    ("gbm", "PW:GBM(IDH)", "mean_gbm_vs_idhm_slide_auroc"),
]

PW_RENAME = {
    "seedtopic_simplex": "unseeded_simplex",
    "seedtopic_alr": "unseeded_alr",
    "seedtopic_alr_sp6": "unseeded_alr_sp6",
    "seedtopic_alr_half": "unseeded_alr_half",
    "seedtopic_alr_half_sp6": "unseeded_alr_half_sp6",
    "seedtopic_zmix": "unseeded_zmix",
    "seedtopic_zmix_sp6": "unseeded_zmix_sp6",
    "seedtopic_clr": "unseeded_clr",
    "seedtopic_clr_sp6": "unseeded_clr_sp6",
    "seedtopic_hk_alr": "hk_alr",
    "seedtopic_hk_alr_sp6": "hk_alr_sp6",
    "seedtopic_hk_alr_half": "hk_alr_half",
    "seedtopic_hk_alr_half_sp6": "hk_alr_half_sp6",
    "seedtopic_hk_zmix": "hk_zmix",
    "seedtopic_hk_zmix_sp6": "hk_zmix_sp6",
    "seedtopic_hk_clr": "hk_clr",
    "seedtopic_hk_clr_sp6": "hk_clr_sp6",
}


def _load_track(dirs: list[Path], specs: list[tuple[str, str, str]], task: str, rename: dict[str, str] | None = None) -> pd.DataFrame:
    records: dict[str, dict[str, float]] = {}
    for d in dirs:
        for ds, lbl, key in specs:
            p = d / f"{ds}_{task}.json"
            if not p.exists():
                continue
            data = json.loads(p.read_text())
            for r in data.get("rows", []):
                m = r["method"]
                if rename:
                    if m in rename:
                        m = rename[m]
                    elif m.startswith("seedtopic_"):
                        continue  # skip legacy/duplicate names
                v = r.get(key)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    records.setdefault(m, {})[lbl] = float(v)
    return pd.DataFrame.from_dict(records, orient="index")


def main() -> None:
    gp_dirs = [
        REPO / "experiments/gene_programs/results_k0_universal",
        REPO / "experiments/gene_programs/results_universal_ablation",
        REPO / "experiments/gene_programs/results_kb_universal",
    ]
    pw_dirs = [
        REPO / "experiments/pathways/results_k0_universal",
        REPO / "experiments/pathways/results_real_pathways",
        REPO / "experiments/pathways/results_kb_universal",
    ]

    lines = ["# Universal SeedTopic (Architecture × Readout) Master Leaderboard\n"]
    for task in ("full", "drop50"):
        df_gp = _load_track(gp_dirs, GP_SPECS, task)
        df_pw = _load_track(pw_dirs, PW_SPECS, task, rename=PW_RENAME)
        df_all = df_gp.join(df_pw, how="outer")
        if df_all.empty:
            continue
        gp_cols = [c for c in [s[1] for s in GP_SPECS] if c in df_all.columns]
        pw_cols = [c for c in [s[1] for s in PW_SPECS] if c in df_all.columns]
        all_cols = gp_cols + pw_cols

        ranks = df_all[all_cols].rank(ascending=False, method="average")
        df_all["GP_Rank"] = ranks[gp_cols].mean(axis=1) if gp_cols else np.nan
        df_all["PW_Rank"] = ranks[pw_cols].mean(axis=1) if pw_cols else np.nan
        df_all["Joint_Rank"] = ranks[all_cols].mean(axis=1)
        df_all["N_Cols"] = df_all[all_cols].notna().sum(axis=1)
        df_all = df_all.sort_values(["Joint_Rank", "GP_Rank"])

        lines.append(f"## Task: `{task}` (Top 25 by Joint Cross-Study Rank)\n")
        show_cols = all_cols + ["GP_Rank", "PW_Rank", "Joint_Rank", "N_Cols"]
        lines.append("| Config (`Arch × Readout`) | " + " | ".join(show_cols) + " |")
        lines.append("|---|" + "|".join(["---"] * len(show_cols)) + "|")
        for cfg, row in df_all.head(25).iterrows():
            vals = []
            for c in show_cols:
                v = row[c]
                if pd.isna(v):
                    vals.append("-")
                elif c == "N_Cols":
                    vals.append(str(int(v)))
                elif c.endswith("_Rank"):
                    vals.append(f"{v:.2f}")
                else:
                    vals.append(f"{v:.3f}")
            lines.append(f"| `{cfg}` | " + " | ".join(vals) + " |")
        lines.append("")

    out_md = REPO / "experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md"
    out_md.write_text("\n".join(lines))
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
