"""CellChatDB ligand-receptor resource, unit collapsing and pathway seeds.

A *unit* is a ligand or receptor entity (single gene or multi-subunit complex).
Complex expression is the minimum over subunit counts (the limiting subunit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

logger = logging.getLogger(__name__)

RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
DEFAULT_DB_PATH = RESOURCE_DIR / "cellchatdb_human.csv"
UNASSIGNED = "UNASSIGNED"


def _entity_genes(genesymbol: str) -> list[str]:
    s = genesymbol.replace("COMPLEX:", "")
    return [g.upper() for g in s.split("_") if g]


def fetch_cellchatdb(out_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Download CellChatDB (human) via OmniPath and write a tidy pair table."""
    import omnipath as op

    inter = op.interactions.AllInteractions.get(resources=["CellChatDB"], genesymbols=True)
    ann = op.requests.Annotations.get(resources=["CellChatDB"])

    rec = ann.pivot_table(index=["genesymbol", "record_id"], columns="label",
                          values="value", aggfunc="first").reset_index()
    rec["entity"] = rec["genesymbol"].str.replace("COMPLEX:", "", regex=False)
    role_pw: dict[tuple[str, str], set[str]] = {}
    any_pw: dict[str, set[str]] = {}
    for _, r in rec.iterrows():
        if pd.isna(r.get("pathway")):
            continue
        role_pw.setdefault((r["entity"], r.get("role")), set()).add(r["pathway"])
        any_pw.setdefault(r["entity"], set()).add(r["pathway"])

    rows = []
    for _, r in inter.iterrows():
        lig, rec_ = r["source_genesymbol"], r["target_genesymbol"]
        pw = role_pw.get((lig, "ligand"), set()) & role_pw.get((rec_, "receptor"), set())
        if not pw:
            pw = any_pw.get(lig, set()) & any_pw.get(rec_, set())
        rows.append({
            "ligand": lig.upper(),
            "receptor": rec_.upper(),
            "ligand_subunits": ";".join(_entity_genes(lig)),
            "receptor_subunits": ";".join(_entity_genes(rec_)),
            "pathways": ";".join(sorted(pw)) if pw else UNASSIGNED,
        })
    df = pd.DataFrame(rows).drop_duplicates(["ligand", "receptor"]).sort_values(
        ["ligand", "receptor"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d LR pairs to %s", len(df), out_path)
    return df


def load_lr_db(path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python experiments/cellpair/lr_db.py --fetch` first.")
    return pd.read_csv(path)


def file_md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


@dataclass
class LRUniverse:
    """LR units and cognate pairs restricted to genes present in the data."""
    ligand_units: list[str]
    receptor_units: list[str]
    ligand_subunit_idx: list[np.ndarray]
    receptor_subunit_idx: list[np.ndarray]
    pair_ligand: np.ndarray   # (P,) index into ligand_units
    pair_receptor: np.ndarray  # (P,) index into receptor_units
    pair_pathways: list[list[str]]
    n_pairs_db: int = 0
    n_pairs_missing_genes: int = 0
    missing_genes: list[str] = field(default_factory=list)

    @property
    def n_pairs(self) -> int:
        return len(self.pair_ligand)

    def incidence(self) -> tuple[np.ndarray, np.ndarray]:
        """A_L (n_L x P), A_R (n_R x P) binary incidence matrices."""
        P = self.n_pairs
        A_L = np.zeros((len(self.ligand_units), P), dtype=np.float32)
        A_R = np.zeros((len(self.receptor_units), P), dtype=np.float32)
        A_L[self.pair_ligand, np.arange(P)] = 1.0
        A_R[self.pair_receptor, np.arange(P)] = 1.0
        return A_L, A_R

    def pair_names(self) -> list[str]:
        return [f"{self.ligand_units[l]}->{self.receptor_units[r]}"
                for l, r in zip(self.pair_ligand, self.pair_receptor)]


def build_lr_universe(lr_df: pd.DataFrame, var_names) -> LRUniverse:
    """Keep pairs whose ligand and receptor subunits are all measured.

    Pairs with unmeasured subunits are excluded by design (they are not
    observable); the count and the gene list are logged and returned.
    """
    upper = pd.Index([str(v).upper() for v in var_names])
    if upper.duplicated().any():
        dup = upper[upper.duplicated()].unique().tolist()[:10]
        raise ValueError(f"Case-insensitive duplicate var_names, cannot map genes: {dup}")
    pos = pd.Series(np.arange(len(upper)), index=upper)

    lig_units, rec_units = {}, {}
    lig_idx, rec_idx = [], []
    pl, pr, ppw = [], [], []
    missing = set()
    n_missing_pairs = 0
    for _, r in lr_df.iterrows():
        ls = str(r["ligand_subunits"]).split(";")
        rs = str(r["receptor_subunits"]).split(";")
        absent = [g for g in ls + rs if g not in pos.index]
        if absent:
            missing.update(absent)
            n_missing_pairs += 1
            continue
        if r["ligand"] not in lig_units:
            lig_units[r["ligand"]] = len(lig_units)
            lig_idx.append(pos[ls].to_numpy())
        if r["receptor"] not in rec_units:
            rec_units[r["receptor"]] = len(rec_units)
            rec_idx.append(pos[rs].to_numpy())
        pl.append(lig_units[r["ligand"]])
        pr.append(rec_units[r["receptor"]])
        ppw.append(str(r["pathways"]).split(";"))

    if not pl:
        raise ValueError("No LR pair is fully measured in this dataset.")
    logger.info("LR universe: %d/%d pairs measured, %d ligand units, %d receptor units; "
                "%d pairs excluded for %d unmeasured genes",
                len(pl), len(lr_df), len(lig_units), len(rec_units),
                n_missing_pairs, len(missing))
    return LRUniverse(
        ligand_units=list(lig_units), receptor_units=list(rec_units),
        ligand_subunit_idx=lig_idx, receptor_subunit_idx=rec_idx,
        pair_ligand=np.asarray(pl), pair_receptor=np.asarray(pr), pair_pathways=ppw,
        n_pairs_db=len(lr_df), n_pairs_missing_genes=n_missing_pairs,
        missing_genes=sorted(missing),
    )


def collapse_units(X, subunit_idx: list[np.ndarray]) -> np.ndarray:
    """Cells x units count matrix; complex = min over subunit counts."""
    out = np.empty((X.shape[0], len(subunit_idx)), dtype=np.float32)
    for u, idx in enumerate(subunit_idx):
        sub = X[:, idx]
        sub = sub.toarray() if issparse(sub) else np.asarray(sub)
        out[:, u] = sub.min(axis=1)
    return out


def pathway_seeds(uni: LRUniverse, L: np.ndarray, R: np.ndarray, n_topics: int,
                  min_units: int = 3, min_topics: int | None = None) -> list[dict]:
    """Select pathway topics and their seed pairs.

    Pathways are ranked by total measured expression of their ligand and
    receptor units (ties broken by name). A pathway is eligible only if it has
    at least one ligand unit, one receptor unit and >= `min_units` units in
    total. With `min_topics` set, fewer than `n_topics` (but >= min_topics)
    eligible pathways are accepted (targeted panels).
    Returns [{"name", "topic_index", "pairs", "ligands", "receptors"}].
    """
    lig_tot = L.sum(axis=0)
    rec_tot = R.sum(axis=0)
    by_pw: dict[str, list[int]] = {}
    for p, pws in enumerate(uni.pair_pathways):
        for pw in pws:
            if pw != UNASSIGNED:
                by_pw.setdefault(pw, []).append(p)

    cands = []
    for pw, pairs in by_pw.items():
        ligs = sorted(set(uni.pair_ligand[pairs].tolist()))
        recs = sorted(set(uni.pair_receptor[pairs].tolist()))
        if len(ligs) < 1 or len(recs) < 1 or len(ligs) + len(recs) < min_units:
            continue
        score = float(lig_tot[ligs].sum() + rec_tot[recs].sum())
        if score <= 0:
            continue
        cands.append((-score, pw, pairs, ligs, recs))
    cands.sort(key=lambda c: (c[0], c[1]))
    floor = n_topics if min_topics is None else min_topics
    if len(cands) < floor:
        raise ValueError(f"Only {len(cands)} eligible pathways, requested {floor} topics.")
    if len(cands) < n_topics:
        logger.warning("Only %d eligible pathways; using %d topics instead of %d",
                       len(cands), len(cands), n_topics)
    seeds = []
    for t, (_, pw, pairs, ligs, recs) in enumerate(cands[:n_topics]):
        seeds.append({"name": pw, "topic_index": t, "pairs": sorted(pairs),
                      "ligands": ligs, "receptors": recs})
    return seeds


def check_seed_collapse(seed_json: dict, min_features: int = 3,
                        ligand_prefixes=("L:", "S_L:"),
                        receptor_prefixes=("R:", "T_R:")) -> None:
    """Seed collapse check: every topic needs >=3 features, >=1 ligand and >=1 receptor."""
    bad = []
    for name, rec in seed_json.items():
        feats = rec["features"]
        has_l = any(f.startswith(ligand_prefixes) for f in feats)
        has_r = any(f.startswith(receptor_prefixes) for f in feats)
        if len(feats) < min_features or not (has_l and has_r):
            bad.append((name, len(feats), has_l, has_r))
    if bad:
        raise ValueError(f"Seed collapse (total failure) for topics: {bad}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="download CellChatDB via OmniPath")
    ap.add_argument("--out", type=Path, default=DEFAULT_DB_PATH)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.fetch:
        df = fetch_cellchatdb(args.out)
        print(df["pathways"].value_counts().head(20))
        print(json.dumps({"n_pairs": len(df), "md5": file_md5(args.out)}))


if __name__ == "__main__":
    main()
