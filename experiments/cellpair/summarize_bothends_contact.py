"""Verdicts, futility check and tables for bothends_contact_study.py and cosmx_contact_study.py
(--study; criteria: the study's docstring).
  --stage 1      V1-V4 per estimator on rule "both"; per-scenario tables for every rule;
                 STAGE1.md, stage1_runs.csv, stage1_verdicts.json
  --stage 2      real data: calls per rule, both-rule calls, v3 calls with their sender side,
                 negative-control calls, patient check (cosmx); STAGE2.md
  --futility     exit code 3 if every estimator already has a criterion that cannot pass
                 (remaining runs assumed perfect), else 0
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bothends_contact_study as bcs  # noqa: E402
from summarize_condition_study import md  # noqa: E402

PRIMARY = "both"
STUDIES = {"bothends": "bothends_contact_study", "cosmx": "cosmx_contact_study",
           "crc": "crc_contact_study", "crcfov": "crc_fov_study"}


def use_study(name: str):
    global bcs
    bcs = importlib.import_module(STUDIES[name])


def runs(res: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(res.glob("sim_*/summary.json")):
        s = json.loads(f.read_text())
        for est, e in s["estimators"].items():
            for rule in bcs.RULES:
                ev = e.get(f"evaluation_{rule}")
                if ev is None:
                    continue
                rows.append({"estimator": est, "rule": rule, "scenario": s["info"]["scenario"],
                             "seed": s["info"]["seed"], **ev,
                             "fdp": ev["n_false"] / max(ev["n_calls"], 1),
                             "epochs_run": e.get("n_epochs_run"), "runtime_s": e["runtime_s"]})
    return pd.DataFrame(rows)


def verdict(d: pd.DataFrame) -> dict:
    """d: runs of one estimator, rule PRIMARY."""
    n = len(bcs.SEEDS)
    out = {"V1": {}, "V3": {}, "V4": {}}
    for sc in bcs.NO_TRUTH:
        r = d[d.scenario == sc]
        bad = int((r.n_calls > 0).sum())
        out["V1"][sc] = {"seeds": len(r), "seeds_with_calls": bad,
                         "pass": len(r) == n and bad <= bcs.MAX_SEEDS_WITH_CALLS,
                         "possible": bad <= bcs.MAX_SEEDS_WITH_CALLS}
    for sc in bcs.CONTACT:
        r = d[d.scenario == sc]
        tot = float(r.fdp.sum())
        out["V1"][sc] = {"seeds": len(r), "mean_fdp": tot / len(r) if len(r) else None,
                         "pass": len(r) == n and tot / n <= bcs.FDP_BAR,
                         "possible": tot / n <= bcs.FDP_BAR}
    p = d[d.scenario == bcs.POWER_SCENARIO]
    hits = int((p.contact_cell_called > 0).sum())
    out["V2"] = {"seeds": len(p), "seeds_called": hits,
                 "pass": len(p) == n and hits >= bcs.MIN_SEEDS_CALLED,
                 "possible": hits + (n - len(p)) >= bcs.MIN_SEEDS_CALLED}
    for sc in bcs.TRAPS:
        r = d[d.scenario == sc]
        bad = int((r.n_calls > 0).sum())
        out["V3"][sc] = {"seeds": len(r), "seeds_with_calls": bad,
                         "pass": len(r) == n and bad <= bcs.MAX_SEEDS_WITH_CALLS,
                         "possible": bad <= bcs.MAX_SEEDS_WITH_CALLS}
    for sc in bcs.SCENARIOS:
        r = d[d.scenario == sc]
        bad = int((r.C_nc_calls > 0).sum())
        out["V4"][sc] = {"seeds": len(r), "seeds_with_nc_call": bad,
                         "pass": len(r) == n and bad <= bcs.MAX_SEEDS_WITH_CALLS,
                         "possible": bad <= bcs.MAX_SEEDS_WITH_CALLS}
    out["closed"] = closed(out)
    out["possible"] = not out["closed"]
    out["usable"] = bool(all(x["pass"] for c in ("V1", "V3", "V4") for x in out[c].values())
                         and out["V2"]["pass"])
    return out


def closed(v: dict) -> list:
    fails = [f"{c} {sc}" for c in ("V1", "V3", "V4") for sc, x in v[c].items()
             if not x["possible"]]
    return fails + (["V2"] if not v["V2"]["possible"] else [])


def futility(res: Path) -> bool:
    d = runs(res)
    if d.empty:
        print("no finished runs")
        return False
    shut = {}
    for est in bcs.ESTIMATORS:
        e = d[(d.estimator == est) & (d.rule == PRIMARY)]
        v = verdict(e)
        shut[est] = not v["possible"]
        print(f"{est}: finished runs {len(e)}; closed criteria: {', '.join(v['closed']) or 'none'}")
    futile = all(shut.get(e, False) for e in bcs.ESTIMATORS)
    print("FUTILE" if futile else "continue")
    return futile


def stage1(res: Path, out: Path):
    d = runs(res).sort_values(["estimator", "rule", "scenario", "seed"])
    d.to_csv(out / "stage1_runs.csv", index=False)
    verdicts = {}
    lines = ["# Both-ends call rule, stage 1: validation on simulation", "",
             f"Known-niche contrast (v3); rule '{PRIMARY}' = intersection-union of the receiver-"
             "side (v3) and sender-side contrasts; criteria on it, other rules descriptive.", ""]
    for est in bcs.ESTIMATORS:
        e = d[(d.estimator == est) & (d.rule == PRIMARY)]
        if e.empty:
            continue
        v = verdicts[est] = verdict(e)
        lines += [f"## {est}", ""]
        for sc, x in v["V1"].items():
            what = (f"seeds with any call {x['seeds_with_calls']} of {x['seeds']} (allowed <= "
                    f"{bcs.MAX_SEEDS_WITH_CALLS})" if sc in bcs.NO_TRUTH else
                    f"mean FDP {x['mean_fdp'] if x['mean_fdp'] is None else round(x['mean_fdp'], 3)}"
                    f" over {x['seeds']} seeds (<= {bcs.FDP_BAR})")
            lines.append(f"- V1 {sc}: {what} -> {'PASS' if x['pass'] else 'FAIL'}")
        lines.append(f"- V2 {bcs.POWER_SCENARIO}: contact cell called in {v['V2']['seeds_called']}"
                     f" of {v['V2']['seeds']} seeds (needed >= {bcs.MIN_SEEDS_CALLED}) -> "
                     f"{'PASS' if v['V2']['pass'] else 'FAIL'}")
        for sc, x in v["V3"].items():
            lines.append(f"- V3 {sc}: seeds with any call {x['seeds_with_calls']} of {x['seeds']}"
                         f" (allowed <= {bcs.MAX_SEEDS_WITH_CALLS}) -> "
                         f"{'PASS' if x['pass'] else 'FAIL'}")
        for sc, x in v["V4"].items():
            lines.append(f"- V4 {sc}: seeds with any C_nc call {x['seeds_with_nc_call']} of "
                         f"{x['seeds']} (allowed <= {bcs.MAX_SEEDS_WITH_CALLS}) -> "
                         f"{'PASS' if x['pass'] else 'FAIL'}")
        lines += [f"- usable on real data (V1-V4): {'yes' if v['usable'] else 'no'}", ""]
    for est in bcs.ESTIMATORS:
        for rule in bcs.RULES:
            e = d[(d.estimator == est) & (d.rule == rule)]
            if e.empty:
                continue
            agg = e.groupby("scenario").agg(
                seeds=("seed", "size"), seeds_with_calls=("n_calls", lambda x: int((x > 0).sum())),
                mean_calls=("n_calls", "mean"), mean_false=("n_false", "mean"),
                mean_fdp=("fdp", "mean"),
                seeds_contact_cell_called=("contact_cell_called", "sum"),
                mean_t_contact_cell=("t_contact_cell", "mean"), mean_tests=("n_tests", "mean"),
                seeds_with_C_nc_call=("C_nc_calls", lambda x: int((x > 0).sum())),
            ).reindex(list(bcs.SCENARIOS)).dropna(how="all")
            lines += [f"### {est}, rule {rule}: per scenario", "", md(agg.reset_index()), ""]
    lines += ["## Per run", "", md(d)]
    (out / "stage1_verdicts.json").write_text(json.dumps(verdicts, indent=1, default=lambda o: (
        int(o) if isinstance(o, np.integer) else float(o))))
    (out / "STAGE1.md").write_text("\n".join(lines))
    print("\n".join(lines))


def stage2(res: Path, out: Path):
    """Real data: per niche column, calls per rule, every both-rule call, and every v3 call with
    its sender-side and both-rule result."""
    lines = ["# Both-ends call rule, stage 2: real data", ""]
    for d in sorted(res.glob("real_*")):
        if not (d / "summary.json").exists():
            continue
        niche = d.name[len("real_"):]
        s = json.loads((d / "summary.json").read_text())
        info = s["info"]
        dis, tn, pn = info["disease_niches"], info["type_names"], info["program_names"]
        t = pd.read_csv(d / "tests.csv.gz")
        t["niche_name"] = [dis[int(k)] for k in t.niche]
        t["sender"] = [tn[int(x)] for x in t.s]
        t["receiver"] = [tn[int(x)] for x in t.r]
        t["program"] = [pn[int(x)] for x in t.d]
        lines += [f"## {niche} (git {s['git_commit']}, estimators {list(s['estimators'])})", ""]
        cnt = t.groupby(["estimator", "rule", "component"]).agg(
            tests=("call", "size"), calls=("call", "sum")).reset_index()
        lines += ["### Calls per rule", "", md(cnt), ""]
        key = ["estimator", "niche_name", "sender", "receiver", "program"]
        C = t[t.component == "C"]
        v3c = C[C.rule == "v3"][key + ["t", "q", "call"]].rename(
            columns={"t": "t_receiver_side", "q": "q_v3", "call": "call_v3"})
        snd = C[C.rule == "sender"][key + ["t", "q", "call"]].rename(
            columns={"t": "t_sender_side", "q": "q_sender", "call": "call_sender"})
        bth = C[C.rule == "both"][key + ["p", "q", "call"]].rename(
            columns={"p": "p_both", "q": "q_both", "call": "call_both"})
        m = v3c.merge(snd, on=key, how="outer").merge(bth, on=key, how="left")
        sel = m[m.call_both.fillna(False).astype(bool)].sort_values(key)
        lines += ["### Calls by the both-ends rule", "", md(sel) if len(sel) else "none", ""]
        v = m[m.call_v3.fillna(False).astype(bool)].sort_values(key)
        lines += ["### Every v3 call (receiver side) with its sender side and both-ends result",
                  "", md(v) if len(v) else "none", ""]
        nc = t[(t.component == "C_nc") & t.call]
        lines += ["### Negative-control calls", "", md(nc[["estimator", "rule"] + key[1:] +
                                                       ["t", "q"]]) if len(nc) else "none", ""]
        pf = d / "patient_check.csv"
        if pf.exists():
            pc = pd.read_csv(pf)
            if len(pc):
                pc.insert(1, "niche_name", [dis[int(k)] for k in pc.niche])
                pc.insert(2, "sender", [tn[int(x)] for x in pc.s])
                pc.insert(3, "receiver", [tn[int(x)] for x in pc.r])
                pc.insert(4, "program", [pn[int(x)] for x in pc.d])
                pc = pc.drop(columns=["niche", "s", "r", "d"])
            lines += ["### Patient check of both-rule calls (leave one patient out)", "",
                      md(pc) if len(pc) else "none", ""]
    (out / "STAGE2.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, choices=(1, 2))
    g.add_argument("--futility", action="store_true")
    ap.add_argument("--study", choices=sorted(STUDIES), default="bothends")
    ap.add_argument("--out_root", type=Path, default=None)
    args = ap.parse_args()
    use_study(args.study)
    args.out_root = args.out_root or bcs.OUT
    if args.futility:
        sys.exit(3 if futility(args.out_root) else 0)
    out = args.out_root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (stage1 if args.stage == 1 else stage2)(args.out_root, out)


if __name__ == "__main__":
    main()
