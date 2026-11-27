"""Diagnostic: where does canonical SeedTopic training go non-finite (disp_loc NaN)?

Re-runs one simulate_ccc_directions.py fit (real arm, canonical direction, canonical
hyperparameters) with an instrumented copy of the trainer's per-spot train step: identical
computations in the same order (no extra random draws), plus per batch, after backward and
before gradient clipping:
  - finiteness of elbo loss, prior (weighted CE) loss and of every parameter's gradient
  - gradient norm per parameter
  - disp_loc / disp_scale summaries (min, max, argmin/argmax feature) and the implied
    dispersion range exp(disp_loc +/- 3 disp_scale)
At the first non-finite loss or gradient: a full dump (epoch, batch, offending parameters,
per-feature disp_loc / disp_scale / gradient, per-feature total counts and likelihood mask)
and the parameter store just before the step. Training then stops.

Outputs: results_sim_response/divergence/<name>/{epochs.csv, batches.csv.gz, first_nonfinite.json,
params_before.pt, features.csv}

Usage:
  python experiments/cellpair/diagnose_divergence.py --scenario clean --seed 0 --prog_rate 4 \
      --lib_mean 3 --realistic --name canonical_realistic_r4_clean_s0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccc_directions as cd  # noqa: E402
import seedtopic_ccc as st  # noqa: E402
import simulate_ccc_directions as sd  # noqa: E402
from build_edges import git_commit  # noqa: E402
from simulate_ccc import DISK_RADIUS, SCENARIOS  # noqa: E402

logger = logging.getLogger("diagnose_divergence")
OUT = Path(__file__).resolve().parent / "results_sim_response" / "divergence"


def summarize(t) -> dict:
    import torch
    t = t.detach().float()
    fin = torch.isfinite(t)
    out = {"n": int(t.numel()), "n_nonfinite": int((~fin).sum())}
    if fin.any():
        v = t[fin]
        out.update({"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())})
    return out


def per_feature(store, uncon) -> dict:
    out = {}
    for n in ("disp_loc", "disp_scale"):
        if n in store.keys():
            out[n] = store[n].detach().cpu().numpy().tolist()
            g = uncon[n].grad
            if g is not None:
                out[f"grad_{n}"] = g.detach().cpu().numpy().tolist()
    return out


def probe_batch(model, kw) -> dict:
    """Value-level probe of one batch from a separate guide trace replayed through the model."""
    import pyro.poutine as poutine
    import torch
    with torch.no_grad():
        g = poutine.trace(model.guide).get_trace(**kw)
        m = poutine.trace(poutine.replay(model.model, trace=g)).get_trace(**kw)
        v = {n: g.nodes[n]["value"] for n in g.nodes if g.nodes[n]["type"] == "sample"}
        out = {f"site_{n}": summarize(x) for n, x in v.items()
               if n in {"caux", "tau", "delta", "lambda_", "noise", "disp", "logtheta", "bg",
                        "seed_bg"}}
        info = model.obs_info.count_obs
        lt = model._compute_lambda_tilde_batch(
            v["caux"][:2], v["tau"][:model.n_topics * 2],
            v["delta"][info.start_id:info.end_id], v["lambda_"][:, info.start_id:info.end_id])
        out["lambda_tilde"] = summarize(lt)
        out["lambda_tilde_n_zero"] = int((lt == 0).sum())
        theta = torch.softmax(v["logtheta"], dim=-1)
        out["theta_min"] = float(theta.min())
        out["theta_n_zero"] = int((theta == 0).sum())
        fn = m.nodes["obs_rna"]["fn"]
        while hasattr(fn, "base_dist"):
            fn = fn.base_dist
        obs = m.nodes["obs_rna"]["value"]
        mean = fn.concentration / fn.rate
        pos = obs > 0
        tiny = mean <= 2e-15
        out["nb_mean_min_obs_pos"] = float(mean[pos].min())
        out["nb_n_zero_mean_obs_pos"] = int((tiny & pos).sum())
        out["nb_features_zero_mean_obs_pos"] = torch.nonzero((tiny & pos).any(0)).ravel().tolist()
        out["nb_docs_zero_mean_obs_pos"] = int((tiny & pos).any(1).sum())
        out["nb_concentration"] = summarize(fn.concentration)
        out["nb_rate_max"] = float(fn.rate.max())
        lp = fn.log_prob(obs)
        out["nb_logprob"] = summarize(lp)
    return out


def make_instrumented_step(alpha_np, device, state: dict):
    """Copy of run_rep_prior_ablation.make_perspot_train_step with recording."""
    import pyro
    import torch
    import torch.nn.functional as F

    alpha_tensor = torch.FloatTensor(alpha_np).to(device)

    def step(dataloader, model, elbo, adam, clip_norm, params, reg_topic_prior, epoch):
        losses, elbo_losses, prior_losses = [], [], []
        store = pyro.get_param_store()
        for ith_batch, batch_data in enumerate(dataloader):
            if state["stopped"]:
                break
            bs = batch_data['input'].shape[0]
            kw = {key: value.to(device) for key, value in batch_data.items()
                  if key in {'input', 'out_counts', 'out_normal', 'batch_labels'}}
            probing = state["anomaly_from"] is not None and epoch >= state["anomaly_from"]
            if probing:
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
                try:
                    probe = probe_batch(model, kw)
                except Exception as e:  # noqa: BLE001
                    probe = {"probe_error": f"{type(e).__name__}: {e}"[:300]}
                torch.set_rng_state(rng[0])
                torch.cuda.set_rng_state_all(rng[1])
                probe.update({"epoch": epoch, "batch": ith_batch})
                state["probes"].append(probe)
                anomaly = torch.autograd.detect_anomaly(check_nan=True)
                anomaly.__enter__()
            elbo_loss = elbo.differentiable_loss(model.model, model.guide, **kw)
            elbo_loss = elbo_loss / bs
            if 'topic_prior' in batch_data and 'indices' in batch_data:
                idx = batch_data['indices']
                batch_alpha = alpha_tensor[idx]
                topic_prior_batch = batch_data['topic_prior'].to(device)
                logtheta_loc = model.encode(
                    **{key: value.to(device) for key, value in batch_data.items()
                       if key in {'input', 'batch_labels'}})
                theta = F.softmax(logtheta_loc, dim=-1)
                valid_sel = (topic_prior_batch.sum(dim=1) > 0.5)
                if valid_sel.sum() > 0:
                    ce_per_spot = -(topic_prior_batch[valid_sel] *
                                    torch.log(theta[valid_sel] + 1e-8)).sum(dim=-1)
                    weighted_ce = (batch_alpha[valid_sel] * ce_per_spot).mean()
                else:
                    weighted_ce = torch.zeros(1, device=device)
                loss = elbo_loss + weighted_ce
                elbo_losses.append(elbo_loss.item())
                prior_losses.append(weighted_ce.item())
            else:
                weighted_ce = torch.zeros(1, device=device)
                loss = elbo_loss
            before = {k: v.detach().clone() for k, v in store.named_parameters()}
            if probing:
                import warnings
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        loss.backward()
                        anomaly_err = None
                    except RuntimeError as e:
                        anomaly_err = str(e)
                anomaly.__exit__(None, None, None)
                if anomaly_err is not None:
                    state["first"] = {"epoch": epoch, "batch": ith_batch, "where": "anomaly",
                                      "elbo": float(elbo_loss.item()),
                                      "prior": float(weighted_ce.item()),
                                      "anomaly_error": anomaly_err,
                                      "forward_traceback": [str(w.message) for w in caught][-3:],
                                      "probe": state["probes"][-1]}
                    state["params_before"] = {k: v.cpu() for k, v in before.items()}
                    state["stopped"] = True
                    adam.zero_grad()
                    break
            else:
                loss.backward()

            names = list(store.keys())
            uncon = dict(store.named_parameters())
            rec = {"epoch": epoch, "batch": ith_batch, "bs": bs,
                   "elbo": float(elbo_loss.item()), "prior": float(weighted_ce.item())}
            bad = []
            for n, p_un in uncon.items():
                g = p_un.grad
                if g is None:
                    continue
                rec[f"gnorm:{n}"] = float(g.detach().norm())
                if not torch.isfinite(g).all():
                    bad.append(n)
            for n in ("disp_loc", "disp_scale"):
                if n in names:
                    s = summarize(store[n])
                    rec.update({f"{n}_{k}": v for k, v in s.items() if k != "n"})
            if "disp_loc" in names and "disp_scale" in names:
                lo = (store["disp_loc"] - 3 * store["disp_scale"]).detach()
                hi = (store["disp_loc"] + 3 * store["disp_scale"]).detach()
                rec["log_disp_lo3sd_min"] = float(lo.min())
                rec["log_disp_hi3sd_max"] = float(hi.max())
                rec["argmin_disp_loc"] = int(store["disp_loc"].detach().argmin())
                rec["argmax_disp_scale"] = int(store["disp_scale"].detach().argmax())
            rec["nonfinite_grads"] = ";".join(bad)
            state["batches"].append(rec)

            if bad or not np.isfinite(rec["elbo"]) or not np.isfinite(rec["prior"]):
                dump = {"epoch": epoch, "batch": ith_batch, "elbo": rec["elbo"],
                        "prior": rec["prior"], "nonfinite_grad_params": bad,
                        "grad_norms": {k: v for k, v in rec.items() if k.startswith("gnorm:")}}
                dump["where"] = "loss_or_gradient"
                dump["per_feature"] = per_feature(store, uncon)
                state["first"] = dump
                state["params_before"] = {k: v.cpu() for k, v in before.items()}
                state["stopped"] = True
                adam.zero_grad()
                break
            torch.nn.utils.clip_grad_norm_(params, clip_norm)
            adam.step()
            adam.zero_grad()
            losses.append(loss.item())
            bad_p = [n for n, p in store.named_parameters() if not torch.isfinite(p).all()]
            if bad_p:
                state["first"] = {"epoch": epoch, "batch": ith_batch, "where": "after_update",
                                  "elbo": rec["elbo"], "prior": rec["prior"],
                                  "nonfinite_params_after_update": bad_p,
                                  "grad_norms": {k: v for k, v in rec.items()
                                                 if k.startswith("gnorm:")},
                                  "per_feature": per_feature(store, uncon)}
                state["params_before"] = {k: v.cpu() for k, v in before.items()}
                state["stopped"] = True
                break
        if not losses:
            losses = [float("nan")]
        out = {"total": float(np.mean(losses))}
        if prior_losses:
            out.update({"elbo": float(np.mean(elbo_losses)), "topReg": float(np.mean(prior_losses))})
        e = {"epoch": epoch, **out}
        if "disp_loc" in store.keys():
            for n in ("disp_loc", "disp_scale"):
                s = summarize(store[n])
                e.update({f"{n}_{k}": v for k, v in s.items() if k != "n"})
        state["epochs"].append(e)
        if state["stopped"]:
            raise _Stop()
        return out

    return step


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direction", default="canonical", choices=sd.DIRECTIONS)
    ap.add_argument("--scenario", choices=list(SCENARIOS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--prog_rate", type=float, required=True)
    ap.add_argument("--lib_mean", type=float, required=True)
    ap.add_argument("--realistic", action="store_true")
    ap.add_argument("--arm", choices=["real", "null_local"], default="real")
    ap.add_argument("--n_epochs", type=int, default=st.CANONICAL["n_epochs"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--anomaly_from", type=int, default=None,
                    help="from this epoch on: per-batch value probe + autograd anomaly detection")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import torch

    out = OUT / args.name
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.time()
    a = SimpleNamespace(seed=args.seed, scenario=args.scenario, prog_rate=args.prog_rate,
                        disk_radius=DISK_RADIUS, lib_mean=args.lib_mean,
                        realistic=args.realistic)
    sim = sd.Sim(a)
    if args.arm == "real":
        dst = sim.dst
    else:
        from simulate_ccc import null_local_edges
        dst = null_local_edges(sim.coords, sim.ct, sim.src, sim.dst, args.seed)[0]
    docs = sd.arm_documents(sim, dst, args.direction)
    if args.direction != "canonical":
        raise SystemExit("only the canonical direction is instrumented")
    Y = docs["Y"]
    tot = np.asarray(Y.sum(0)).ravel()
    feats = docs["feats"]
    seeded = {f for r in docs["seeds"].values() for f in r["features"]}
    pd.DataFrame({"feature": feats, "total_count": tot,
                  "frac_docs_nonzero": np.asarray((Y > 0).mean(0)).ravel(),
                  "seeded": [f in seeded for f in feats]}).to_csv(out / "features.csv",
                                                                  index=False)
    logger.info("git=%s %s docs=%s gpu=%s canonical=%s", git_commit(), vars(args), Y.shape,
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                st.CANONICAL)

    _, trainer = st._canonical_modules()
    orig = trainer.make_perspot_train_step
    state = {"batches": [], "epochs": [], "first": None, "stopped": False,
             "anomaly_from": args.anomaly_from, "probes": []}
    trainer.make_perspot_train_step = lambda alpha_np, device: make_instrumented_step(
        alpha_np, device, state)
    status = "completed"
    try:
        cd.fit(Y, feats, docs["seeds"], out / "fit", kind="genes", device=args.device,
               n_epochs=args.n_epochs)
    except _Stop:
        status = "nonfinite"
    except Exception as e:  # noqa: BLE001
        status = f"error: {type(e).__name__}: {e}"[:500]
    finally:
        trainer.make_perspot_train_step = orig
    pd.DataFrame(state["epochs"]).to_csv(out / "epochs.csv", index=False)
    pd.DataFrame(state["batches"]).to_csv(out / "batches.csv.gz", index=False)
    if state["probes"]:
        (out / "probes.json").write_text(json.dumps(state["probes"], indent=1))
    if state.get("params_before"):
        torch.save(state["params_before"], out / "params_before.pt")
    summary = {"args": vars(args), "status": status, "git_commit": git_commit(),
               "n_docs": int(Y.shape[0]), "n_features": int(Y.shape[1]),
               "n_epochs_logged": len(state["epochs"]), "runtime_s": round(time.time() - t0, 1),
               "first_nonfinite": state["first"]}
    (out / "first_nonfinite.json").write_text(json.dumps(summary, indent=1))
    f = state["first"]
    logger.info("status=%s epochs=%d first=%s", status, len(state["epochs"]),
                None if f is None else {k: f.get(k) for k in (
                    "epoch", "batch", "where", "elbo", "prior", "nonfinite_grad_params",
                    "anomaly_error")})


if __name__ == "__main__":
    main()
