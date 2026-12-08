"""Derived data proposed for the Dynestyx deep dive (to be reviewed; not published).

Run locally, where the microdata are. Nothing here contains a respondent's
record; what each file holds, and what it is needed for, is listed below. Files are
written to --out (default deep_dive_data/, git-ignored) for review.

  issp_country_estimates.csv
        Per European ISSP country and proxy outcome: the five weighted-probit
        coefficients and standard errors, the weighted share of Y = 1 and the number
        of complete cases (the `full` fits of bn/validate_issp.py). These are the
        inputs of hyper/hyper_for (leave-region-out transport hyperparameters) and of
        the source of a transfer. Similar estimates are already in
        transport_output/issp_coefficients.csv; these use the complete cases of the
        validation, so tau_L is reproduced exactly (0.4863, not 0.4833).
  issp_observed.csv
        Per country and outcome: the weighted level and the five weighted gaps with
        their standard errors in the whole sample (validate_issp.observed), the
        held-out values the projection is compared with.
  issp_target_networks.npz
        Per country: the posterior draws of the 80 cell probabilities of the five
        transfer predictors (target network of the validation, weighted, with missing
        answers inside the model). Model output; no respondent records.
  cis3391_projection.npz
        The Spanish projection of bn/transfer_node.project, replayed with its own
        random generator (seed 40), inputs and settings (five predictors,
        hierarchical 'cross' hyperparameters, k = 1.75, n_pop = 20000): per
        posterior draw of the CIS 3391 network, the share of each of the 80 predictor
        cells in its synthetic population, and the transport draw (b, delta, p0) and
        calibrated intercept c used for it. From these the segment shares of
        transfer_node_summary_k1.75_hier.csv are recomputed exactly. CIS data may be
        redistributed with attribution ("Fuente de los datos: Centro de
        Investigaciones Sociologicas").
  issp_cell_counts_<country>.csv          (only with --cell-counts; see below)
        For one country: unweighted counts of respondents and of Y = 1 in each of the
        80 cells, per outcome. These are the sufficient statistics of the local-update
        likelihood (which is unweighted in the original method) and allow local
        samples to be drawn exactly as rng.choice over respondents does. They are a
        full cross-tabulation, with many cells of 0-2 respondents, so whether GESIS
        counts them as permitted "summarized presentations" must be confirmed before
        any publication. They do not contain the survey weights, so the weighted
        references of the validation cannot be computed from them.

  issp_small_source_fits.csv              (with --small-source)
        For the given source countries and every proxy outcome: the five
        weighted-probit coefficients, standard errors, weighted share and number of
        respondents of the 272-respondent source of the small-cross scenario, drawn
        exactly as bn/validate_issp_dynestyx.py draws it (generator SEED, full fits
        then small fits, in the order of countries and outcomes). Estimates only; no
        respondent's record.
  original_validation_summary.json         (with --original-summary)
        Copy of transport_output/joint_validation_summary<tag>.json, the aggregate
        summary of the original validation (bn/validate_issp.py).
  hierarchical_transport.json              (copied when present)
        Transport hyperparameters estimated on all European ISSP pairs, used by the
        Spanish projection.
  <name of the validation summary>          (with --validation-summary)
        Copy of transport_output/dynestyx_validation_summary<tag>.json, the summary of
        bn/validate_issp_dynestyx.py. Refused if that run was a test (--quick) or did
        not use 10,000 draws, unless --allow-test.
  MANIFEST.json
        SHA-256 of every file above, of the inputs (ISSP file, target networks, CIS
        posterior), settings, code commit and package versions. The notebook checks
        the files it reads against it.

Usage
  python -m bn.export_deep_dive_data --issp metadata/ZA7650_v2-0-0.dta --tag _v3 \
      --cis-posterior bn_cis_output/cis_joint_posterior.pkl --cell-counts ES \
      --validation-summary transport_output/dynestyx_validation_summary_v3.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_stress import fit
from backtest_transfer import EUROPE
from bn import run_manifest as RM
from bn.core import forward_sample
from bn.transfer_node import PREDICTORS as T_PREDICTORS
from bn.transfer_node import calibrate, draw_transport, load_transport, predictor_maps
from bn.transfer_node import design as t_design
from bn.validate_issp import ARITY, SEED, cell_index, observed
from transport_issp import OUTCOMES, PREDICTORS, design


def cis_projection(post: dict, T: dict, k: float, n_pop: int, seed: int) -> dict:
    """bn/transfer_node.project, keeping per draw the cell shares of the synthetic
    population and the transport draw instead of the segment shares. Same generator,
    same calls in the same order, so the draws are those of the original run."""
    assert tuple(T_PREDICTORS) == tuple(PREDICTORS), "run without BVS_SECONDARY (five predictors)"
    rng = np.random.default_rng(seed)
    names, arity = post["names"], np.asarray(post["arity"])
    maps = predictor_maps(post["coding"])
    cells, bs, cs, ds, p0s = [], [], [], [], []
    for dag, cpts in zip(post["dags"], post["cpts"]):
        Y = forward_sample(dag, cpts, arity, n_pop, rng)
        x = t_design(Y, names, maps)
        b, delta, p0 = draw_transport(T, k, rng)
        c = calibrate(x @ b, p0) + delta
        cells.append(np.bincount(cell_index(x), minlength=int(np.prod(ARITY))) / n_pop)
        bs.append(b)
        cs.append(c)
        ds.append(delta)
        p0s.append(p0)
    return {"cells": np.array(cells), "b": np.array(bs), "c": np.array(cs), "delta": np.array(ds),
            "p0": np.array(p0s), "k": k, "n_pop": n_pop, "seed": seed}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--issp", type=Path, default=Path("metadata/ZA7650_v2-0-0.dta"))
    ap.add_argument("--tag", default="_v3", help="tag of the validation run whose target networks are exported")
    ap.add_argument("--cis-posterior", type=Path, default=Path("bn_cis_output/cis_joint_posterior.pkl"))
    ap.add_argument("--n-pop", type=int, default=20000)
    ap.add_argument("--k", type=float, default=1.75, help="as the published Spanish projection")
    ap.add_argument("--seed", type=int, default=40, help="transfer_node's default seed")
    ap.add_argument("--cell-counts", nargs="*", default=[], help="countries whose cell counts are exported")
    ap.add_argument("--validation-summary", type=Path, default=None)
    ap.add_argument("--original-summary", type=Path, default=None)
    ap.add_argument("--small-source", nargs="*", default=[], help="source countries of the small-cross fits")
    ap.add_argument("--source-n", type=int, default=272, help="as bn/validate_issp_dynestyx.py")
    ap.add_argument("--allow-test", action="store_true", help="accept a validation summary of a test run")
    ap.add_argument("--out", type=Path, default=Path("deep_dive_data"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    preds, outcomes = list(PREDICTORS), list(OUTCOMES)

    data = design(pd.read_stata(a.issp, convert_categoricals=False))
    data = data[data.country.isin(EUROPE)]
    countries = sorted(data.country.unique())
    rows = []
    for c in countries:
        for k in outcomes:
            sub = data[data.country == c][preds + [k, "weight"]].dropna()
            f = fit(sub, k, None, None)
            if f is None:
                continue
            rows += [{"country": c, "outcome": k, "predictor": p, "beta": b, "se": s, "share": f["share"], "n": f["n"]}
                     for p, b, s in zip(preds, f["beta"], f["se"])]
    pd.DataFrame(rows).to_csv(a.out / "issp_country_estimates.csv", index=False)
    obs = []
    for c in countries:
        for k in outcomes:
            sub = data[data.country == c][preds + [k, "weight"]].dropna()
            for q, (v, s_) in observed(sub[preds].to_numpy(), sub[k].to_numpy(), sub["weight"].to_numpy()).items():
                obs.append({"country": c, "outcome": k, "quantity": q, "value": v, "se": s_})
    pd.DataFrame(obs).to_csv(a.out / "issp_observed.csv", index=False)
    print("->", a.out / "issp_country_estimates.csv")

    nets = pickle.loads((Path("transport_output") / f"jv_parts{a.tag}" / "target_networks.pkl").read_bytes())
    missing = [c for c in countries if c not in nets]
    if missing:
        print(f"WARNING: no target network for {missing} in this run")
    np.savez_compressed(a.out / "issp_target_networks.npz", **{c: nets[c] for c in countries if c in nets})
    print("->", a.out / "issp_target_networks.npz", {c: nets[c].shape for c in countries if c in nets})

    if a.cis_posterior.exists():
        post = pickle.loads(a.cis_posterior.read_bytes())
        T = load_transport(Path("transfer_coefficients.csv"), Path("transport_output/issp_transport.json"),
                           Path("transport_output/attenuation_by_predictor.json"),
                           Path("transport_output/hierarchical_transport.json"))
        proj = cis_projection(post, T, a.k, a.n_pop, a.seed)
        np.savez_compressed(a.out / "cis3391_projection.npz", **proj)
        print("->", a.out / "cis3391_projection.npz", proj["cells"].shape)
    else:
        print(f"{a.cis_posterior} not found: CIS cells not exported")

    if a.small_source:
        # as bn/validate_issp_dynestyx.main: one generator, full fits (which draw nothing)
        # and then small fits, over countries and outcomes in this order
        rng = np.random.default_rng(SEED)
        subs = {(c, k): data[data.country == c][preds + [k, "weight"]].dropna() for c in countries for k in outcomes}
        _ = {key: fit(sub, key[1], None, rng) for key, sub in subs.items()}
        small = {key: fit(sub, key[1], a.source_n, rng) for key, sub in subs.items()}
        rows = [{"country": c, "outcome": k, "predictor": p, "beta": b, "se": s, "share": f["share"], "n": f["n"]}
                for (c, k), f in small.items() if c in a.small_source and f is not None
                for p, b, s in zip(preds, f["beta"], f["se"])]
        pd.DataFrame(rows).to_csv(a.out / "issp_small_source_fits.csv", index=False)
        print("->", a.out / "issp_small_source_fits.csv", sorted(a.small_source))

    if a.original_summary is not None:
        shutil.copy(a.original_summary, a.out / "original_validation_summary.json")
        print("->", a.out / "original_validation_summary.json")
    hier = Path("transport_output/hierarchical_transport.json")
    if hier.exists():
        shutil.copy(hier, a.out / "hierarchical_transport.json")

    if a.validation_summary is not None:
        summ = json.loads(a.validation_summary.read_text())
        if "scope" in summ:      # summary of the available parts (bn/summarise_available_parts.py)
            integ = summ["integrity"]
            ok = integ["manifest"]["ok"] and all(p["structure"]["ok"] for p in integ["parts"].values())
            if not ok:
                raise SystemExit(f"{a.validation_summary}: integrity checks did not pass; not copied")
        else:
            st = summ["manifest"]["settings"]
            if (st["quick"] or st["draws"] != 10000) and not a.allow_test:
                raise SystemExit(f"{a.validation_summary} comes from a test run ({st}); not copied")
        shutil.copy(a.validation_summary, a.out / a.validation_summary.name)
        print("->", a.out / a.validation_summary.name)

    for c in a.cell_counts:
        out = []
        for k in outcomes:
            sub = data[data.country == c][preds + [k, "weight"]].dropna()
            cidx = cell_index(sub[preds].to_numpy())
            y = sub[k].to_numpy()
            out.append(pd.DataFrame({"outcome": k, "cell": np.arange(int(np.prod(ARITY))),
                                     "n": np.bincount(cidx, minlength=int(np.prod(ARITY))),
                                     "y": np.bincount(cidx, weights=y, minlength=int(np.prod(ARITY))).astype(int)}))
        pd.concat(out).to_csv(a.out / f"issp_cell_counts_{c}.csv", index=False)
        print("->", a.out / f"issp_cell_counts_{c}.csv", "(not for publication before GESIS confirms)")

    net_path = Path("transport_output") / f"jv_parts{a.tag}" / "target_networks.pkl"
    files = sorted(p.name for p in a.out.iterdir() if p.name != "MANIFEST.json")
    man = RM.build("bn.export_deep_dive_data",
                   {"tag": a.tag, "n_pop": a.n_pop, "k": a.k, "seed": a.seed, "cell_counts": a.cell_counts,
                    "validation_summary": str(a.validation_summary) if a.validation_summary else None,
                    "original_summary": str(a.original_summary) if a.original_summary else None,
                    "small_source": a.small_source, "source_n": a.source_n},
                   {"issp": a.issp, "networks": net_path,
                    "cis_posterior": a.cis_posterior if a.cis_posterior.exists() else None})
    man["files"] = {f: RM.sha256(a.out / f) for f in files}
    (a.out / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    print("->", a.out / "MANIFEST.json", f"({len(files)} files)")


if __name__ == "__main__":
    main()
