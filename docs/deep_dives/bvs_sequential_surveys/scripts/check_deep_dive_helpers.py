"""Check that the deep dive's helper module is a verbatim copy of the validated code.

The deep dive notebook cannot import this repository, so it carries bvs_model.py, a
copy of the functions it needs from bn/validate_issp.py and bn/dynestyx_update.py.
This script compares the source of every copied function and every constant with the
original and stops at the first difference. The only allowed edit is the removal of
an import inside resample_move_states, which the copy does not need.

Usage:
  python -m bn.check_deep_dive_helpers path/to/bvs_model.py
"""
from __future__ import annotations

import importlib.util
import inspect
import sys

import numpy as np

import backtest_stress
import transport_issp
from bn import dynestyx_update as DU
from bn import validate_issp as VI

VI_FUNCS = ["cell_index", "hyper", "hyper_for", "_noise", "_calibrated", "_table", "predictive", "_log_prior",
            "_log_lik", "resample_move", "quantities", "local_estimates", "wquant"]
DU_FUNCS = ["draw_index", "pack", "unpack", "calibrated_jax", "table_jax", "CellCounts", "PriorDraws", "make_model",
            "cell_counts", "run_sis", "run_online", "normalised", "ess", "expand_counts", "network_draws_effective",
            "resample_move_states", "inject", "incremental_with_moves"]
EDITS = {"resample_move_states": [("    from bn.validate_issp import _table, resample_move\n\n", "")]}


def main():
    spec = importlib.util.spec_from_file_location("bvs_model", sys.argv[1])
    bm = importlib.util.module_from_spec(spec)
    sys.modules["bvs_model"] = bm             # needed by inspect for classes
    spec.loader.exec_module(bm)
    for mod, names in ((VI, VI_FUNCS), (DU, DU_FUNCS)):
        for name in names:
            orig = inspect.getsource(getattr(mod, name))
            for a, b in EDITS.get(name, []):
                orig = orig.replace(a, b)
            if inspect.getsource(getattr(bm, name)) != orig:
                raise SystemExit(f"{name}: differs from {mod.__name__}")
    checks = {"PREDICTORS": tuple(transport_issp.PREDICTORS) == bm.PREDICTORS,
              "REGION": dict(backtest_stress.REGION) == bm.REGION,
              "ARITY": np.array_equal(VI.ARITY, bm.ARITY), "CELLS": np.array_equal(VI.CELLS, bm.CELLS),
              "XCELL": np.array_equal(VI.XCELL, bm.XCELL), "WORRY_ON": np.array_equal(VI.WORRY_ON, bm.WORRY_ON),
              "STATE_NAMES": DU.STATE_NAMES == bm.STATE_NAMES, "N_CELLS": DU.N_CELLS == bm.N_CELLS,
              "CLIP": DU.CLIP == bm.CLIP, "NEWTON_STEPS": DU.NEWTON_STEPS == bm.NEWTON_STEPS}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f"constants differ: {bad}")
    print(f"{sys.argv[1]}: {len(VI_FUNCS) + len(DU_FUNCS)} functions and {len(checks)} constants identical "
          "to the original implementation")


if __name__ == "__main__":
    main()
