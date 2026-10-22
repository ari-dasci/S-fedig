"""Optuna sweep for fedig (thin wrapper around :mod:`sweeps.sweep`, kept for existing job scripts)."""

import functools
import sys

from sweeps import sweep

METHOD = "fedig"
make_objective = functools.partial(sweep.make_objective, METHOD)
run_sweep = functools.partial(sweep.run_sweep, METHOD)

if __name__ == "__main__":
    sweep.main(["--method", METHOD, *sys.argv[1:]])
