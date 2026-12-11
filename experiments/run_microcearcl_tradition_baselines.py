"""Run traditional RCA baselines on the MicroCEARCL service datasets."""

import importlib
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.microcearcl import run

METHODS = {"decentralised-ppr": "decentralised_ppr", "microcerca": "microcerca"}


def parser():
    ap = run.parser(description=__doc__, service_only=True, offline=True)
    ap.add_argument("--method", type=lambda value: value.lower().replace("_", "-"),
                    choices=METHODS, default="decentralised-ppr")
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    run.validate_args(ap, args)
    method = importlib.import_module(f"experiments.baselines.{METHODS[args.method]}.adapter")
    return run.run_batch(args, baseline_method=method)


if __name__ == "__main__":
    main()
