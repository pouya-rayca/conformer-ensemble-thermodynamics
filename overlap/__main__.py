"""Estimate free energy from a reduced-potential matrix or reproduce the study."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .solver import fit
from .study import calibration, example
from .uncertainty import contrast


def analyze(data, block):
    result = fit(data["reduced"], data["counts"])
    report = result.report()
    direction = np.zeros(len(result.counts))
    direction[0], direction[-1] = -1, 1
    report["last_minus_first"] = asdict(contrast(result, direction, block=block))
    if "target" in data:
        target = result.reweight(data["target"])
        report["target_relative_free_energy"] = target.relative_free_energy
        report["target_weight_effective_frames"] = target.effective_frames
        if "observable" in data:
            report["target_mean"] = target.expectation(data["observable"])
    elif "observable" in data:
        raise ValueError("Supply the target potential with an observable")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    stats = tasks.add_parser("fit", help="fit a JSON potential matrix")
    stats.add_argument("input", type=Path)
    stats.add_argument("--block", type=int, required=True)
    study = tasks.add_parser("study", help="run harmonic validation")
    study.add_argument("--seed", type=int, default=712)
    study.add_argument("--replications", type=int, default=160)
    args = parser.parse_args()
    try:
        if args.task == "fit":
            output = analyze(json.loads(args.input.read_text()), args.block)
        else:
            output = {
                "trajectory": example(args.seed),
                "calibration": calibration(args.seed, args.replications),
            }
        print(json.dumps(output, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
