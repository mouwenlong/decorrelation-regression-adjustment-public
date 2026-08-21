#!/usr/bin/env python3
"""Run the linear and non-parametric Monte Carlo experiments."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from regadj.simulation import (
    HOLDER_EXPONENTS,
    LINEAR_GAMMAS,
    PROFILES,
    run_linear_simulation,
    run_nonparametric_simulation,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["linear", "nonparametric", "all"], default="all")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetitions", type=int, help="Override the profile repetition count.")
    parser.add_argument("--linear-sample-sizes", type=int, nargs="+")
    parser.add_argument("--nonparametric-sample-sizes", type=int, nargs="+")
    parser.add_argument("--gammas", type=float, nargs="+", default=LINEAR_GAMMAS)
    parser.add_argument("--holders", type=float, nargs="+", default=HOLDER_EXPONENTS)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "runs" / "latest"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = PROFILES[args.profile]
    repetitions = args.repetitions or profile.repetitions
    linear_sizes = tuple(args.linear_sample_sizes or profile.linear_sample_sizes)
    nonparametric_sizes = tuple(
        args.nonparametric_sample_sizes or profile.nonparametric_sample_sizes
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    produced: list[str] = []
    if args.study in {"linear", "all"}:
        print(
            f"Running linear study: gamma={tuple(args.gammas)}, n={linear_sizes}, "
            f"repetitions={repetitions}, seed={args.seed}",
            flush=True,
        )
        linear = run_linear_simulation(
            sample_sizes=linear_sizes,
            gammas=tuple(args.gammas),
            repetitions=repetitions,
            seed=args.seed,
        )
        path = args.output_dir / "linear_trials.csv.gz"
        linear.to_csv(path, index=False, compression="gzip")
        produced.append(path.name)
        print(f"Wrote {path} ({len(linear)} rows)")

    if args.study in {"nonparametric", "all"}:
        print(
            f"Running non-parametric study: alpha={tuple(args.holders)}, "
            f"n={nonparametric_sizes}, repetitions={repetitions}, seed={args.seed}",
            flush=True,
        )
        nonparametric = run_nonparametric_simulation(
            sample_sizes=nonparametric_sizes,
            holders=tuple(args.holders),
            repetitions=repetitions,
            seed=args.seed,
        )
        path = args.output_dir / "nonparametric_trials.csv.gz"
        nonparametric.to_csv(path, index=False, compression="gzip")
        produced.append(path.name)
        print(f"Wrote {path} ({len(nonparametric)} rows)")

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "study": args.study,
        "seed": args.seed,
        "repetitions": repetitions,
        "linear_sample_sizes": linear_sizes,
        "nonparametric_sample_sizes": nonparametric_sizes,
        "gammas": args.gammas,
        "holders": args.holders,
        "files": produced,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
