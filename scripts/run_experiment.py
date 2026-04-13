from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from risk_aware_pm25 import run_side_project


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the risk-aware PM2.5 mapping experiment and write artifacts to disk."
    )
    parser.add_argument("--train-x", default="train_x.csv", help="Path to the training feature CSV.")
    parser.add_argument("--train-y", default="train_y.csv", help="Path to the training target CSV.")
    parser.add_argument("--test-x", default="test_x.csv", help="Path to the test feature CSV.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics, plots, and predictions.")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of the training data reserved for the holdout split.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the holdout split and model.")
    parser.add_argument("--n-clusters", type=int, default=8, help="Number of local GP experts.")
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.1,
        help="Observation noise passed to each Gaussian process expert.",
    )
    parser.add_argument(
        "--residential-uplift",
        type=float,
        default=1.44,
        help="Uncertainty multiplier applied inside residential zones.",
    )
    parser.add_argument(
        "--gp-restarts",
        type=int,
        default=1,
        help="Number of GP kernel restarts; set to 0 to skip kernel optimization entirely.",
    )
    parser.add_argument(
        "--grid-points",
        type=int,
        default=300,
        help="Grid resolution used for the surface visualization.",
    )
    parser.add_argument(
        "--skip-surfaces",
        action="store_true",
        help="Skip generating the PM2.5 surface visualization.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_side_project(
        train_x_path=args.train_x,
        train_y_path=args.train_y,
        test_x_path=args.test_x,
        output_dir=args.output_dir,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        render_surfaces=not args.skip_surfaces,
        n_clusters=args.n_clusters,
        noise_std=args.noise_std,
        residential_uplift=args.residential_uplift,
        gp_restarts_optimizer=args.gp_restarts,
        grid_points=args.grid_points,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
