from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from conformal_dispatch.data import SplitFractions
from conformal_dispatch.strengthening import SubmissionStrengtheningConfig, run_submission_strengthening


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the submission-strengthening experiment suite.")
    parser.add_argument(
        "--processed-root",
        type=str,
        default=str(ROOT.parent / "archive" / "2026-03-24" / "data" / "rts-gmlc" / "processed"),
    )
    parser.add_argument("--max-records", type=int, default=16384)
    parser.add_argument("--run-label", type=str, default="strengthening1")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--fairness-validation-records", type=int, default=128)
    parser.add_argument("--fairness-test-records", type=int, default=128)
    parser.add_argument("--sensitivity-max-windows", type=int, default=8)
    parser.add_argument("--mechanism-max-windows", type=int, default=8)
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(ROOT / "results" / "submission-strengthening" / "summary.json"),
    )
    args = parser.parse_args()

    run_submission_strengthening(
        SubmissionStrengtheningConfig(
            processed_root=args.processed_root,
            max_records=None if args.max_records <= 0 else args.max_records,
            run_label=args.run_label,
            split_fractions=SplitFractions(
                train=args.train_fraction,
                calibration=args.calibration_fraction,
                validation=args.validation_fraction,
            ),
            fairness_validation_records=args.fairness_validation_records,
            fairness_test_records=args.fairness_test_records,
            sensitivity_max_windows=None if args.sensitivity_max_windows <= 0 else args.sensitivity_max_windows,
            mechanism_max_windows=None if args.mechanism_max_windows <= 0 else args.mechanism_max_windows,
            output_path=args.output_path,
        )
    )
    print(f"wrote strengthening summary to {args.output_path}")


if __name__ == "__main__":
    main()
