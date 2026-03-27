from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from conformal_dispatch.calibration_analysis import CalibrationAnalysisConfig, run_calibration_to_operations_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calibration-to-operations analysis across temporal windows.")
    parser.add_argument(
        "--processed-root",
        default=str(ROOT.parent / "archive" / "2026-03-24" / "data" / "rts-gmlc" / "processed"),
        help="Path to the processed RTS-GMLC artifact directory.",
    )
    parser.add_argument(
        "--output-path",
        default=str(ROOT / "results" / "calibration-analysis" / "summary.json"),
        help="Where to write the JSON summary.",
    )
    parser.add_argument("--max-records", type=int, default=4096, help="Optional cap on total loaded records.")
    parser.add_argument("--validation-window-size", type=int, default=64)
    parser.add_argument("--test-window-size", type=int, default=64)
    parser.add_argument("--max-replications", type=int, default=None)
    args = parser.parse_args()
    config = CalibrationAnalysisConfig(
        processed_root=args.processed_root,
        max_records=args.max_records,
        validation_window_size=args.validation_window_size,
        test_window_size=args.test_window_size,
        max_replications=args.max_replications,
        output_path=args.output_path,
    )
    result = run_calibration_to_operations_analysis(config)
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
