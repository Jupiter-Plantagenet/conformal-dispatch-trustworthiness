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

from conformal_dispatch.nominal_runner import NominalPrototypeConfig, run_nominal_prototype


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the nominal conformal dispatch prototype.")
    parser.add_argument(
        "--processed-root",
        default=str(ROOT.parent / "archive" / "2026-03-24" / "data" / "rts-gmlc" / "processed"),
        help="Path to the processed RTS-GMLC artifact directory.",
    )
    parser.add_argument(
        "--output-path",
        default=str(ROOT / "results" / "nominal-prototype" / "summary.json"),
        help="Where to write the JSON summary.",
    )
    parser.add_argument("--max-records", type=int, default=1024, help="Optional cap on total loaded records.")
    parser.add_argument(
        "--max-validation-records",
        type=int,
        default=64,
        help="Optional cap on validation records used in selection.",
    )
    parser.add_argument(
        "--max-test-records",
        type=int,
        default=64,
        help="Optional cap on nominal test records used in evaluation.",
    )
    args = parser.parse_args()
    config = NominalPrototypeConfig(
        processed_root=args.processed_root,
        max_records=args.max_records,
        max_validation_records=args.max_validation_records,
        max_test_records=args.max_test_records,
        output_path=args.output_path,
    )
    result = run_nominal_prototype(config)
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
