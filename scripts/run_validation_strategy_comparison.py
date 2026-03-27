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

from conformal_dispatch.strategy_runner import ValidationStrategyConfig, run_validation_strategy_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare validation-selection strategies for conformal dispatch.")
    parser.add_argument(
        "--processed-root",
        default=str(ROOT / "data" / "rts-gmlc" / "processed"),
        help="Path to the processed RTS-GMLC artifact directory.",
    )
    parser.add_argument(
        "--output-path",
        default=str(ROOT / "results" / "validation-strategy-comparison" / "summary.json"),
        help="Where to write the JSON summary.",
    )
    parser.add_argument("--max-records", type=int, default=1024, help="Optional cap on total loaded records.")
    parser.add_argument("--max-validation-records", type=int, default=96)
    parser.add_argument("--max-test-records", type=int, default=96)
    parser.add_argument("--validation-window-count", type=int, default=4)
    args = parser.parse_args()
    config = ValidationStrategyConfig(
        processed_root=args.processed_root,
        max_records=args.max_records,
        max_validation_records=args.max_validation_records,
        max_test_records=args.max_test_records,
        validation_window_count=args.validation_window_count,
        output_path=args.output_path,
    )
    result = run_validation_strategy_comparison(config)
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


