from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from conformal_dispatch.calendar_block_replication import CalendarBlockReplicationConfig, run_calendar_block_replication


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rolling calendar-block replication on the full RTS-GMLC archive.")
    parser.add_argument(
        "--processed-root",
        default=str(
            ROOT.parent
            / "archive"
            / "2026-03-24"
            / "data"
            / "rts-gmlc"
            / "processed"
        ),
        help="Path to the processed RTS-GMLC artifact directory.",
    )
    parser.add_argument(
        "--output",
        default=str(
            ROOT
            / "results"
            / "calendar-block-replication"
            / "summary.json"
        ),
        help="Where to write the JSON summary.",
    )
    parser.add_argument(
        "--block-length-records",
        type=int,
        default=16384,
        help="Number of contiguous records per rolling block.",
    )
    parser.add_argument(
        "--block-start-months",
        default="1,3,5,7,9,11",
        help="Comma-separated list of calendar months to use as block starts.",
    )
    parser.add_argument(
        "--validation-window-size",
        type=int,
        default=64,
        help="Validation window size inside each block.",
    )
    parser.add_argument(
        "--test-window-size",
        type=int,
        default=64,
        help="Test window size inside each block.",
    )
    parser.add_argument(
        "--max-windows-per-block",
        type=int,
        default=None,
        help="Optional limit on the number of validation/test window pairs per block.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    months = tuple(int(value.strip()) for value in args.block_start_months.split(",") if value.strip())
    result = run_calendar_block_replication(
        CalendarBlockReplicationConfig(
            processed_root=args.processed_root,
            output_path=args.output,
            block_length_records=args.block_length_records,
            block_start_months=months,
            validation_window_size=args.validation_window_size,
            test_window_size=args.test_window_size,
            max_windows_per_block=args.max_windows_per_block,
        )
    )
    print(
        "calendar blocks:",
        result.overall_summary.block_count,
        "windows:",
        result.overall_summary.total_window_count,
        "conformal success rate:",
        f"{result.overall_summary.weighted_conformal_success_rate:.4f}",
    )


if __name__ == "__main__":
    main()
