from __future__ import annotations

import argparse
import sys
from pathlib import Path


NEXT_PAPER_ROOT = Path(__file__).resolve().parents[1]
SRC = NEXT_PAPER_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from conformal_dispatch.cross_family_replication import CrossFamilyReplicationConfig, run_cross_family_replication


def _default_rts_processed_root() -> str:
    candidates = (
        NEXT_PAPER_ROOT / "data" / "rts-gmlc" / "processed",
        NEXT_PAPER_ROOT.parent / "archive" / "2026-03-24" / "data" / "rts-gmlc" / "processed",
    )
    for candidate in candidates:
        if (candidate / "metadata.json").exists():
            return str(candidate)
    return str(candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the shared cross-family copperplate replication study.")
    parser.add_argument(
        "--rts-processed-root",
        default=_default_rts_processed_root(),
    )
    parser.add_argument(
        "--ferc-root",
        default=str(NEXT_PAPER_ROOT / "data" / "pglib-uc" / "ferc"),
    )
    parser.add_argument(
        "--output",
        default=str(NEXT_PAPER_ROOT / "results" / "cross-family-replication" / "summary.json"),
    )
    args = parser.parse_args()

    result = run_cross_family_replication(
        CrossFamilyReplicationConfig(
            rts_processed_root=args.rts_processed_root,
            ferc_root=args.ferc_root,
            output_path=args.output,
        )
    )
    print(
        "cross-family study complete:",
        ", ".join(
            f"{summary.family_name} temporal {summary.temporal_conformal_success_count}/{summary.temporal_window_count}"
            for summary in result.family_summaries
        ),
    )


if __name__ == "__main__":
    main()
