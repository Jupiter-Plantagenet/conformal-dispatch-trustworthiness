from __future__ import annotations

import json
from pathlib import Path

from conformal_dispatch.calendar_block_replication import CalendarBlockReplicationConfig, run_calendar_block_replication


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": None,
                "snapshot_record_count": 96,
                "bus_count": 2,
                "generator_count": 2,
                "line_count": 1,
                "default_feature_keys": ["f1", "f2"],
            }
        ),
        encoding="utf-8",
    )
    (root / "grid-case.json").write_text(
        json.dumps(
            {
                "buses": ["1", "2"],
                "generators": [
                    {"name": "g1", "bus": "1", "cost": 1.0, "max_output": 40.0},
                    {"name": "g2", "bus": "2", "cost": 1.4, "max_output": 40.0},
                ],
                "line_ids": ["l1"],
                "ptdf_matrix": [[1.0, -1.0]],
                "line_limits": {"l1": 45.0},
            }
        ),
        encoding="utf-8",
    )
    month_lengths = [16, 16, 16]
    records = []
    index = 0
    for month, month_length in enumerate(month_lengths, start=1):
        for day in range(1, month_length + 1):
            for period in range(1, 3):
                base = 8.0 + 0.05 * index
                records.append(
                    {
                        "timestamp": index + 1,
                        "record_id": f"2020{month:02d}{day:02d}_p{period:03d}",
                        "features": {"f1": float(index), "f2": float((index // 3) % 5)},
                        "net_bus_loads": {"1": base, "2": base + 1.2},
                        "line_limits": {"l1": 45.0},
                    }
                )
                index += 1
    (root / "preprocessed-snapshots.json").write_text(json.dumps(records), encoding="utf-8")


def test_calendar_block_replication_runs_multiple_calendar_blocks(tmp_path: Path) -> None:
    _write_processed_fixture(tmp_path)
    output_path = tmp_path / "calendar-blocks.json"
    result = run_calendar_block_replication(
        CalendarBlockReplicationConfig(
            processed_root=str(tmp_path),
            block_start_months=(1, 2),
            block_length_records=32,
            validation_window_size=2,
            test_window_size=2,
            max_windows_per_block=2,
            output_path=str(output_path),
        )
    )
    assert output_path.exists()
    assert result.overall_summary.block_count == 2
    assert len(result.block_summaries) == 2
    assert len(result.window_records) == 2
    assert all(summary.window_count == 1 for summary in result.block_summaries)
