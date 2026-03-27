from __future__ import annotations

import json
from pathlib import Path

from conformal_dispatch.temporal_replication import TemporalReplicationConfig, run_temporal_replication


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": 40,
                "snapshot_record_count": 40,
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
                    {"name": "g1", "bus": "1", "cost": 1.0, "max_output": 25.0},
                    {"name": "g2", "bus": "2", "cost": 1.5, "max_output": 25.0},
                ],
                "line_ids": ["l1"],
                "ptdf_matrix": [[1.0, -1.0]],
                "line_limits": {"l1": 40.0},
            }
        ),
        encoding="utf-8",
    )
    records = []
    for index in range(40):
        base = 4.0 + 0.1 * index
        records.append(
            {
                "timestamp": index + 1,
                "record_id": f"20200101_p{index + 1:03d}",
                "features": {"f1": float(index), "f2": float(index + 1)},
                "net_bus_loads": {"1": base, "2": base + 1.0},
                "line_limits": {"l1": 40.0},
            }
        )
    (root / "preprocessed-snapshots.json").write_text(json.dumps(records), encoding="utf-8")


def test_temporal_replication_runs_multiple_window_pairs(tmp_path: Path) -> None:
    _write_processed_fixture(tmp_path)
    output_path = tmp_path / "replication.json"
    result = run_temporal_replication(
        TemporalReplicationConfig(
            processed_root=str(tmp_path),
            max_records=40,
            validation_window_size=2,
            test_window_size=2,
            max_replications=2,
            output_path=str(output_path),
        )
    )
    assert output_path.exists()
    assert result.replication_count == 2
    assert len(result.window_results) == 2
    assert any(aggregate.policy_name == "robust dispatch" for aggregate in result.aggregate_results)
