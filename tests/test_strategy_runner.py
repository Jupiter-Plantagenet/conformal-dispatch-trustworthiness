from __future__ import annotations

import json
from pathlib import Path

from conformal_dispatch.strategy_runner import ValidationStrategyConfig, run_validation_strategy_comparison


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": 24,
                "snapshot_record_count": 24,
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
    for index in range(24):
        base = 4.0 + 0.15 * index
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


def test_strategy_runner_produces_three_strategy_results(tmp_path: Path) -> None:
    _write_processed_fixture(tmp_path)
    output_path = tmp_path / "strategy.json"
    result = run_validation_strategy_comparison(
        ValidationStrategyConfig(
            processed_root=str(tmp_path),
            output_path=str(output_path),
            max_validation_records=3,
            max_test_records=3,
            top_k_buses=1,
            top_k_lines=1,
            validation_window_count=2,
        )
    )
    assert output_path.exists()
    assert len(result.strategy_results) == 3

