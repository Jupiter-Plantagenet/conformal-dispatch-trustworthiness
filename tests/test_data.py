from __future__ import annotations

import json
from pathlib import Path

from conformal_dispatch.data import SplitFractions, create_nominal_splits, load_processed_dataset, load_processed_rts_gmlc_dataset


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": 8,
                "snapshot_record_count": 4,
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
                    {"name": "g1", "bus": "1", "cost": 1.0, "max_output": 10.0},
                    {"name": "g2", "bus": "2", "cost": 2.0, "max_output": 10.0},
                ],
                "line_ids": ["l1"],
                "ptdf_matrix": [[1.0, -1.0]],
                "line_limits": {"l1": 20.0},
            }
        ),
        encoding="utf-8",
    )
    (root / "preprocessed-snapshots.json").write_text(
        json.dumps(
            [
                {
                    "timestamp": index + 1,
                    "record_id": f"20200101_p00{index + 1}",
                    "features": {"f1": float(index), "f2": float(index + 1)},
                    "net_bus_loads": {"1": 2.0 + index, "2": 3.0 + index},
                    "line_limits": {"l1": 20.0},
                }
                for index in range(4)
            ]
        ),
        encoding="utf-8",
    )


def test_load_processed_dataset_and_splits(tmp_path: Path) -> None:
    _write_processed_fixture(tmp_path)
    generic_dataset = load_processed_dataset(tmp_path)
    dataset = load_processed_rts_gmlc_dataset(tmp_path)
    assert generic_dataset.feature_keys == ("f1", "f2")
    assert dataset.feature_keys == ("f1", "f2")
    assert len(dataset.records) == 4

    splits = create_nominal_splits(dataset.records, SplitFractions(train=0.25, calibration=0.25, validation=0.25))
    assert len(splits.train) == 1
    assert len(splits.calibration) == 1
    assert len(splits.validation) == 1
    assert len(splits.test) == 1
