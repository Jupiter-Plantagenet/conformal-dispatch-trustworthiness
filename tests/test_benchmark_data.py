from __future__ import annotations

import json
from pathlib import Path

import pytest

from conformal_dispatch.benchmark_data import (
    SHARED_COPPERPLATE_FEATURE_KEYS,
    load_pglib_uc_ferc_copperplate_case_collection,
    load_pglib_uc_ferc_copperplate_dataset,
    load_rts_aggregated_copperplate_dataset,
)


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": None,
                "snapshot_record_count": 4,
                "bus_count": 2,
                "generator_count": 2,
                "line_count": 1,
                "default_feature_keys": ["ignored"],
            }
        ),
        encoding="utf-8",
    )
    (root / "grid-case.json").write_text(
        json.dumps(
            {
                "buses": ["1", "2"],
                "generators": [
                    {"name": "g1", "bus": "1", "cost": 1.0, "max_output": 12.0, "min_output": 2.0},
                    {"name": "g2", "bus": "2", "cost": 2.0, "max_output": 15.0, "min_output": 3.0},
                ],
                "line_ids": ["l1"],
                "ptdf_matrix": [[1.0, -1.0]],
                "line_limits": {"l1": 30.0},
            }
        ),
        encoding="utf-8",
    )
    records = []
    for index in range(4):
        month = 1 if index < 2 else 4
        day = index + 1
        records.append(
            {
                "timestamp": index + 1,
                "record_id": f"2020{month:02d}{day:02d}_p001",
                "features": {"ignored": float(index)},
                "net_bus_loads": {"1": 5.0 + index, "2": 6.0 + index},
                "line_limits": {"l1": 30.0},
            }
        )
    (root / "preprocessed-snapshots.json").write_text(json.dumps(records), encoding="utf-8")


def _write_ferc_case(
    path: Path,
    *,
    date_text: str,
    suffix: str,
    demand_base: float,
    extra_thermal_generator: bool = False,
) -> None:
    periods = 8
    thermal_generators = {
        "GEN1": {
            "name": "GEN1",
            "power_output_minimum": 10.0,
            "power_output_maximum": 120.0,
            "piecewise_production": [
                {"mw": 20.0, "cost": 100.0},
                {"mw": 120.0, "cost": 700.0},
            ],
        },
        "GEN2": {
            "name": "GEN2",
            "power_output_minimum": 0.0,
            "power_output_maximum": 80.0,
            "piecewise_production": [
                {"mw": 10.0, "cost": 40.0},
                {"mw": 80.0, "cost": 360.0},
            ],
        },
    }
    if extra_thermal_generator:
        thermal_generators["GEN3"] = {
            "name": "GEN3",
            "power_output_minimum": 0.0,
            "power_output_maximum": 30.0,
            "piecewise_production": [
                {"mw": 5.0, "cost": 20.0},
                {"mw": 30.0, "cost": 120.0},
            ],
        }
    payload = {
        "time_periods": periods,
        "demand": [demand_base + 2.0 * index for index in range(periods)],
        "reserves": [0.0 for _ in range(periods)],
        "renewable_generators": {
            "Wind": {
                "name": "Wind",
                "power_output_minimum": [0.0 for _ in range(periods)],
                "power_output_maximum": [5.0 + index for index in range(periods)],
            }
        },
        "thermal_generators": thermal_generators,
    }
    (path / f"{date_text}_{suffix}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_load_rts_aggregated_copperplate_dataset(tmp_path: Path) -> None:
    _write_processed_fixture(tmp_path)
    dataset = load_rts_aggregated_copperplate_dataset(tmp_path)
    assert dataset.grid_case.buses == ("system",)
    assert dataset.grid_case.line_ids == tuple()
    assert dataset.feature_keys == SHARED_COPPERPLATE_FEATURE_KEYS
    assert dataset.records[0].net_bus_loads["system"] == 11.0
    assert dataset.grid_case.generators[0].min_output == 0.0


def test_load_pglib_uc_ferc_copperplate_case_collection_resets_case_lags(tmp_path: Path) -> None:
    _write_ferc_case(tmp_path, date_text="2015-01-01", suffix="lw", demand_base=60.0)
    _write_ferc_case(tmp_path, date_text="2015-02-01", suffix="hw", demand_base=70.0, extra_thermal_generator=True)
    collection = load_pglib_uc_ferc_copperplate_case_collection(
        tmp_path,
        download_if_missing=False,
        file_names=("2015-01-01_lw.json", "2015-02-01_hw.json"),
    )
    assert collection.feature_keys == SHARED_COPPERPLATE_FEATURE_KEYS
    assert len(collection.cases) == 2
    first_case, second_case = collection.cases
    assert first_case.grid_case.buses == ("system",)
    assert second_case.grid_case.buses == ("system",)
    assert len(first_case.grid_case.generators) == 2
    assert len(second_case.grid_case.generators) == 3
    assert first_case.records[0].record_id == "20150101_lw_p001"
    assert second_case.records[0].record_id == "20150201_hw_p001"
    assert first_case.records[0].net_bus_loads["system"] == 55.0
    assert second_case.records[0].net_bus_loads["system"] == 65.0
    assert second_case.records[0].features["lag_1"] == 65.0


def test_load_pglib_uc_ferc_copperplate_dataset_rejects_mixed_fleets(tmp_path: Path) -> None:
    _write_ferc_case(tmp_path, date_text="2015-01-01", suffix="lw", demand_base=60.0)
    _write_ferc_case(tmp_path, date_text="2015-02-01", suffix="hw", demand_base=70.0, extra_thermal_generator=True)
    with pytest.raises(ValueError, match="do not share a single thermal fleet"):
        load_pglib_uc_ferc_copperplate_dataset(
            tmp_path,
            download_if_missing=False,
            file_names=("2015-01-01_lw.json", "2015-02-01_hw.json"),
        )
