from __future__ import annotations

import json
from pathlib import Path

from conformal_dispatch.cross_family_replication import CrossFamilyReplicationConfig, run_cross_family_replication
from conformal_dispatch.data import SplitFractions


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": None,
                "snapshot_record_count": 64,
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
                    {"name": "g1", "bus": "1", "cost": 1.0, "max_output": 120.0},
                    {"name": "g2", "bus": "2", "cost": 1.1, "max_output": 120.0},
                ],
                "line_ids": ["l1"],
                "ptdf_matrix": [[1.0, -1.0]],
                "line_limits": {"l1": 500.0},
            }
        ),
        encoding="utf-8",
    )
    records = []
    timestamp = 1
    for month, demand_base in ((1, 30.0), (4, 42.0)):
        for period in range(32):
            records.append(
                {
                    "timestamp": timestamp,
                    "record_id": f"2020{month:02d}{(period // 8) + 1:02d}_p{(period % 8) + 1:03d}",
                    "features": {"ignored": float(period)},
                    "net_bus_loads": {"1": demand_base + 0.8 * period, "2": demand_base + 1.0 + 0.6 * period},
                    "line_limits": {"l1": 500.0},
                }
            )
            timestamp += 1
    (root / "preprocessed-snapshots.json").write_text(json.dumps(records), encoding="utf-8")


def _write_ferc_case(
    path: Path,
    *,
    date_text: str,
    suffix: str,
    demand_base: float,
    extra_thermal_generator: bool = False,
) -> None:
    periods = 16
    thermal_generators = {
        "GEN1": {
            "name": "GEN1",
            "power_output_minimum": 0.0,
            "power_output_maximum": 150.0,
            "piecewise_production": [
                {"mw": 30.0, "cost": 120.0},
                {"mw": 150.0, "cost": 720.0},
            ],
        },
        "GEN2": {
            "name": "GEN2",
            "power_output_minimum": 0.0,
            "power_output_maximum": 100.0,
            "piecewise_production": [
                {"mw": 20.0, "cost": 70.0},
                {"mw": 100.0, "cost": 390.0},
            ],
        },
    }
    if extra_thermal_generator:
        thermal_generators["GEN3"] = {
            "name": "GEN3",
            "power_output_minimum": 0.0,
            "power_output_maximum": 90.0,
            "piecewise_production": [
                {"mw": 10.0, "cost": 60.0},
                {"mw": 90.0, "cost": 420.0},
            ],
        }
    payload = {
        "time_periods": periods,
        "demand": [demand_base + 1.5 * index for index in range(periods)],
        "reserves": [0.0 for _ in range(periods)],
        "renewable_generators": {
            "Wind": {
                "name": "Wind",
                "power_output_minimum": [0.0 for _ in range(periods)],
                "power_output_maximum": [3.0 + 0.25 * index for index in range(periods)],
            }
        },
        "thermal_generators": thermal_generators,
    }
    (path / f"{date_text}_{suffix}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_cross_family_replication_runs_on_local_fixtures(tmp_path: Path) -> None:
    rts_root = tmp_path / "rts"
    ferc_root = tmp_path / "ferc"
    rts_root.mkdir()
    ferc_root.mkdir()
    _write_processed_fixture(rts_root)
    _write_ferc_case(ferc_root, date_text="2015-01-01", suffix="lw", demand_base=50.0)
    _write_ferc_case(ferc_root, date_text="2015-01-01", suffix="hw", demand_base=60.0)
    _write_ferc_case(ferc_root, date_text="2015-02-01", suffix="lw", demand_base=52.0)
    _write_ferc_case(ferc_root, date_text="2015-04-01", suffix="lw", demand_base=55.0, extra_thermal_generator=True)
    _write_ferc_case(ferc_root, date_text="2015-04-01", suffix="hw", demand_base=65.0, extra_thermal_generator=True)
    _write_ferc_case(ferc_root, date_text="2015-05-01", suffix="lw", demand_base=67.0, extra_thermal_generator=True)

    output_path = tmp_path / "cross-family.json"
    result = run_cross_family_replication(
        CrossFamilyReplicationConfig(
            rts_processed_root=str(rts_root),
            ferc_root=str(ferc_root),
            split_fractions=SplitFractions(train=0.34, calibration=0.17, validation=0.1),
            operational_risk_alpha=1.0,
            temporal_validation_window_size=2,
            temporal_test_window_size=2,
            temporal_max_replications=3,
            quarter_start_months=(1, 4),
            quarter_validation_window_size=2,
            quarter_test_window_size=2,
            quarter_max_windows_per_block=1,
            output_path=str(output_path),
        )
    )
    assert output_path.exists()
    assert len(result.family_summaries) == 2
    assert {summary.family_name for summary in result.family_summaries} == {"rts_aggregated", "pglib_uc_ferc"}
    assert len(result.quarter_summaries) == 4
    assert any(record.study_name == "temporal_replication" for record in result.window_records)
    assert any(record.study_name == "quarter_block" for record in result.window_records)
    ferc_temporal = [record for record in result.window_records if record.family_name == "pglib_uc_ferc" and record.study_name == "temporal_replication"]
    assert ferc_temporal
    assert all(record.case_id is not None for record in ferc_temporal)
