from __future__ import annotations

import json
from pathlib import Path

from conformal_dispatch.data import SplitFractions
from conformal_dispatch.strengthening import SelectionSensitivitySetting, SubmissionStrengtheningConfig, run_submission_strengthening


def _write_processed_fixture(root: Path) -> None:
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "fixture",
                "raw_base_url": "https://example.test",
                "raw_files": [],
                "interval_limit": 96,
                "snapshot_record_count": 48,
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
                    {"name": "g1", "bus": "1", "cost": 1.0, "max_output": 30.0},
                    {"name": "g2", "bus": "2", "cost": 1.6, "max_output": 30.0},
                ],
                "line_ids": ["l1"],
                "ptdf_matrix": [[1.0, -1.0]],
                "line_limits": {"l1": 35.0},
            }
        ),
        encoding="utf-8",
    )
    records = []
    for index in range(48):
        base = 6.0 + 0.2 * index
        records.append(
            {
                "timestamp": index + 1,
                "record_id": f"20200101_p{index + 1:03d}",
                "features": {"f1": float(index), "f2": float(index % 6)},
                "net_bus_loads": {
                    "1": base + (0.4 if index % 5 == 0 else 0.0),
                    "2": base + 1.5 + (0.2 if index % 7 == 0 else 0.0),
                },
                "line_limits": {"l1": 35.0},
            }
        )
    (root / "preprocessed-snapshots.json").write_text(json.dumps(records), encoding="utf-8")


def test_submission_strengthening_runs_and_writes_output(tmp_path: Path) -> None:
    _write_processed_fixture(tmp_path)
    output_path = tmp_path / "strengthening.json"
    result = run_submission_strengthening(
        SubmissionStrengtheningConfig(
            processed_root=str(tmp_path),
            split_fractions=SplitFractions(train=0.5, calibration=0.2, validation=0.1),
            max_records=48,
            raw_upper_quantile_levels=(0.9, 0.95),
            fairness_validation_records=4,
            fairness_test_records=4,
            sensitivity_settings=(
                SelectionSensitivitySetting(
                    name="toy_setting",
                    operational_risk_alpha=0.1,
                    validation_window_size=2,
                    test_window_size=2,
                    lambda_grid=(0.0, 0.5, 1.0),
                ),
            ),
            mechanism_operational_risk_alpha=0.1,
            mechanism_validation_window_size=2,
            mechanism_test_window_size=2,
            output_path=str(output_path),
        )
    )
    assert output_path.exists()
    assert len(result.baseline_fairness) == 2
    assert len(result.selection_sensitivity_summaries) == 1
    assert result.selection_sensitivity_summaries[0].window_count >= 1
    assert len(result.failure_mechanism.top_feature_separations) >= 1
