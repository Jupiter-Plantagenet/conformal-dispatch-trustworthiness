from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .calibration import interval_diagnostics, fit_buswise_conformal_bundle, predict_point_net_load
from .data import NominalDataset, NominalSplits, SplitFractions, SnapshotRecord, create_nominal_splits, load_processed_rts_gmlc_dataset
from .nominal_runner import DEFAULT_LAMBDA_GRID, DEFAULT_RESERVE_GRID
from .risk_control import (
    CandidateEvaluation,
    evaluate_policy_suite,
    select_lambda_on_validation,
    select_raw_lambda_on_validation,
    select_reserve_factor_on_validation,
)
from .robust_dispatch import build_train_cal_robust_scenario_library
from .temporal_replication import _build_window_pairs


@dataclass(frozen=True)
class CalibrationAnalysisConfig:
    processed_root: str
    run_label: str = "analysis1"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    miscoverage_alpha: float = 0.1
    operational_risk_alpha: float = 0.05
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    reserve_factor_grid: tuple[float, ...] = DEFAULT_RESERVE_GRID
    robust_scenario_count: int = 8
    emergency_penalty_per_mw: float = 1000.0
    max_records: int | None = 4096
    validation_window_size: int = 64
    test_window_size: int = 64
    max_replications: int | None = None
    output_path: str | None = None


@dataclass(frozen=True)
class WindowCalibrationOperationalRecord:
    window_index: int
    validation_start_record_id: str
    validation_end_record_id: str
    test_start_record_id: str
    test_end_record_id: str
    validation_upper_coverage: float
    test_upper_coverage: float
    validation_mean_total_abs_error_mw: float
    test_mean_total_abs_error_mw: float
    validation_mean_calibrated_upper_margin_mw: float
    test_mean_calibrated_upper_margin_mw: float
    validation_min_lambda_violation_rate: float
    validation_min_raw_lambda_violation_rate: float
    selection_succeeded: bool
    selected_lambda: float | None
    selected_raw_lambda: float | None
    selected_reserve_factor: float | None
    point_test_violation_rate: float
    raw_risk_test_violation_rate: float | None
    conformal_risk_test_violation_rate: float | None
    robust_test_violation_rate: float


@dataclass(frozen=True)
class CalibrationAnalysisAggregate:
    cohort_name: str
    window_count: int
    mean_validation_upper_coverage: float
    mean_test_upper_coverage: float
    mean_validation_abs_error_mw: float
    mean_test_abs_error_mw: float
    mean_validation_min_lambda_violation_rate: float
    mean_point_test_violation_rate: float
    mean_raw_risk_test_violation_rate: float | None
    mean_conformal_risk_test_violation_rate: float | None
    mean_robust_test_violation_rate: float


@dataclass(frozen=True)
class CalibrationAnalysisResult:
    config: CalibrationAnalysisConfig
    dataset_summary: dict[str, object]
    split_summary: dict[str, int]
    window_records: tuple[WindowCalibrationOperationalRecord, ...]
    aggregates: tuple[CalibrationAnalysisAggregate, ...]


def _mean_total_abs_error(bundle, records: Sequence[SnapshotRecord]) -> float:
    totals = []
    for record in records:
        point = predict_point_net_load(bundle, record)
        realized = np.asarray([float(record.net_bus_loads[bus_id]) for bus_id in bundle.bus_ids], dtype=float)
        totals.append(float(np.sum(np.abs(point - realized))))
    return float(np.mean(np.asarray(totals, dtype=float)))


def _lookup_policy(policy_results, policy_name: str):
    for policy in policy_results:
        if policy.policy_name == policy_name:
            return policy
    raise KeyError(policy_name)


def _aggregate_records(
    cohort_name: str,
    records: Sequence[WindowCalibrationOperationalRecord],
) -> CalibrationAnalysisAggregate:
    if not records:
        return CalibrationAnalysisAggregate(
            cohort_name=cohort_name,
            window_count=0,
            mean_validation_upper_coverage=float("nan"),
            mean_test_upper_coverage=float("nan"),
            mean_validation_abs_error_mw=float("nan"),
            mean_test_abs_error_mw=float("nan"),
            mean_validation_min_lambda_violation_rate=float("nan"),
            mean_point_test_violation_rate=float("nan"),
            mean_raw_risk_test_violation_rate=None,
            mean_conformal_risk_test_violation_rate=None,
            mean_robust_test_violation_rate=float("nan"),
        )
    raw_values = [record.raw_risk_test_violation_rate for record in records if record.raw_risk_test_violation_rate is not None]
    conformal_values = [
        record.conformal_risk_test_violation_rate
        for record in records
        if record.conformal_risk_test_violation_rate is not None
    ]
    return CalibrationAnalysisAggregate(
        cohort_name=cohort_name,
        window_count=len(records),
        mean_validation_upper_coverage=float(np.mean([record.validation_upper_coverage for record in records])),
        mean_test_upper_coverage=float(np.mean([record.test_upper_coverage for record in records])),
        mean_validation_abs_error_mw=float(np.mean([record.validation_mean_total_abs_error_mw for record in records])),
        mean_test_abs_error_mw=float(np.mean([record.test_mean_total_abs_error_mw for record in records])),
        mean_validation_min_lambda_violation_rate=float(
            np.mean([record.validation_min_lambda_violation_rate for record in records])
        ),
        mean_point_test_violation_rate=float(np.mean([record.point_test_violation_rate for record in records])),
        mean_raw_risk_test_violation_rate=None if not raw_values else float(np.mean(raw_values)),
        mean_conformal_risk_test_violation_rate=None if not conformal_values else float(np.mean(conformal_values)),
        mean_robust_test_violation_rate=float(np.mean([record.robust_test_violation_rate for record in records])),
    )


def run_calibration_to_operations_analysis(config: CalibrationAnalysisConfig) -> CalibrationAnalysisResult:
    dataset: NominalDataset = load_processed_rts_gmlc_dataset(
        config.processed_root,
        max_records=config.max_records,
    )
    splits: NominalSplits = create_nominal_splits(dataset.records, config.split_fractions)
    heldout_records = tuple(splits.validation + splits.test)
    window_pairs = _build_window_pairs(
        heldout_records,
        validation_window_size=config.validation_window_size,
        test_window_size=config.test_window_size,
        max_replications=config.max_replications,
    )
    bundle = fit_buswise_conformal_bundle(
        splits.train,
        splits.calibration,
        bus_ids=dataset.grid_case.buses,
        feature_keys=dataset.feature_keys,
        miscoverage_alpha=config.miscoverage_alpha,
    )
    robust_scenario_library = build_train_cal_robust_scenario_library(
        bundle,
        splits.train + splits.calibration,
        max_scenarios=config.robust_scenario_count,
    )

    window_records: list[WindowCalibrationOperationalRecord] = []
    for window_index, (validation_records, test_records) in enumerate(window_pairs, start=1):
        validation_diag = interval_diagnostics(bundle, validation_records)
        test_diag = interval_diagnostics(bundle, test_records)
        selected_lambda, validation_lambda_curve = select_lambda_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_lambdas=config.lambda_grid,
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        selected_raw_lambda, validation_raw_lambda_curve = select_raw_lambda_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_lambdas=config.lambda_grid,
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        selected_reserve_factor, _ = select_reserve_factor_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_factors=config.reserve_factor_grid,
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )

        suite = evaluate_policy_suite(
            dataset.grid_case,
            bundle,
            test_records,
            selected_lambda=0.0 if selected_lambda is None else selected_lambda,
            selected_raw_lambda=selected_raw_lambda,
            selected_reserve_factor=selected_reserve_factor,
            robust_scenario_library=robust_scenario_library,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        point_policy = _lookup_policy(suite, "point dispatch")
        robust_policy = _lookup_policy(suite, "robust dispatch")
        raw_risk_policy = None if selected_raw_lambda is None else _lookup_policy(suite, "uncalibrated risk-budgeted dispatch")
        conformal_policy = None if selected_lambda is None else _lookup_policy(suite, "conformal risk-budgeted dispatch")

        window_records.append(
            WindowCalibrationOperationalRecord(
                window_index=window_index,
                validation_start_record_id=validation_records[0].record_id,
                validation_end_record_id=validation_records[-1].record_id,
                test_start_record_id=test_records[0].record_id,
                test_end_record_id=test_records[-1].record_id,
                validation_upper_coverage=validation_diag.empirical_upper_coverage,
                test_upper_coverage=test_diag.empirical_upper_coverage,
                validation_mean_total_abs_error_mw=_mean_total_abs_error(bundle, validation_records),
                test_mean_total_abs_error_mw=_mean_total_abs_error(bundle, test_records),
                validation_mean_calibrated_upper_margin_mw=validation_diag.mean_calibrated_upper_margin,
                test_mean_calibrated_upper_margin_mw=test_diag.mean_calibrated_upper_margin,
                validation_min_lambda_violation_rate=float(
                    min(candidate.violation_rate for candidate in validation_lambda_curve)
                ),
                validation_min_raw_lambda_violation_rate=float(
                    min(candidate.violation_rate for candidate in validation_raw_lambda_curve)
                ),
                selection_succeeded=selected_lambda is not None,
                selected_lambda=selected_lambda,
                selected_raw_lambda=selected_raw_lambda,
                selected_reserve_factor=selected_reserve_factor,
                point_test_violation_rate=point_policy.violation_rate,
                raw_risk_test_violation_rate=None if raw_risk_policy is None else raw_risk_policy.violation_rate,
                conformal_risk_test_violation_rate=None if conformal_policy is None else conformal_policy.violation_rate,
                robust_test_violation_rate=robust_policy.violation_rate,
            )
        )

    successful = [record for record in window_records if record.selection_succeeded]
    failed = [record for record in window_records if not record.selection_succeeded]
    result = CalibrationAnalysisResult(
        config=config,
        dataset_summary={
            "source": dataset.metadata.source,
            "snapshot_record_count": len(dataset.records),
            "bus_count": len(dataset.grid_case.buses),
            "generator_count": len(dataset.grid_case.generators),
            "line_count": len(dataset.grid_case.line_ids),
            "feature_keys": dataset.feature_keys,
        },
        split_summary={
            "train": len(splits.train),
            "calibration": len(splits.calibration),
            "heldout": len(heldout_records),
        },
        window_records=tuple(window_records),
        aggregates=(
            _aggregate_records("all_windows", window_records),
            _aggregate_records("successful_selection", successful),
            _aggregate_records("failed_selection", failed),
        ),
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
