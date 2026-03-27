from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from .calibration import fit_buswise_conformal_bundle, interval_diagnostics
from .calibration_analysis import _mean_total_abs_error
from .data import NominalDataset, SplitFractions, SnapshotRecord, create_nominal_splits, load_processed_rts_gmlc_dataset
from .nominal_runner import DEFAULT_LAMBDA_GRID
from .risk_control import CandidateEvaluation, evaluate_candidate_grid, select_lambda_on_validation, select_raw_lambda_on_validation
from .temporal_replication import _build_window_pairs


def _record_date(record: SnapshotRecord) -> datetime:
    return datetime.strptime(record.record_id[:8], "%Y%m%d")


def _month_start_index(records: Sequence[SnapshotRecord], month: int) -> int:
    for index, record in enumerate(records):
        if _record_date(record).month == month:
            return index
    raise ValueError(f"no record found for month {month}")


@dataclass(frozen=True)
class CalendarBlockReplicationConfig:
    processed_root: str
    run_label: str = "calendar_blocks_v1"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    miscoverage_alpha: float = 0.1
    operational_risk_alpha: float = 0.05
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    emergency_penalty_per_mw: float = 1000.0
    block_start_months: tuple[int, ...] = (1, 3, 5, 7, 9, 11)
    block_length_records: int = 16384
    validation_window_size: int = 64
    test_window_size: int = 64
    max_windows_per_block: int | None = None
    output_path: str | None = None


@dataclass(frozen=True)
class CalendarBlockWindowRecord:
    block_label: str
    block_start_date: str
    block_end_date: str
    window_index: int
    validation_start_record_id: str
    validation_end_record_id: str
    test_start_record_id: str
    test_end_record_id: str
    validation_upper_coverage: float
    test_upper_coverage: float
    validation_mean_total_abs_error_mw: float
    test_mean_total_abs_error_mw: float
    validation_min_lambda_violation_rate: float
    validation_min_raw_lambda_violation_rate: float
    conformal_selection_succeeded: bool
    raw_selection_succeeded: bool
    selected_lambda: float | None
    selected_raw_lambda: float | None
    point_test_violation_rate: float
    raw_risk_test_violation_rate: float | None
    conformal_risk_test_violation_rate: float | None
    point_test_operating_cost: float
    raw_risk_test_operating_cost: float | None
    conformal_risk_test_operating_cost: float | None


@dataclass(frozen=True)
class CalendarBlockSummary:
    block_label: str
    start_month: int
    block_start_date: str
    block_end_date: str
    start_record_id: str
    end_record_id: str
    train_record_count: int
    calibration_record_count: int
    heldout_record_count: int
    window_count: int
    conformal_success_count: int
    raw_success_count: int
    conformal_success_rate: float
    raw_success_rate: float
    mean_validation_upper_coverage: float
    mean_test_upper_coverage: float
    mean_validation_min_lambda_violation_rate: float
    mean_validation_min_raw_lambda_violation_rate: float
    mean_point_test_violation_rate_all: float
    mean_point_test_violation_rate_successful_conformal: float | None
    mean_point_test_violation_rate_failed_conformal: float | None
    mean_conformal_risk_test_violation_rate_success: float | None
    mean_raw_risk_test_violation_rate_success: float | None


@dataclass(frozen=True)
class CalendarBlockOverallSummary:
    block_count: int
    total_window_count: int
    total_conformal_success_count: int
    total_raw_success_count: int
    blocks_with_zero_conformal_success: int
    blocks_with_any_misleading_success: int
    weighted_conformal_success_rate: float
    weighted_raw_success_rate: float
    mean_point_test_violation_rate_all: float
    mean_point_test_violation_rate_failed_conformal: float | None


@dataclass(frozen=True)
class CalendarBlockReplicationResult:
    config: CalendarBlockReplicationConfig
    dataset_summary: dict[str, object]
    block_summaries: tuple[CalendarBlockSummary, ...]
    overall_summary: CalendarBlockOverallSummary
    window_records: tuple[CalendarBlockWindowRecord, ...]


def _safe_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=float)))


def _single_candidate_metrics(
    dataset: NominalDataset,
    bundle,
    records: Sequence[SnapshotRecord],
    *,
    planner_kind: str,
    candidate_value: float,
    alpha: float,
    emergency_penalty_per_mw: float,
) -> CandidateEvaluation:
    return evaluate_candidate_grid(
        dataset.grid_case,
        bundle,
        records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=(candidate_value,),
        planner_kind=planner_kind,
        alpha=alpha,
    )[0]


def _summarize_block(
    block_label: str,
    start_month: int,
    block_records: Sequence[SnapshotRecord],
    train_count: int,
    calibration_count: int,
    heldout_count: int,
    window_records: Sequence[CalendarBlockWindowRecord],
) -> CalendarBlockSummary:
    conformal_successes = [record for record in window_records if record.conformal_selection_succeeded]
    conformal_failures = [record for record in window_records if not record.conformal_selection_succeeded]
    raw_successes = [record for record in window_records if record.raw_selection_succeeded]
    return CalendarBlockSummary(
        block_label=block_label,
        start_month=start_month,
        block_start_date=_record_date(block_records[0]).date().isoformat(),
        block_end_date=_record_date(block_records[-1]).date().isoformat(),
        start_record_id=block_records[0].record_id,
        end_record_id=block_records[-1].record_id,
        train_record_count=train_count,
        calibration_record_count=calibration_count,
        heldout_record_count=heldout_count,
        window_count=len(window_records),
        conformal_success_count=len(conformal_successes),
        raw_success_count=len(raw_successes),
        conformal_success_rate=len(conformal_successes) / len(window_records),
        raw_success_rate=len(raw_successes) / len(window_records),
        mean_validation_upper_coverage=float(np.mean([record.validation_upper_coverage for record in window_records])),
        mean_test_upper_coverage=float(np.mean([record.test_upper_coverage for record in window_records])),
        mean_validation_min_lambda_violation_rate=float(
            np.mean([record.validation_min_lambda_violation_rate for record in window_records])
        ),
        mean_validation_min_raw_lambda_violation_rate=float(
            np.mean([record.validation_min_raw_lambda_violation_rate for record in window_records])
        ),
        mean_point_test_violation_rate_all=float(np.mean([record.point_test_violation_rate for record in window_records])),
        mean_point_test_violation_rate_successful_conformal=_safe_mean(
            [record.point_test_violation_rate for record in conformal_successes]
        ),
        mean_point_test_violation_rate_failed_conformal=_safe_mean(
            [record.point_test_violation_rate for record in conformal_failures]
        ),
        mean_conformal_risk_test_violation_rate_success=_safe_mean(
            [
                float(record.conformal_risk_test_violation_rate)
                for record in conformal_successes
                if record.conformal_risk_test_violation_rate is not None
            ]
        ),
        mean_raw_risk_test_violation_rate_success=_safe_mean(
            [
                float(record.raw_risk_test_violation_rate)
                for record in raw_successes
                if record.raw_risk_test_violation_rate is not None
            ]
        ),
    )


def run_calendar_block_replication(config: CalendarBlockReplicationConfig) -> CalendarBlockReplicationResult:
    dataset: NominalDataset = load_processed_rts_gmlc_dataset(
        config.processed_root,
        require_full_archive=True,
        max_records=None,
    )
    ordered_records = tuple(sorted(dataset.records, key=lambda record: record.timestamp))
    all_window_records: list[CalendarBlockWindowRecord] = []
    block_summaries: list[CalendarBlockSummary] = []

    for start_month in config.block_start_months:
        start_index = _month_start_index(ordered_records, start_month)
        end_index = start_index + config.block_length_records
        if end_index > len(ordered_records):
            raise ValueError(
                f"block starting at month {start_month} with length {config.block_length_records} exceeds available records"
            )
        block_records = tuple(ordered_records[start_index:end_index])
        splits = create_nominal_splits(block_records, config.split_fractions)
        heldout_records = tuple(splits.validation + splits.test)
        window_pairs = _build_window_pairs(
            heldout_records,
            validation_window_size=config.validation_window_size,
            test_window_size=config.test_window_size,
            max_replications=config.max_windows_per_block,
        )
        bundle = fit_buswise_conformal_bundle(
            splits.train,
            splits.calibration,
            bus_ids=dataset.grid_case.buses,
            feature_keys=dataset.feature_keys,
            miscoverage_alpha=config.miscoverage_alpha,
        )

        block_label = f"{_record_date(block_records[0]).strftime('%Y-%m')}_start"
        block_window_records: list[CalendarBlockWindowRecord] = []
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
            point_policy = _single_candidate_metrics(
                dataset,
                bundle,
                test_records,
                planner_kind="lambda",
                candidate_value=0.0,
                alpha=config.operational_risk_alpha,
                emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            )
            raw_policy = None
            if selected_raw_lambda is not None:
                raw_policy = _single_candidate_metrics(
                    dataset,
                    bundle,
                    test_records,
                    planner_kind="lambda_raw",
                    candidate_value=selected_raw_lambda,
                    alpha=config.operational_risk_alpha,
                    emergency_penalty_per_mw=config.emergency_penalty_per_mw,
                )
            conformal_policy = None
            if selected_lambda is not None:
                conformal_policy = _single_candidate_metrics(
                    dataset,
                    bundle,
                    test_records,
                    planner_kind="lambda",
                    candidate_value=selected_lambda,
                    alpha=config.operational_risk_alpha,
                    emergency_penalty_per_mw=config.emergency_penalty_per_mw,
                )

            block_window_records.append(
                CalendarBlockWindowRecord(
                    block_label=block_label,
                    block_start_date=_record_date(block_records[0]).date().isoformat(),
                    block_end_date=_record_date(block_records[-1]).date().isoformat(),
                    window_index=window_index,
                    validation_start_record_id=validation_records[0].record_id,
                    validation_end_record_id=validation_records[-1].record_id,
                    test_start_record_id=test_records[0].record_id,
                    test_end_record_id=test_records[-1].record_id,
                    validation_upper_coverage=validation_diag.empirical_upper_coverage,
                    test_upper_coverage=test_diag.empirical_upper_coverage,
                    validation_mean_total_abs_error_mw=_mean_total_abs_error(bundle, validation_records),
                    test_mean_total_abs_error_mw=_mean_total_abs_error(bundle, test_records),
                    validation_min_lambda_violation_rate=float(
                        min(candidate.violation_rate for candidate in validation_lambda_curve)
                    ),
                    validation_min_raw_lambda_violation_rate=float(
                        min(candidate.violation_rate for candidate in validation_raw_lambda_curve)
                    ),
                    conformal_selection_succeeded=selected_lambda is not None,
                    raw_selection_succeeded=selected_raw_lambda is not None,
                    selected_lambda=selected_lambda,
                    selected_raw_lambda=selected_raw_lambda,
                    point_test_violation_rate=point_policy.violation_rate,
                    raw_risk_test_violation_rate=None
                    if selected_raw_lambda is None
                    else raw_policy.violation_rate,
                    conformal_risk_test_violation_rate=None
                    if selected_lambda is None
                    else conformal_policy.violation_rate,
                    point_test_operating_cost=point_policy.mean_operational_cost,
                    raw_risk_test_operating_cost=None
                    if selected_raw_lambda is None
                    else raw_policy.mean_operational_cost,
                    conformal_risk_test_operating_cost=None
                    if selected_lambda is None
                    else conformal_policy.mean_operational_cost,
                )
            )

        all_window_records.extend(block_window_records)
        block_summaries.append(
            _summarize_block(
                block_label,
                start_month,
                block_records,
                len(splits.train),
                len(splits.calibration),
                len(heldout_records),
                block_window_records,
            )
        )

    failed_point_values = [
        record.point_test_violation_rate for record in all_window_records if not record.conformal_selection_succeeded
    ]
    blocks_with_any_misleading_success = sum(
        1
        for summary in block_summaries
        if summary.mean_point_test_violation_rate_successful_conformal is not None
        and summary.mean_point_test_violation_rate_failed_conformal is not None
        and summary.mean_point_test_violation_rate_successful_conformal
        > summary.mean_point_test_violation_rate_failed_conformal
    )
    overall_summary = CalendarBlockOverallSummary(
        block_count=len(block_summaries),
        total_window_count=len(all_window_records),
        total_conformal_success_count=sum(summary.conformal_success_count for summary in block_summaries),
        total_raw_success_count=sum(summary.raw_success_count for summary in block_summaries),
        blocks_with_zero_conformal_success=sum(1 for summary in block_summaries if summary.conformal_success_count == 0),
        blocks_with_any_misleading_success=blocks_with_any_misleading_success,
        weighted_conformal_success_rate=float(
            np.mean([record.conformal_selection_succeeded for record in all_window_records])
        ),
        weighted_raw_success_rate=float(np.mean([record.raw_selection_succeeded for record in all_window_records])),
        mean_point_test_violation_rate_all=float(
            np.mean([record.point_test_violation_rate for record in all_window_records])
        ),
        mean_point_test_violation_rate_failed_conformal=_safe_mean(failed_point_values),
    )
    result = CalendarBlockReplicationResult(
        config=config,
        dataset_summary={
            "source": dataset.metadata.source,
            "snapshot_record_count": len(dataset.records),
            "bus_count": len(dataset.grid_case.buses),
            "generator_count": len(dataset.grid_case.generators),
            "line_count": len(dataset.grid_case.line_ids),
            "feature_keys": dataset.feature_keys,
        },
        block_summaries=tuple(block_summaries),
        overall_summary=overall_summary,
        window_records=tuple(all_window_records),
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
