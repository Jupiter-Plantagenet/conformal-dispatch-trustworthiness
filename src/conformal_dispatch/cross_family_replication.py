from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from .benchmark_data import (
    CopperplateCase,
    CopperplateCaseCollection,
    load_pglib_uc_ferc_copperplate_case_collection,
    load_rts_aggregated_copperplate_dataset,
)
from .calibration import fit_buswise_conformal_bundle, interval_diagnostics
from .calibration_analysis import _mean_total_abs_error
from .data import NominalDataset, SnapshotRecord, SplitFractions, create_nominal_splits
from .dispatch_eval import GridCase
from .nominal_runner import DEFAULT_LAMBDA_GRID, DEFAULT_RESERVE_GRID
from .risk_control import (
    CandidateEvaluation,
    evaluate_candidate_grid,
    select_lambda_on_validation,
    select_raw_lambda_on_validation,
    select_reserve_factor_on_validation,
)
from .temporal_replication import _build_window_pairs


def _record_date(record: SnapshotRecord) -> datetime:
    return datetime.strptime(record.record_id[:8], "%Y%m%d")


def _safe_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=float)))


def _case_sort_key(case: CopperplateCase) -> tuple[str, int, str]:
    variant_rank = {"lw": 0, "hw": 1}.get(case.variant, 99)
    return case.date_text, variant_rank, case.case_id


def _flatten_case_records(cases: Sequence[CopperplateCase]) -> tuple[SnapshotRecord, ...]:
    return tuple(record for case in cases for record in case.records)


def _single_candidate_metrics(
    grid_case: GridCase,
    bundle,
    records: Sequence[SnapshotRecord],
    *,
    planner_kind: str,
    candidate_value: float,
    alpha: float,
    emergency_penalty_per_mw: float,
) -> CandidateEvaluation:
    return evaluate_candidate_grid(
        grid_case,
        bundle,
        records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=(candidate_value,),
        planner_kind=planner_kind,
        alpha=alpha,
    )[0]


@dataclass(frozen=True)
class CrossFamilyReplicationConfig:
    rts_processed_root: str
    ferc_root: str
    run_label: str = "cross_family_v2"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    miscoverage_alpha: float = 0.1
    operational_risk_alpha: float = 0.05
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    reserve_factor_grid: tuple[float, ...] = DEFAULT_RESERVE_GRID
    emergency_penalty_per_mw: float = 1000.0
    temporal_validation_window_size: int = 24
    temporal_test_window_size: int = 24
    temporal_max_replications: int = 4
    quarter_start_months: tuple[int, ...] = (1, 4, 7, 10)
    quarter_validation_window_size: int = 24
    quarter_test_window_size: int = 24
    quarter_max_windows_per_block: int = 1
    output_path: str | None = None


@dataclass(frozen=True)
class CrossFamilyWindowRecord:
    family_name: str
    study_name: str
    block_label: str
    case_id: str | None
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
    validation_min_reserve_violation_rate: float
    conformal_selection_succeeded: bool
    raw_selection_succeeded: bool
    reserve_selection_succeeded: bool
    selected_lambda: float | None
    selected_raw_lambda: float | None
    selected_reserve_factor: float | None
    point_test_violation_rate: float
    reserve_test_violation_rate: float | None
    raw_upper_test_violation_rate: float
    raw_risk_test_violation_rate: float | None
    conformal_upper_test_violation_rate: float
    conformal_risk_test_violation_rate: float | None
    point_test_operating_cost: float
    reserve_test_operating_cost: float | None
    raw_upper_test_operating_cost: float
    raw_risk_test_operating_cost: float | None
    conformal_upper_test_operating_cost: float
    conformal_risk_test_operating_cost: float | None


@dataclass(frozen=True)
class CrossFamilyQuarterSummary:
    family_name: str
    block_label: str
    start_month: int
    start_record_id: str
    end_record_id: str
    record_count: int
    window_count: int
    conformal_success_count: int
    raw_success_count: int
    reserve_success_count: int
    conformal_success_rate: float
    raw_success_rate: float
    reserve_success_rate: float
    mean_validation_min_lambda_violation_rate: float
    mean_point_test_violation_rate_all: float
    mean_conformal_risk_test_violation_rate_success: float | None
    mean_raw_risk_test_violation_rate_success: float | None


@dataclass(frozen=True)
class CrossFamilyFamilySummary:
    family_name: str
    source: str
    snapshot_record_count: int
    temporal_window_count: int
    temporal_conformal_success_count: int
    temporal_raw_success_count: int
    temporal_reserve_success_count: int
    temporal_conformal_success_rate: float
    temporal_raw_success_rate: float
    temporal_reserve_success_rate: float
    temporal_mean_validation_min_lambda_violation_rate: float
    temporal_mean_point_test_violation_rate_all: float
    temporal_mean_point_test_violation_rate_failed_conformal: float | None
    temporal_mean_conformal_risk_test_violation_rate_success: float | None
    temporal_mean_raw_risk_test_violation_rate_success: float | None
    quarter_block_count: int
    quarter_blocks_with_zero_conformal_success: int
    quarter_mean_point_test_violation_rate_all: float
    quarter_mean_conformal_risk_test_violation_rate_success: float | None
    quarter_mean_raw_risk_test_violation_rate_success: float | None


@dataclass(frozen=True)
class CrossFamilyReplicationResult:
    config: CrossFamilyReplicationConfig
    family_summaries: tuple[CrossFamilyFamilySummary, ...]
    quarter_summaries: tuple[CrossFamilyQuarterSummary, ...]
    window_records: tuple[CrossFamilyWindowRecord, ...]


def _evaluate_window(
    grid_case: GridCase,
    bundle,
    validation_records: Sequence[SnapshotRecord],
    test_records: Sequence[SnapshotRecord],
    *,
    family_name: str,
    study_name: str,
    block_label: str,
    case_id: str | None,
    window_index: int,
    config: CrossFamilyReplicationConfig,
) -> CrossFamilyWindowRecord:
    validation_diag = interval_diagnostics(bundle, validation_records)
    test_diag = interval_diagnostics(bundle, test_records)
    selected_lambda, validation_lambda_curve = select_lambda_on_validation(
        grid_case,
        bundle,
        validation_records,
        candidate_lambdas=config.lambda_grid,
        alpha=config.operational_risk_alpha,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    selected_raw_lambda, validation_raw_lambda_curve = select_raw_lambda_on_validation(
        grid_case,
        bundle,
        validation_records,
        candidate_lambdas=config.lambda_grid,
        alpha=config.operational_risk_alpha,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    selected_reserve_factor, validation_reserve_curve = select_reserve_factor_on_validation(
        grid_case,
        bundle,
        validation_records,
        candidate_factors=config.reserve_factor_grid,
        alpha=config.operational_risk_alpha,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    point_policy = _single_candidate_metrics(
        grid_case,
        bundle,
        test_records,
        planner_kind="lambda",
        candidate_value=0.0,
        alpha=config.operational_risk_alpha,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    raw_upper_policy = _single_candidate_metrics(
        grid_case,
        bundle,
        test_records,
        planner_kind="lambda_raw",
        candidate_value=1.0,
        alpha=config.operational_risk_alpha,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    conformal_upper_policy = _single_candidate_metrics(
        grid_case,
        bundle,
        test_records,
        planner_kind="lambda",
        candidate_value=1.0,
        alpha=config.operational_risk_alpha,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    reserve_policy = None
    if selected_reserve_factor is not None:
        reserve_policy = _single_candidate_metrics(
            grid_case,
            bundle,
            test_records,
            planner_kind="reserve_factor",
            candidate_value=selected_reserve_factor,
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
    raw_policy = None
    if selected_raw_lambda is not None:
        raw_policy = _single_candidate_metrics(
            grid_case,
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
            grid_case,
            bundle,
            test_records,
            planner_kind="lambda",
            candidate_value=selected_lambda,
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
    return CrossFamilyWindowRecord(
        family_name=family_name,
        study_name=study_name,
        block_label=block_label,
        case_id=case_id,
        window_index=window_index,
        validation_start_record_id=validation_records[0].record_id,
        validation_end_record_id=validation_records[-1].record_id,
        test_start_record_id=test_records[0].record_id,
        test_end_record_id=test_records[-1].record_id,
        validation_upper_coverage=validation_diag.empirical_upper_coverage,
        test_upper_coverage=test_diag.empirical_upper_coverage,
        validation_mean_total_abs_error_mw=_mean_total_abs_error(bundle, validation_records),
        test_mean_total_abs_error_mw=_mean_total_abs_error(bundle, test_records),
        validation_min_lambda_violation_rate=float(min(candidate.violation_rate for candidate in validation_lambda_curve)),
        validation_min_raw_lambda_violation_rate=float(min(candidate.violation_rate for candidate in validation_raw_lambda_curve)),
        validation_min_reserve_violation_rate=float(min(candidate.violation_rate for candidate in validation_reserve_curve)),
        conformal_selection_succeeded=selected_lambda is not None,
        raw_selection_succeeded=selected_raw_lambda is not None,
        reserve_selection_succeeded=selected_reserve_factor is not None,
        selected_lambda=selected_lambda,
        selected_raw_lambda=selected_raw_lambda,
        selected_reserve_factor=selected_reserve_factor,
        point_test_violation_rate=point_policy.violation_rate,
        reserve_test_violation_rate=None if reserve_policy is None else reserve_policy.violation_rate,
        raw_upper_test_violation_rate=raw_upper_policy.violation_rate,
        raw_risk_test_violation_rate=None if raw_policy is None else raw_policy.violation_rate,
        conformal_upper_test_violation_rate=conformal_upper_policy.violation_rate,
        conformal_risk_test_violation_rate=None if conformal_policy is None else conformal_policy.violation_rate,
        point_test_operating_cost=point_policy.mean_operational_cost,
        reserve_test_operating_cost=None if reserve_policy is None else reserve_policy.mean_operational_cost,
        raw_upper_test_operating_cost=raw_upper_policy.mean_operational_cost,
        raw_risk_test_operating_cost=None if raw_policy is None else raw_policy.mean_operational_cost,
        conformal_upper_test_operating_cost=conformal_upper_policy.mean_operational_cost,
        conformal_risk_test_operating_cost=None if conformal_policy is None else conformal_policy.mean_operational_cost,
    )


def _quarter_windows(
    records: Sequence[SnapshotRecord],
    start_month: int,
) -> tuple[SnapshotRecord, ...]:
    months = {start_month, ((start_month + 1 - 1) % 12) + 1, ((start_month + 2 - 1) % 12) + 1}
    return tuple(record for record in records if _record_date(record).month in months)


def _split_cases(
    cases: Sequence[CopperplateCase],
    fractions: SplitFractions,
) -> tuple[tuple[CopperplateCase, ...], tuple[CopperplateCase, ...], tuple[CopperplateCase, ...]]:
    fractions.validate()
    ordered = tuple(sorted(cases, key=_case_sort_key))
    n_cases = len(ordered)
    if n_cases < 3:
        raise ValueError("need at least 3 cases for train/calibration/heldout case splits")
    n_train = max(1, int(n_cases * fractions.train))
    n_calibration = max(1, int(n_cases * fractions.calibration))
    if n_train + n_calibration >= n_cases:
        raise ValueError("split fractions leave no room for heldout cases")
    return (
        ordered[:n_train],
        ordered[n_train : n_train + n_calibration],
        ordered[n_train + n_calibration :],
    )


def _within_case_window_pair(
    case: CopperplateCase,
    *,
    validation_window_size: int,
    test_window_size: int,
) -> tuple[tuple[SnapshotRecord, ...], tuple[SnapshotRecord, ...]]:
    ordered = tuple(sorted(case.records, key=lambda record: record.timestamp))
    if validation_window_size < 1 or test_window_size < 1:
        raise ValueError("window sizes must be positive")
    if validation_window_size + test_window_size > len(ordered):
        raise ValueError(f"case {case.case_id} does not contain enough records for a validation/test split")
    validation_records = ordered[:validation_window_size]
    test_records = ordered[-test_window_size:]
    return validation_records, test_records


def _summarize_quarter(
    family_name: str,
    start_month: int,
    block_records: Sequence[SnapshotRecord],
    window_records: Sequence[CrossFamilyWindowRecord],
) -> CrossFamilyQuarterSummary:
    conformal_successes = [record for record in window_records if record.conformal_selection_succeeded]
    raw_successes = [record for record in window_records if record.raw_selection_succeeded]
    reserve_successes = [record for record in window_records if record.reserve_selection_succeeded]
    return CrossFamilyQuarterSummary(
        family_name=family_name,
        block_label=f"{family_name}_Q{((start_month - 1) // 3) + 1}",
        start_month=start_month,
        start_record_id=block_records[0].record_id,
        end_record_id=block_records[-1].record_id,
        record_count=len(block_records),
        window_count=len(window_records),
        conformal_success_count=len(conformal_successes),
        raw_success_count=len(raw_successes),
        reserve_success_count=len(reserve_successes),
        conformal_success_rate=len(conformal_successes) / len(window_records),
        raw_success_rate=len(raw_successes) / len(window_records),
        reserve_success_rate=len(reserve_successes) / len(window_records),
        mean_validation_min_lambda_violation_rate=float(np.mean([record.validation_min_lambda_violation_rate for record in window_records])),
        mean_point_test_violation_rate_all=float(np.mean([record.point_test_violation_rate for record in window_records])),
        mean_conformal_risk_test_violation_rate_success=_safe_mean(
            [float(record.conformal_risk_test_violation_rate) for record in conformal_successes if record.conformal_risk_test_violation_rate is not None]
        ),
        mean_raw_risk_test_violation_rate_success=_safe_mean(
            [float(record.raw_risk_test_violation_rate) for record in raw_successes if record.raw_risk_test_violation_rate is not None]
        ),
    )


def _summarize_family(
    family_name: str,
    *,
    source: str,
    snapshot_record_count: int,
    temporal_records: Sequence[CrossFamilyWindowRecord],
    quarter_summaries: Sequence[CrossFamilyQuarterSummary],
) -> CrossFamilyFamilySummary:
    temporal_failures = [record for record in temporal_records if not record.conformal_selection_succeeded]
    temporal_successes = [record for record in temporal_records if record.conformal_selection_succeeded]
    raw_successes = [record for record in temporal_records if record.raw_selection_succeeded]
    reserve_successes = [record for record in temporal_records if record.reserve_selection_succeeded]
    return CrossFamilyFamilySummary(
        family_name=family_name,
        source=source,
        snapshot_record_count=snapshot_record_count,
        temporal_window_count=len(temporal_records),
        temporal_conformal_success_count=len(temporal_successes),
        temporal_raw_success_count=len(raw_successes),
        temporal_reserve_success_count=len(reserve_successes),
        temporal_conformal_success_rate=len(temporal_successes) / len(temporal_records),
        temporal_raw_success_rate=len(raw_successes) / len(temporal_records),
        temporal_reserve_success_rate=len(reserve_successes) / len(temporal_records),
        temporal_mean_validation_min_lambda_violation_rate=float(np.mean([record.validation_min_lambda_violation_rate for record in temporal_records])),
        temporal_mean_point_test_violation_rate_all=float(np.mean([record.point_test_violation_rate for record in temporal_records])),
        temporal_mean_point_test_violation_rate_failed_conformal=_safe_mean([record.point_test_violation_rate for record in temporal_failures]),
        temporal_mean_conformal_risk_test_violation_rate_success=_safe_mean(
            [float(record.conformal_risk_test_violation_rate) for record in temporal_successes if record.conformal_risk_test_violation_rate is not None]
        ),
        temporal_mean_raw_risk_test_violation_rate_success=_safe_mean(
            [float(record.raw_risk_test_violation_rate) for record in raw_successes if record.raw_risk_test_violation_rate is not None]
        ),
        quarter_block_count=len(quarter_summaries),
        quarter_blocks_with_zero_conformal_success=sum(1 for summary in quarter_summaries if summary.conformal_success_count == 0),
        quarter_mean_point_test_violation_rate_all=float(np.mean([summary.mean_point_test_violation_rate_all for summary in quarter_summaries])),
        quarter_mean_conformal_risk_test_violation_rate_success=_safe_mean(
            [float(summary.mean_conformal_risk_test_violation_rate_success) for summary in quarter_summaries if summary.mean_conformal_risk_test_violation_rate_success is not None]
        ),
        quarter_mean_raw_risk_test_violation_rate_success=_safe_mean(
            [float(summary.mean_raw_risk_test_violation_rate_success) for summary in quarter_summaries if summary.mean_raw_risk_test_violation_rate_success is not None]
        ),
    )


def _run_static_dataset_family(
    dataset: NominalDataset,
    *,
    family_name: str,
    config: CrossFamilyReplicationConfig,
) -> tuple[CrossFamilyFamilySummary, tuple[CrossFamilyQuarterSummary, ...], tuple[CrossFamilyWindowRecord, ...]]:
    full_splits = create_nominal_splits(dataset.records, config.split_fractions)
    full_bundle = fit_buswise_conformal_bundle(
        full_splits.train,
        full_splits.calibration,
        bus_ids=dataset.grid_case.buses,
        feature_keys=dataset.feature_keys,
        miscoverage_alpha=config.miscoverage_alpha,
    )
    heldout_records = tuple(full_splits.validation + full_splits.test)
    temporal_pairs = _build_window_pairs(
        heldout_records,
        validation_window_size=config.temporal_validation_window_size,
        test_window_size=config.temporal_test_window_size,
        max_replications=config.temporal_max_replications,
    )
    temporal_records = tuple(
        _evaluate_window(
            dataset.grid_case,
            full_bundle,
            validation_records,
            test_records,
            family_name=family_name,
            study_name="temporal_replication",
            block_label=f"{family_name}_heldout",
            case_id=None,
            window_index=window_index,
            config=config,
        )
        for window_index, (validation_records, test_records) in enumerate(temporal_pairs, start=1)
    )

    quarter_records: list[CrossFamilyWindowRecord] = []
    quarter_summaries: list[CrossFamilyQuarterSummary] = []
    ordered_records = tuple(sorted(dataset.records, key=lambda record: record.timestamp))
    for start_month in config.quarter_start_months:
        block_records = _quarter_windows(ordered_records, start_month)
        if not block_records:
            continue
        splits = create_nominal_splits(block_records, config.split_fractions)
        bundle = fit_buswise_conformal_bundle(
            splits.train,
            splits.calibration,
            bus_ids=dataset.grid_case.buses,
            feature_keys=dataset.feature_keys,
            miscoverage_alpha=config.miscoverage_alpha,
        )
        heldout = tuple(splits.validation + splits.test)
        window_pairs = _build_window_pairs(
            heldout,
            validation_window_size=config.quarter_validation_window_size,
            test_window_size=config.quarter_test_window_size,
            max_replications=config.quarter_max_windows_per_block,
        )
        block_label = f"{family_name}_Q{((start_month - 1) // 3) + 1}"
        block_window_records = [
            _evaluate_window(
                dataset.grid_case,
                bundle,
                validation_records,
                test_records,
                family_name=family_name,
                study_name="quarter_block",
                block_label=block_label,
                case_id=None,
                window_index=window_index,
                config=config,
            )
            for window_index, (validation_records, test_records) in enumerate(window_pairs, start=1)
        ]
        quarter_records.extend(block_window_records)
        quarter_summaries.append(_summarize_quarter(family_name, start_month, block_records, block_window_records))

    family_summary = _summarize_family(
        family_name,
        source=dataset.metadata.source,
        snapshot_record_count=len(dataset.records),
        temporal_records=temporal_records,
        quarter_summaries=quarter_summaries,
    )
    return family_summary, tuple(quarter_summaries), tuple(temporal_records + tuple(quarter_records))


def _run_case_collection_family(
    collection: CopperplateCaseCollection,
    *,
    family_name: str,
    config: CrossFamilyReplicationConfig,
) -> tuple[CrossFamilyFamilySummary, tuple[CrossFamilyQuarterSummary, ...], tuple[CrossFamilyWindowRecord, ...]]:
    train_cases, calibration_cases, heldout_cases = _split_cases(collection.cases, config.split_fractions)
    bundle = fit_buswise_conformal_bundle(
        _flatten_case_records(train_cases),
        _flatten_case_records(calibration_cases),
        bus_ids=("system",),
        feature_keys=collection.feature_keys,
        miscoverage_alpha=config.miscoverage_alpha,
    )
    temporal_cases = tuple(heldout_cases[: config.temporal_max_replications]) if config.temporal_max_replications is not None else tuple(heldout_cases)
    temporal_records = tuple(
        _evaluate_window(
            case.grid_case,
            bundle,
            *_within_case_window_pair(
                case,
                validation_window_size=config.temporal_validation_window_size,
                test_window_size=config.temporal_test_window_size,
            ),
            family_name=family_name,
            study_name="temporal_replication",
            block_label=f"{family_name}_heldout",
            case_id=case.case_id,
            window_index=window_index,
            config=config,
        )
        for window_index, case in enumerate(temporal_cases, start=1)
    )

    quarter_records: list[CrossFamilyWindowRecord] = []
    quarter_summaries: list[CrossFamilyQuarterSummary] = []
    ordered_cases = tuple(sorted(collection.cases, key=_case_sort_key))
    for start_month in config.quarter_start_months:
        months = {start_month, ((start_month + 1 - 1) % 12) + 1, ((start_month + 2 - 1) % 12) + 1}
        block_cases = tuple(case for case in ordered_cases if int(case.date_text[4:6]) in months)
        if not block_cases:
            continue
        quarter_train_cases, quarter_calibration_cases, quarter_heldout_cases = _split_cases(block_cases, config.split_fractions)
        quarter_bundle = fit_buswise_conformal_bundle(
            _flatten_case_records(quarter_train_cases),
            _flatten_case_records(quarter_calibration_cases),
            bus_ids=("system",),
            feature_keys=collection.feature_keys,
            miscoverage_alpha=config.miscoverage_alpha,
        )
        eval_cases = (
            tuple(quarter_heldout_cases[: config.quarter_max_windows_per_block])
            if config.quarter_max_windows_per_block is not None
            else tuple(quarter_heldout_cases)
        )
        block_label = f"{family_name}_Q{((start_month - 1) // 3) + 1}"
        block_window_records = [
            _evaluate_window(
                case.grid_case,
                quarter_bundle,
                *_within_case_window_pair(
                    case,
                    validation_window_size=config.quarter_validation_window_size,
                    test_window_size=config.quarter_test_window_size,
                ),
                family_name=family_name,
                study_name="quarter_block",
                block_label=block_label,
                case_id=case.case_id,
                window_index=window_index,
                config=config,
            )
            for window_index, case in enumerate(eval_cases, start=1)
        ]
        quarter_records.extend(block_window_records)
        quarter_summaries.append(
            _summarize_quarter(
                family_name,
                start_month,
                _flatten_case_records(block_cases),
                block_window_records,
            )
        )

    family_summary = _summarize_family(
        family_name,
        source=collection.source,
        snapshot_record_count=len(_flatten_case_records(collection.cases)),
        temporal_records=temporal_records,
        quarter_summaries=quarter_summaries,
    )
    return family_summary, tuple(quarter_summaries), tuple(temporal_records + tuple(quarter_records))


def run_cross_family_replication(config: CrossFamilyReplicationConfig) -> CrossFamilyReplicationResult:
    rts_dataset = load_rts_aggregated_copperplate_dataset(config.rts_processed_root, require_full_archive=True)
    ferc_collection = load_pglib_uc_ferc_copperplate_case_collection(config.ferc_root)
    family_payloads = (
        _run_static_dataset_family(rts_dataset, family_name="rts_aggregated", config=config),
        _run_case_collection_family(ferc_collection, family_name="pglib_uc_ferc", config=config),
    )
    family_summaries = tuple(payload[0] for payload in family_payloads)
    quarter_summaries = tuple(summary for payload in family_payloads for summary in payload[1])
    window_records = tuple(record for payload in family_payloads for record in payload[2])
    result = CrossFamilyReplicationResult(
        config=config,
        family_summaries=family_summaries,
        quarter_summaries=quarter_summaries,
        window_records=window_records,
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
