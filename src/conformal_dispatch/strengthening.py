from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .calibration import fit_buswise_conformal_bundle, interval_diagnostics, predict_point_net_load
from .calibration_analysis import _mean_total_abs_error
from .data import NominalDataset, NominalSplits, SplitFractions, SnapshotRecord, create_nominal_splits, load_processed_rts_gmlc_dataset
from .nominal_runner import DEFAULT_LAMBDA_GRID, DEFAULT_RESERVE_GRID
from .risk_control import CandidateEvaluation, evaluate_candidate_grid, select_lambda_on_validation, select_raw_lambda_on_validation, select_reserve_factor_on_validation
from .shift import apply_shift_set, default_shift_specs, derive_stress_test_selectors
from .temporal_replication import _build_window_pairs


@dataclass(frozen=True)
class BaselineFairnessConditionResult:
    condition_name: str
    raw_risk_violation_rate: float | None
    raw_risk_operating_cost: float | None
    conformal_risk_violation_rate: float | None
    conformal_risk_operating_cost: float | None
    point_violation_rate: float
    point_operating_cost: float


@dataclass(frozen=True)
class BaselineFairnessResult:
    raw_upper_quantile_level: float
    selection_succeeded: bool
    failure_reason: str | None
    selected_lambda: float | None
    selected_raw_lambda: float | None
    selected_reserve_factor: float | None
    validation_upper_coverage: float
    nominal_test_upper_coverage: float
    validation_min_lambda_violation_rate: float
    validation_min_raw_lambda_violation_rate: float
    nominal_point_violation_rate: float
    nominal_raw_risk_violation_rate: float | None
    nominal_conformal_risk_violation_rate: float | None
    nominal_point_operating_cost: float
    nominal_raw_risk_operating_cost: float | None
    nominal_conformal_risk_operating_cost: float | None
    high_severity_conditions: tuple[BaselineFairnessConditionResult, ...]


@dataclass(frozen=True)
class SelectionSensitivitySetting:
    name: str
    operational_risk_alpha: float
    validation_window_size: int
    test_window_size: int
    lambda_grid: tuple[float, ...]


@dataclass(frozen=True)
class SelectionSensitivityWindowRecord:
    setting_name: str
    window_index: int
    selection_succeeded: bool
    selected_lambda: float | None
    selected_raw_lambda: float | None
    validation_upper_coverage: float
    test_upper_coverage: float
    validation_min_lambda_violation_rate: float
    validation_min_raw_lambda_violation_rate: float
    point_test_violation_rate: float
    point_test_operating_cost: float
    point_test_emergency_balance_mw: float
    raw_risk_test_violation_rate: float | None
    conformal_risk_test_violation_rate: float | None


@dataclass(frozen=True)
class SelectionSensitivitySummary:
    setting_name: str
    operational_risk_alpha: float
    validation_window_size: int
    test_window_size: int
    window_count: int
    success_count: int
    success_rate: float
    mean_validation_upper_coverage: float
    mean_test_upper_coverage: float
    mean_validation_min_lambda_violation_rate: float
    mean_validation_min_raw_lambda_violation_rate: float
    mean_point_test_violation_rate_all: float
    mean_point_test_violation_rate_success: float | None
    mean_point_test_violation_rate_failure: float | None
    mean_raw_risk_test_violation_rate_success: float | None
    mean_conformal_test_violation_rate_success: float | None


@dataclass(frozen=True)
class FailureMechanismWindowRecord:
    window_index: int
    selection_succeeded: bool
    selected_lambda: float | None
    validation_upper_coverage: float
    test_upper_coverage: float
    validation_mean_total_abs_error_mw: float
    test_mean_total_abs_error_mw: float
    validation_mean_signed_bias_mw: float
    test_mean_signed_bias_mw: float
    validation_mean_total_load_mw: float
    test_mean_total_load_mw: float
    validation_peak_total_load_mw: float
    test_peak_total_load_mw: float
    validation_mean_upper_margin_mw: float
    test_mean_upper_margin_mw: float
    validation_min_lambda_violation_rate: float
    validation_min_raw_lambda_violation_rate: float
    point_test_violation_rate: float
    point_test_operating_cost: float
    point_test_emergency_balance_mw: float
    point_test_oracle_regret: float


@dataclass(frozen=True)
class FeatureSeparation:
    feature_name: str
    success_mean: float | None
    failure_mean: float | None
    standardized_difference: float | None


@dataclass(frozen=True)
class FailureMechanismResult:
    operational_risk_alpha: float
    validation_window_size: int
    test_window_size: int
    window_records: tuple[FailureMechanismWindowRecord, ...]
    top_feature_separations: tuple[FeatureSeparation, ...]


@dataclass(frozen=True)
class SubmissionStrengtheningConfig:
    processed_root: str
    run_label: str = "strengthening1"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    max_records: int | None = 16384
    miscoverage_alpha: float = 0.1
    raw_upper_quantile_levels: tuple[float, ...] = (0.9, 0.95, 0.99)
    fairness_validation_records: int = 128
    fairness_test_records: int = 128
    fairness_operational_risk_alpha: float = 0.05
    fairness_lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    fairness_reserve_factor_grid: tuple[float, ...] = DEFAULT_RESERVE_GRID
    sensitivity_settings: tuple[SelectionSensitivitySetting, ...] = (
        SelectionSensitivitySetting(
            name="alpha_0.05_window_64",
            operational_risk_alpha=0.05,
            validation_window_size=64,
            test_window_size=64,
            lambda_grid=DEFAULT_LAMBDA_GRID,
        ),
        SelectionSensitivitySetting(
            name="alpha_0.05_window_128",
            operational_risk_alpha=0.05,
            validation_window_size=128,
            test_window_size=128,
            lambda_grid=DEFAULT_LAMBDA_GRID,
        ),
        SelectionSensitivitySetting(
            name="alpha_0.05_window_256",
            operational_risk_alpha=0.05,
            validation_window_size=256,
            test_window_size=256,
            lambda_grid=DEFAULT_LAMBDA_GRID,
        ),
        SelectionSensitivitySetting(
            name="alpha_0.10_window_128",
            operational_risk_alpha=0.10,
            validation_window_size=128,
            test_window_size=128,
            lambda_grid=DEFAULT_LAMBDA_GRID,
        ),
    )
    sensitivity_max_windows: int | None = None
    mechanism_operational_risk_alpha: float = 0.05
    mechanism_validation_window_size: int = 128
    mechanism_test_window_size: int = 128
    mechanism_max_windows: int | None = None
    robust_scenario_count: int = 8
    emergency_penalty_per_mw: float = 1000.0
    top_k_buses: int = 5
    top_k_lines: int = 5
    output_path: str | None = None


@dataclass(frozen=True)
class SubmissionStrengtheningResult:
    config: SubmissionStrengtheningConfig
    dataset_summary: dict[str, object]
    split_summary: dict[str, int]
    baseline_fairness: tuple[BaselineFairnessResult, ...]
    selection_sensitivity_summaries: tuple[SelectionSensitivitySummary, ...]
    selection_sensitivity_windows: tuple[SelectionSensitivityWindowRecord, ...]
    failure_mechanism: FailureMechanismResult


def _slice_records(records: Sequence[SnapshotRecord], limit: int | None) -> tuple[SnapshotRecord, ...]:
    if limit is None:
        return tuple(records)
    return tuple(records[:limit])


def _lookup_policy(policy_results, policy_name: str):
    for policy in policy_results:
        if policy.policy_name == policy_name:
            return policy
    raise KeyError(policy_name)


def _total_load_stats(bundle, records: Sequence[SnapshotRecord]) -> tuple[float, float]:
    totals = [
        float(sum(record.net_bus_loads[bus_id] for bus_id in bundle.bus_ids))
        for record in records
    ]
    return float(np.mean(totals)), float(np.max(totals))


def _mean_signed_bias(bundle, records: Sequence[SnapshotRecord]) -> float:
    totals = []
    for record in records:
        point = predict_point_net_load(bundle, record)
        realized = np.asarray([float(record.net_bus_loads[bus_id]) for bus_id in bundle.bus_ids], dtype=float)
        totals.append(float(np.sum(point - realized)))
    return float(np.mean(np.asarray(totals, dtype=float)))


def _point_test_metrics(grid_case, bundle, records, *, alpha: float, emergency_penalty_per_mw: float) -> CandidateEvaluation:
    return evaluate_candidate_grid(
        grid_case,
        bundle,
        records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=(0.0,),
        planner_kind="lambda",
        alpha=alpha,
    )[0]


def _single_candidate_metrics(
    grid_case,
    bundle,
    records,
    *,
    candidate_value: float,
    planner_kind: str,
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


def _selected_policy_triplet(
    grid_case,
    bundle,
    records,
    *,
    selected_lambda: float | None,
    selected_raw_lambda: float | None,
    alpha: float,
    emergency_penalty_per_mw: float,
) -> tuple[CandidateEvaluation, CandidateEvaluation | None, CandidateEvaluation | None]:
    point_test = _point_test_metrics(
        grid_case,
        bundle,
        records,
        alpha=alpha,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
    )
    raw_test = None
    conformal_test = None
    if selected_raw_lambda is not None:
        raw_test = _single_candidate_metrics(
            grid_case,
            bundle,
            records,
            candidate_value=selected_raw_lambda,
            planner_kind="lambda_raw",
            alpha=alpha,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        )
    if selected_lambda is not None:
        conformal_test = _single_candidate_metrics(
            grid_case,
            bundle,
            records,
            candidate_value=selected_lambda,
            planner_kind="lambda",
            alpha=alpha,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        )
    return point_test, raw_test, conformal_test


def _build_dataset_and_splits(config: SubmissionStrengtheningConfig) -> tuple[NominalDataset, NominalSplits]:
    dataset = load_processed_rts_gmlc_dataset(
        config.processed_root,
        max_records=config.max_records,
    )
    splits = create_nominal_splits(dataset.records, config.split_fractions)
    return dataset, splits


def _run_baseline_fairness(
    config: SubmissionStrengtheningConfig,
    dataset: NominalDataset,
    splits: NominalSplits,
) -> tuple[BaselineFairnessResult, ...]:
    validation_records = _slice_records(splits.validation, config.fairness_validation_records)
    test_records = _slice_records(splits.test, config.fairness_test_records)
    selectors = derive_stress_test_selectors(
        splits.train,
        dataset.grid_case,
        top_k_buses=config.top_k_buses,
        top_k_lines=config.top_k_lines,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    high_severity_specs = [spec for spec in default_shift_specs() if spec.severity == "high"]

    results: list[BaselineFairnessResult] = []
    for raw_upper_quantile_level in config.raw_upper_quantile_levels:
        bundle = fit_buswise_conformal_bundle(
            splits.train,
            splits.calibration,
            bus_ids=dataset.grid_case.buses,
            feature_keys=dataset.feature_keys,
            miscoverage_alpha=config.miscoverage_alpha,
            raw_upper_quantile_level=raw_upper_quantile_level,
        )
        validation_upper_coverage = interval_diagnostics(bundle, validation_records).empirical_upper_coverage
        selected_lambda, validation_lambda_curve = select_lambda_on_validation(
            dataset.grid_case,
            bundle,
            validation_records=validation_records,
            candidate_lambdas=config.fairness_lambda_grid,
            alpha=config.fairness_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        selected_raw_lambda, validation_raw_lambda_curve = select_raw_lambda_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_lambdas=config.fairness_lambda_grid,
            alpha=config.fairness_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        selected_reserve_factor, _ = select_reserve_factor_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_factors=config.fairness_reserve_factor_grid,
            alpha=config.fairness_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        selection_succeeded = selected_lambda is not None
        failure_reason = None if selection_succeeded else "no validation lambda satisfied the operational risk target"
        nominal_test_upper_coverage = interval_diagnostics(bundle, test_records).empirical_upper_coverage
        nominal_point, nominal_raw_risk, nominal_conformal = _selected_policy_triplet(
            dataset.grid_case,
            bundle,
            test_records,
            selected_lambda=selected_lambda,
            selected_raw_lambda=selected_raw_lambda,
            alpha=config.fairness_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )

        condition_results: list[BaselineFairnessConditionResult] = []
        for spec in high_severity_specs:
            shifted_records = apply_shift_set(test_records, spec, selectors)
            point_policy, raw_risk_policy, conformal_policy = _selected_policy_triplet(
                dataset.grid_case,
                bundle,
                shifted_records,
                selected_lambda=selected_lambda,
                selected_raw_lambda=selected_raw_lambda,
                alpha=config.fairness_operational_risk_alpha,
                emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            )
            condition_results.append(
                BaselineFairnessConditionResult(
                    condition_name=spec.condition_name,
                    raw_risk_violation_rate=None if raw_risk_policy is None else raw_risk_policy.violation_rate,
                    raw_risk_operating_cost=None if raw_risk_policy is None else raw_risk_policy.mean_operational_cost,
                    conformal_risk_violation_rate=None if conformal_policy is None else conformal_policy.violation_rate,
                    conformal_risk_operating_cost=None if conformal_policy is None else conformal_policy.mean_operational_cost,
                    point_violation_rate=point_policy.violation_rate,
                    point_operating_cost=point_policy.mean_operational_cost,
                )
            )

        results.append(
            BaselineFairnessResult(
                raw_upper_quantile_level=raw_upper_quantile_level,
                selection_succeeded=selection_succeeded,
                failure_reason=failure_reason,
                selected_lambda=selected_lambda,
                selected_raw_lambda=selected_raw_lambda,
                selected_reserve_factor=selected_reserve_factor,
                validation_upper_coverage=validation_upper_coverage,
                nominal_test_upper_coverage=nominal_test_upper_coverage,
                validation_min_lambda_violation_rate=float(min(item.violation_rate for item in validation_lambda_curve)),
                validation_min_raw_lambda_violation_rate=float(min(item.violation_rate for item in validation_raw_lambda_curve)),
                nominal_point_violation_rate=nominal_point.violation_rate,
                nominal_raw_risk_violation_rate=None if nominal_raw_risk is None else nominal_raw_risk.violation_rate,
                nominal_conformal_risk_violation_rate=None if nominal_conformal is None else nominal_conformal.violation_rate,
                nominal_point_operating_cost=nominal_point.mean_operational_cost,
                nominal_raw_risk_operating_cost=None if nominal_raw_risk is None else nominal_raw_risk.mean_operational_cost,
                nominal_conformal_risk_operating_cost=None if nominal_conformal is None else nominal_conformal.mean_operational_cost,
                high_severity_conditions=tuple(condition_results),
            )
        )
    return tuple(results)


def _run_selection_sensitivity(
    config: SubmissionStrengtheningConfig,
    dataset: NominalDataset,
    splits: NominalSplits,
) -> tuple[tuple[SelectionSensitivitySummary, ...], tuple[SelectionSensitivityWindowRecord, ...]]:
    heldout_records = tuple(splits.validation + splits.test)
    bundle = fit_buswise_conformal_bundle(
        splits.train,
        splits.calibration,
        bus_ids=dataset.grid_case.buses,
        feature_keys=dataset.feature_keys,
        miscoverage_alpha=config.miscoverage_alpha,
    )

    all_window_records: list[SelectionSensitivityWindowRecord] = []
    summaries: list[SelectionSensitivitySummary] = []
    for setting in config.sensitivity_settings:
        window_pairs = _build_window_pairs(
            heldout_records,
            validation_window_size=setting.validation_window_size,
            test_window_size=setting.test_window_size,
            max_replications=config.sensitivity_max_windows,
        )
        window_records: list[SelectionSensitivityWindowRecord] = []
        for window_index, (validation_records, test_records) in enumerate(window_pairs, start=1):
            validation_diag = interval_diagnostics(bundle, validation_records)
            test_diag = interval_diagnostics(bundle, test_records)
            selected_lambda, validation_lambda_curve = select_lambda_on_validation(
                dataset.grid_case,
                bundle,
                validation_records,
                candidate_lambdas=setting.lambda_grid,
                alpha=setting.operational_risk_alpha,
                emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            )
            selected_raw_lambda, validation_raw_lambda_curve = select_raw_lambda_on_validation(
                dataset.grid_case,
                bundle,
                validation_records,
                candidate_lambdas=setting.lambda_grid,
                alpha=setting.operational_risk_alpha,
                emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            )
            point_test = _point_test_metrics(
                dataset.grid_case,
                bundle,
                test_records,
                alpha=setting.operational_risk_alpha,
                emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            )
            raw_test = None
            conformal_test = None
            if selected_raw_lambda is not None:
                raw_test = _single_candidate_metrics(
                    dataset.grid_case,
                    bundle,
                    test_records,
                    candidate_value=selected_raw_lambda,
                    planner_kind="lambda_raw",
                    alpha=setting.operational_risk_alpha,
                    emergency_penalty_per_mw=config.emergency_penalty_per_mw,
                )
            if selected_lambda is not None:
                conformal_test = _single_candidate_metrics(
                    dataset.grid_case,
                    bundle,
                    test_records,
                    candidate_value=selected_lambda,
                    planner_kind="lambda",
                    alpha=setting.operational_risk_alpha,
                    emergency_penalty_per_mw=config.emergency_penalty_per_mw,
                )
            record = SelectionSensitivityWindowRecord(
                setting_name=setting.name,
                window_index=window_index,
                selection_succeeded=selected_lambda is not None,
                selected_lambda=selected_lambda,
                selected_raw_lambda=selected_raw_lambda,
                validation_upper_coverage=validation_diag.empirical_upper_coverage,
                test_upper_coverage=test_diag.empirical_upper_coverage,
                validation_min_lambda_violation_rate=float(min(item.violation_rate for item in validation_lambda_curve)),
                validation_min_raw_lambda_violation_rate=float(min(item.violation_rate for item in validation_raw_lambda_curve)),
                point_test_violation_rate=point_test.violation_rate,
                point_test_operating_cost=point_test.mean_operational_cost,
                point_test_emergency_balance_mw=point_test.mean_emergency_balance_mw,
                raw_risk_test_violation_rate=None if raw_test is None else raw_test.violation_rate,
                conformal_risk_test_violation_rate=None if conformal_test is None else conformal_test.violation_rate,
            )
            window_records.append(record)
            all_window_records.append(record)

        success = [record for record in window_records if record.selection_succeeded]
        failure = [record for record in window_records if not record.selection_succeeded]
        success_raw = [record.raw_risk_test_violation_rate for record in success if record.raw_risk_test_violation_rate is not None]
        success_conformal = [
            record.conformal_risk_test_violation_rate for record in success if record.conformal_risk_test_violation_rate is not None
        ]
        summaries.append(
            SelectionSensitivitySummary(
                setting_name=setting.name,
                operational_risk_alpha=setting.operational_risk_alpha,
                validation_window_size=setting.validation_window_size,
                test_window_size=setting.test_window_size,
                window_count=len(window_records),
                success_count=len(success),
                success_rate=float(len(success) / len(window_records)),
                mean_validation_upper_coverage=float(np.mean([record.validation_upper_coverage for record in window_records])),
                mean_test_upper_coverage=float(np.mean([record.test_upper_coverage for record in window_records])),
                mean_validation_min_lambda_violation_rate=float(
                    np.mean([record.validation_min_lambda_violation_rate for record in window_records])
                ),
                mean_validation_min_raw_lambda_violation_rate=float(
                    np.mean([record.validation_min_raw_lambda_violation_rate for record in window_records])
                ),
                mean_point_test_violation_rate_all=float(np.mean([record.point_test_violation_rate for record in window_records])),
                mean_point_test_violation_rate_success=None if not success else float(np.mean([record.point_test_violation_rate for record in success])),
                mean_point_test_violation_rate_failure=None if not failure else float(np.mean([record.point_test_violation_rate for record in failure])),
                mean_raw_risk_test_violation_rate_success=None if not success_raw else float(np.mean(success_raw)),
                mean_conformal_test_violation_rate_success=None if not success_conformal else float(np.mean(success_conformal)),
            )
        )
    return tuple(summaries), tuple(all_window_records)


def _top_feature_separations(records: Sequence[FailureMechanismWindowRecord], *, top_k: int = 8) -> tuple[FeatureSeparation, ...]:
    success = [record for record in records if record.selection_succeeded]
    failure = [record for record in records if not record.selection_succeeded]
    feature_names = [
        "validation_upper_coverage",
        "test_upper_coverage",
        "validation_mean_total_abs_error_mw",
        "test_mean_total_abs_error_mw",
        "validation_mean_signed_bias_mw",
        "test_mean_signed_bias_mw",
        "validation_mean_total_load_mw",
        "test_mean_total_load_mw",
        "validation_peak_total_load_mw",
        "test_peak_total_load_mw",
        "validation_mean_upper_margin_mw",
        "test_mean_upper_margin_mw",
        "validation_min_lambda_violation_rate",
        "validation_min_raw_lambda_violation_rate",
        "point_test_violation_rate",
        "point_test_operating_cost",
        "point_test_emergency_balance_mw",
        "point_test_oracle_regret",
    ]
    separations: list[FeatureSeparation] = []
    for feature_name in feature_names:
        success_values = np.asarray([getattr(record, feature_name) for record in success], dtype=float)
        failure_values = np.asarray([getattr(record, feature_name) for record in failure], dtype=float)
        if len(success_values) == 0 or len(failure_values) == 0:
            separations.append(
                FeatureSeparation(
                    feature_name=feature_name,
                    success_mean=None if len(success_values) == 0 else float(np.mean(success_values)),
                    failure_mean=None if len(failure_values) == 0 else float(np.mean(failure_values)),
                    standardized_difference=None,
                )
            )
            continue
        pooled = float(np.std(np.concatenate((success_values, failure_values)), ddof=0))
        standardized = None if pooled == 0.0 else float((np.mean(failure_values) - np.mean(success_values)) / pooled)
        separations.append(
            FeatureSeparation(
                feature_name=feature_name,
                success_mean=float(np.mean(success_values)),
                failure_mean=float(np.mean(failure_values)),
                standardized_difference=standardized,
            )
        )
    separations.sort(
        key=lambda item: (
            -1.0 if item.standardized_difference is None else -abs(item.standardized_difference),
            item.feature_name,
        )
    )
    return tuple(separations[:top_k])


def _run_failure_mechanism(
    config: SubmissionStrengtheningConfig,
    dataset: NominalDataset,
    splits: NominalSplits,
) -> FailureMechanismResult:
    heldout_records = tuple(splits.validation + splits.test)
    bundle = fit_buswise_conformal_bundle(
        splits.train,
        splits.calibration,
        bus_ids=dataset.grid_case.buses,
        feature_keys=dataset.feature_keys,
        miscoverage_alpha=config.miscoverage_alpha,
    )
    window_pairs = _build_window_pairs(
        heldout_records,
        validation_window_size=config.mechanism_validation_window_size,
        test_window_size=config.mechanism_test_window_size,
        max_replications=config.mechanism_max_windows,
    )
    window_records: list[FailureMechanismWindowRecord] = []
    for window_index, (validation_records, test_records) in enumerate(window_pairs, start=1):
        validation_diag = interval_diagnostics(bundle, validation_records)
        test_diag = interval_diagnostics(bundle, test_records)
        validation_load_mean, validation_load_peak = _total_load_stats(bundle, validation_records)
        test_load_mean, test_load_peak = _total_load_stats(bundle, test_records)
        selected_lambda, validation_lambda_curve = select_lambda_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_lambdas=DEFAULT_LAMBDA_GRID,
            alpha=config.mechanism_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        _, validation_raw_lambda_curve = select_raw_lambda_on_validation(
            dataset.grid_case,
            bundle,
            validation_records,
            candidate_lambdas=DEFAULT_LAMBDA_GRID,
            alpha=config.mechanism_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        point_test = _point_test_metrics(
            dataset.grid_case,
            bundle,
            test_records,
            alpha=config.mechanism_operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        window_records.append(
            FailureMechanismWindowRecord(
                window_index=window_index,
                selection_succeeded=selected_lambda is not None,
                selected_lambda=selected_lambda,
                validation_upper_coverage=validation_diag.empirical_upper_coverage,
                test_upper_coverage=test_diag.empirical_upper_coverage,
                validation_mean_total_abs_error_mw=_mean_total_abs_error(bundle, validation_records),
                test_mean_total_abs_error_mw=_mean_total_abs_error(bundle, test_records),
                validation_mean_signed_bias_mw=_mean_signed_bias(bundle, validation_records),
                test_mean_signed_bias_mw=_mean_signed_bias(bundle, test_records),
                validation_mean_total_load_mw=validation_load_mean,
                test_mean_total_load_mw=test_load_mean,
                validation_peak_total_load_mw=validation_load_peak,
                test_peak_total_load_mw=test_load_peak,
                validation_mean_upper_margin_mw=validation_diag.mean_calibrated_upper_margin,
                test_mean_upper_margin_mw=test_diag.mean_calibrated_upper_margin,
                validation_min_lambda_violation_rate=float(min(item.violation_rate for item in validation_lambda_curve)),
                validation_min_raw_lambda_violation_rate=float(min(item.violation_rate for item in validation_raw_lambda_curve)),
                point_test_violation_rate=point_test.violation_rate,
                point_test_operating_cost=point_test.mean_operational_cost,
                point_test_emergency_balance_mw=point_test.mean_emergency_balance_mw,
                point_test_oracle_regret=point_test.mean_oracle_regret,
            )
        )
    return FailureMechanismResult(
        operational_risk_alpha=config.mechanism_operational_risk_alpha,
        validation_window_size=config.mechanism_validation_window_size,
        test_window_size=config.mechanism_test_window_size,
        window_records=tuple(window_records),
        top_feature_separations=_top_feature_separations(window_records),
    )


def run_submission_strengthening(config: SubmissionStrengtheningConfig) -> SubmissionStrengtheningResult:
    dataset, splits = _build_dataset_and_splits(config)
    sensitivity_summaries, sensitivity_windows = _run_selection_sensitivity(config, dataset, splits)
    result = SubmissionStrengtheningResult(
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
            "validation": len(splits.validation),
            "test": len(splits.test),
        },
        baseline_fairness=_run_baseline_fairness(config, dataset, splits),
        selection_sensitivity_summaries=sensitivity_summaries,
        selection_sensitivity_windows=sensitivity_windows,
        failure_mechanism=_run_failure_mechanism(config, dataset, splits),
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
