from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .calibration import fit_buswise_conformal_bundle
from .data import NominalDataset, NominalSplits, SplitFractions, create_nominal_splits, load_processed_rts_gmlc_dataset
from .nominal_runner import DEFAULT_LAMBDA_GRID, DEFAULT_RESERVE_GRID
from .risk_control import PolicyAggregate, evaluate_policy_suite
from .selection import RobustSelectionResult, build_blocked_validation_buckets, build_shift_aware_validation_buckets, select_parameter_robustly
from .shift import StressTestSelectors, apply_shift_set, default_shift_specs, derive_stress_test_selectors


@dataclass(frozen=True)
class ShiftConditionEvaluation:
    condition_name: str
    family: str
    severity: str
    policy_results: tuple[PolicyAggregate, ...]


@dataclass(frozen=True)
class ValidationStrategyConfig:
    processed_root: str
    run_label: str = "run1"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    miscoverage_alpha: float = 0.1
    operational_risk_alpha: float = 0.05
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID + (1.25,)
    reserve_factor_grid: tuple[float, ...] = DEFAULT_RESERVE_GRID
    emergency_penalty_per_mw: float = 1000.0
    max_records: int | None = None
    max_validation_records: int | None = 96
    max_test_records: int | None = 96
    output_path: str | None = None
    top_k_buses: int = 5
    top_k_lines: int = 5
    validation_window_count: int = 4


@dataclass(frozen=True)
class StrategyEvaluation:
    strategy_name: str
    lambda_selection: RobustSelectionResult
    raw_lambda_selection: RobustSelectionResult
    reserve_selection: RobustSelectionResult
    nominal_policy_results: tuple[PolicyAggregate, ...]
    shifted_conditions: tuple[ShiftConditionEvaluation, ...]


@dataclass(frozen=True)
class ValidationStrategyResult:
    config: ValidationStrategyConfig
    dataset_summary: dict[str, object]
    split_summary: dict[str, int]
    selectors: StressTestSelectors
    strategy_results: tuple[StrategyEvaluation, ...]


def _slice_records(records: tuple, limit: int | None) -> tuple:
    if limit is None:
        return tuple(records)
    return tuple(records[:limit])


def run_validation_strategy_comparison(config: ValidationStrategyConfig) -> ValidationStrategyResult:
    dataset: NominalDataset = load_processed_rts_gmlc_dataset(
        config.processed_root,
        max_records=config.max_records,
    )
    splits: NominalSplits = create_nominal_splits(dataset.records, config.split_fractions)
    validation_records = _slice_records(splits.validation, config.max_validation_records)
    test_records = _slice_records(splits.test, config.max_test_records)
    bundle = fit_buswise_conformal_bundle(
        splits.train,
        splits.calibration,
        bus_ids=dataset.grid_case.buses,
        feature_keys=dataset.feature_keys,
        miscoverage_alpha=config.miscoverage_alpha,
    )
    selectors = derive_stress_test_selectors(
        splits.train,
        dataset.grid_case,
        top_k_buses=config.top_k_buses,
        top_k_lines=config.top_k_lines,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )

    strategy_bucket_sets = (
        ("single_window", build_blocked_validation_buckets(validation_records, window_count=1)),
        ("blocked_nominal", build_blocked_validation_buckets(validation_records, window_count=config.validation_window_count)),
        ("blocked_plus_shift", build_shift_aware_validation_buckets(validation_records, selectors, window_count=config.validation_window_count)),
    )
    strategy_results = []
    for strategy_name, validation_buckets in strategy_bucket_sets:
        lambda_selection = select_parameter_robustly(
            dataset.grid_case,
            bundle,
            validation_buckets=validation_buckets,
            candidate_values=config.lambda_grid,
            planner_kind="lambda",
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            strategy_name=strategy_name,
        )
        raw_lambda_selection = select_parameter_robustly(
            dataset.grid_case,
            bundle,
            validation_buckets=validation_buckets,
            candidate_values=config.lambda_grid,
            planner_kind="lambda_raw",
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            strategy_name=strategy_name,
        )
        reserve_selection = select_parameter_robustly(
            dataset.grid_case,
            bundle,
            validation_buckets=validation_buckets,
            candidate_values=config.reserve_factor_grid,
            planner_kind="reserve_factor",
            alpha=config.operational_risk_alpha,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
            strategy_name=strategy_name,
        )
        nominal_policy_results = evaluate_policy_suite(
            dataset.grid_case,
            bundle,
            test_records,
            selected_lambda=lambda_selection.selected_parameter_value,
            selected_raw_lambda=raw_lambda_selection.selected_parameter_value,
            selected_reserve_factor=reserve_selection.selected_parameter_value,
            emergency_penalty_per_mw=config.emergency_penalty_per_mw,
        )
        shifted_conditions = []
        for spec in default_shift_specs():
            shifted_records = apply_shift_set(test_records, spec, selectors)
            shifted_conditions.append(
                ShiftConditionEvaluation(
                    condition_name=spec.condition_name,
                    family=spec.family,
                    severity=spec.severity,
                    policy_results=evaluate_policy_suite(
                    dataset.grid_case,
                    bundle,
                    shifted_records,
                    selected_lambda=lambda_selection.selected_parameter_value,
                    selected_raw_lambda=raw_lambda_selection.selected_parameter_value,
                    selected_reserve_factor=reserve_selection.selected_parameter_value,
                    emergency_penalty_per_mw=config.emergency_penalty_per_mw,
                ),
                )
            )
        strategy_results.append(
            StrategyEvaluation(
                strategy_name=strategy_name,
                lambda_selection=lambda_selection,
                raw_lambda_selection=raw_lambda_selection,
                reserve_selection=reserve_selection,
                nominal_policy_results=nominal_policy_results,
                shifted_conditions=tuple(shifted_conditions),
            )
        )

    result = ValidationStrategyResult(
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
            "validation": len(validation_records),
            "test": len(test_records),
        },
        selectors=selectors,
        strategy_results=tuple(strategy_results),
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result

