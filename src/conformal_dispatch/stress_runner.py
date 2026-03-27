from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .calibration import fit_buswise_conformal_bundle
from .data import NominalDataset, NominalSplits, SplitFractions, create_nominal_splits, load_processed_rts_gmlc_dataset
from .nominal_runner import DEFAULT_LAMBDA_GRID, DEFAULT_RESERVE_GRID
from .risk_control import CandidateEvaluation, NominalBenchmarkResult, PolicyAggregate, evaluate_policy_suite, run_nominal_benchmark
from .robust_dispatch import RobustScenarioLibrary, build_train_cal_robust_scenario_library
from .shift import ShiftSpec, StressTestSelectors, apply_shift_set, default_shift_specs, derive_stress_test_selectors


@dataclass(frozen=True)
class ShiftConditionEvaluation:
    condition_name: str
    family: str
    severity: str
    policy_results: tuple[PolicyAggregate, ...]


@dataclass(frozen=True)
class StressPrototypeConfig:
    processed_root: str
    run_label: str = "run1"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    miscoverage_alpha: float = 0.1
    operational_risk_alpha: float = 0.05
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    reserve_factor_grid: tuple[float, ...] = DEFAULT_RESERVE_GRID
    robust_scenario_count: int = 8
    emergency_penalty_per_mw: float = 1000.0
    max_records: int | None = None
    max_validation_records: int | None = 96
    max_test_records: int | None = 96
    output_path: str | None = None
    top_k_buses: int = 5
    top_k_lines: int = 5


@dataclass(frozen=True)
class StressPrototypeResult:
    config: StressPrototypeConfig
    dataset_summary: dict[str, object]
    split_summary: dict[str, int]
    selectors: StressTestSelectors
    nominal_benchmark: NominalBenchmarkResult
    shifted_conditions: tuple[ShiftConditionEvaluation, ...]


def _slice_records(records: tuple, limit: int | None) -> tuple:
    if limit is None:
        return tuple(records)
    return tuple(records[:limit])


def run_stress_prototype(config: StressPrototypeConfig) -> StressPrototypeResult:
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
    robust_scenario_library: RobustScenarioLibrary = build_train_cal_robust_scenario_library(
        bundle,
        splits.train + splits.calibration,
        max_scenarios=config.robust_scenario_count,
    )
    selectors = derive_stress_test_selectors(
        splits.train,
        dataset.grid_case,
        top_k_buses=config.top_k_buses,
        top_k_lines=config.top_k_lines,
        emergency_penalty_per_mw=config.emergency_penalty_per_mw,
    )
    nominal_benchmark = run_nominal_benchmark(
        dataset.grid_case,
        bundle,
        validation_records=validation_records,
        test_records=test_records,
        candidate_lambdas=config.lambda_grid,
        candidate_reserve_factors=config.reserve_factor_grid,
        robust_scenario_library=robust_scenario_library,
        alpha=config.operational_risk_alpha,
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
                    selected_lambda=float(nominal_benchmark.selected_lambda),
                    selected_raw_lambda=nominal_benchmark.selected_raw_lambda,
                    selected_reserve_factor=nominal_benchmark.selected_reserve_factor,
                    robust_scenario_library=robust_scenario_library,
                    emergency_penalty_per_mw=config.emergency_penalty_per_mw,
                ),
            )
        )
    result = StressPrototypeResult(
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
        nominal_benchmark=nominal_benchmark,
        shifted_conditions=tuple(shifted_conditions),
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
