from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .calibration import fit_buswise_conformal_bundle
from .data import NominalDataset, NominalSplits, SplitFractions, SnapshotRecord, create_nominal_splits, load_processed_rts_gmlc_dataset
from .nominal_runner import DEFAULT_LAMBDA_GRID, DEFAULT_RESERVE_GRID
from .risk_control import NominalBenchmarkResult, PolicyAggregate, run_nominal_benchmark
from .robust_dispatch import build_train_cal_robust_scenario_library


@dataclass(frozen=True)
class TemporalReplicationConfig:
    processed_root: str
    run_label: str = "replication1"
    split_fractions: SplitFractions = SplitFractions(train=0.6, calibration=0.2, validation=0.1)
    miscoverage_alpha: float = 0.1
    operational_risk_alpha: float = 0.05
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    reserve_factor_grid: tuple[float, ...] = DEFAULT_RESERVE_GRID
    robust_scenario_count: int = 8
    emergency_penalty_per_mw: float = 1000.0
    max_records: int | None = 2048
    validation_window_size: int = 64
    test_window_size: int = 64
    max_replications: int | None = None
    output_path: str | None = None


@dataclass(frozen=True)
class TemporalWindowResult:
    window_index: int
    validation_start_record_id: str
    validation_end_record_id: str
    test_start_record_id: str
    test_end_record_id: str
    selection_succeeded: bool
    failure_reason: str | None
    selected_lambda: float | None
    selected_raw_lambda: float | None
    selected_reserve_factor: float | None
    upper_coverage: float
    policy_results: tuple[PolicyAggregate, ...]


@dataclass(frozen=True)
class PolicyReplicationAggregate:
    policy_name: str
    window_count: int
    mean_operational_cost: float
    std_operational_cost: float
    mean_violation_rate: float
    std_violation_rate: float
    mean_oracle_regret: float
    std_oracle_regret: float


@dataclass(frozen=True)
class TemporalReplicationResult:
    config: TemporalReplicationConfig
    dataset_summary: dict[str, object]
    split_summary: dict[str, int]
    replication_count: int
    successful_replications: int
    window_results: tuple[TemporalWindowResult, ...]
    aggregate_results: tuple[PolicyReplicationAggregate, ...]


def _build_window_pairs(
    heldout_records: Sequence[SnapshotRecord],
    *,
    validation_window_size: int,
    test_window_size: int,
    max_replications: int | None,
) -> tuple[tuple[tuple[SnapshotRecord, ...], tuple[SnapshotRecord, ...]], ...]:
    if validation_window_size < 1 or test_window_size < 1:
        raise ValueError("window sizes must be positive")
    window_span = validation_window_size + test_window_size
    pairs = []
    start = 0
    while start + window_span <= len(heldout_records):
        validation_records = tuple(heldout_records[start : start + validation_window_size])
        test_records = tuple(heldout_records[start + validation_window_size : start + window_span])
        pairs.append((validation_records, test_records))
        if max_replications is not None and len(pairs) >= max_replications:
            break
        start += window_span
    if not pairs:
        raise ValueError("heldout records do not contain enough data for a single validation/test window pair")
    return tuple(pairs)


def _aggregate_window_results(window_results: Sequence[TemporalWindowResult]) -> tuple[PolicyReplicationAggregate, ...]:
    by_policy: dict[str, list[PolicyAggregate]] = {}
    for window_result in window_results:
        for policy_result in window_result.policy_results:
            by_policy.setdefault(policy_result.policy_name, []).append(policy_result)
    aggregates = []
    for policy_name, values in by_policy.items():
        operational_cost = np.asarray([value.mean_operational_cost for value in values], dtype=float)
        violation_rate = np.asarray([value.violation_rate for value in values], dtype=float)
        oracle_regret = np.asarray([value.mean_oracle_regret for value in values], dtype=float)
        aggregates.append(
            PolicyReplicationAggregate(
                policy_name=policy_name,
                window_count=len(values),
                mean_operational_cost=float(np.mean(operational_cost)),
                std_operational_cost=float(np.std(operational_cost)),
                mean_violation_rate=float(np.mean(violation_rate)),
                std_violation_rate=float(np.std(violation_rate)),
                mean_oracle_regret=float(np.mean(oracle_regret)),
                std_oracle_regret=float(np.std(oracle_regret)),
            )
        )
    return tuple(sorted(aggregates, key=lambda aggregate: aggregate.policy_name))


def run_temporal_replication(config: TemporalReplicationConfig) -> TemporalReplicationResult:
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
    window_results: list[TemporalWindowResult] = []
    for window_index, (validation_records, test_records) in enumerate(window_pairs, start=1):
        try:
            benchmark: NominalBenchmarkResult = run_nominal_benchmark(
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
            window_results.append(
                TemporalWindowResult(
                    window_index=window_index,
                    validation_start_record_id=validation_records[0].record_id,
                    validation_end_record_id=validation_records[-1].record_id,
                    test_start_record_id=test_records[0].record_id,
                    test_end_record_id=test_records[-1].record_id,
                    selection_succeeded=True,
                    failure_reason=None,
                    selected_lambda=benchmark.selected_lambda,
                    selected_raw_lambda=benchmark.selected_raw_lambda,
                    selected_reserve_factor=benchmark.selected_reserve_factor,
                    upper_coverage=benchmark.upper_coverage,
                    policy_results=benchmark.policy_results,
                )
            )
        except ValueError as error:
            window_results.append(
                TemporalWindowResult(
                    window_index=window_index,
                    validation_start_record_id=validation_records[0].record_id,
                    validation_end_record_id=validation_records[-1].record_id,
                    test_start_record_id=test_records[0].record_id,
                    test_end_record_id=test_records[-1].record_id,
                    selection_succeeded=False,
                    failure_reason=str(error),
                    selected_lambda=None,
                    selected_raw_lambda=None,
                    selected_reserve_factor=None,
                    upper_coverage=float("nan"),
                    policy_results=tuple(),
                )
            )
    successful_replications = sum(1 for window_result in window_results if window_result.selection_succeeded)
    result = TemporalReplicationResult(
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
        replication_count=len(window_results),
        successful_replications=successful_replications,
        window_results=tuple(window_results),
        aggregate_results=_aggregate_window_results(window_results),
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
