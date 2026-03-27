from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .calibration import fit_buswise_conformal_bundle
from .data import NominalDataset, NominalSplits, SplitFractions, create_nominal_splits, load_processed_rts_gmlc_dataset
from .risk_control import NominalBenchmarkResult, run_nominal_benchmark
from .robust_dispatch import build_train_cal_robust_scenario_library


DEFAULT_LAMBDA_GRID = tuple(round(index * 0.1, 2) for index in range(11))
DEFAULT_RESERVE_GRID = tuple(round(index * 0.05, 2) for index in range(11))


@dataclass(frozen=True)
class NominalPrototypeConfig:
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
    max_validation_records: int | None = 64
    max_test_records: int | None = 64
    output_path: str | None = None


@dataclass(frozen=True)
class NominalPrototypeResult:
    config: NominalPrototypeConfig
    dataset_summary: dict[str, object]
    split_summary: dict[str, int]
    benchmark: NominalBenchmarkResult


def _slice_records(records: Sequence[object], limit: int | None) -> tuple[object, ...]:
    if limit is None:
        return tuple(records)
    return tuple(records[:limit])


def run_nominal_prototype(config: NominalPrototypeConfig) -> NominalPrototypeResult:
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
    robust_scenario_library = build_train_cal_robust_scenario_library(
        bundle,
        splits.train + splits.calibration,
        max_scenarios=config.robust_scenario_count,
    )
    benchmark = run_nominal_benchmark(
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
    result = NominalPrototypeResult(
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
        benchmark=benchmark,
    )
    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")
    return result
