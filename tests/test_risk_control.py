from __future__ import annotations

import numpy as np

from conformal_dispatch.calibration import fit_buswise_conformal_bundle
from conformal_dispatch.data import SnapshotRecord
from conformal_dispatch.dispatch_eval import GridCase, Generator
from conformal_dispatch.risk_control import adjusted_load, reserve_factor_load, run_nominal_benchmark
from conformal_dispatch.robust_dispatch import build_train_cal_robust_scenario_library


def _grid() -> GridCase:
    return GridCase(
        buses=("1", "2"),
        generators=(
            Generator(name="g1", bus="1", cost=1.0, max_output=20.0),
            Generator(name="g2", bus="2", cost=1.5, max_output=20.0),
        ),
        line_ids=("l1",),
        ptdf_matrix=np.asarray([[1.0, -1.0]], dtype=float),
        line_limits=np.asarray([30.0], dtype=float),
    )


def _record(index: int, value: float) -> SnapshotRecord:
    return SnapshotRecord(
        timestamp=index,
        record_id=f"20200101_p{index:03d}",
        features={"f1": float(index), "f2": float(index + 1)},
        net_bus_loads={"1": value, "2": value + 1.0},
        line_limits={"l1": 30.0},
    )


def test_adjusted_and_reserve_load_are_more_conservative() -> None:
    point = np.asarray([5.0, 3.0], dtype=float)
    upper = np.asarray([7.0, 4.0], dtype=float)
    assert np.all(adjusted_load(point, upper, 0.5) >= point)
    assert np.all(reserve_factor_load(point, 0.1) >= point)


def test_nominal_benchmark_selects_a_lambda_and_returns_policy_results() -> None:
    train = tuple(_record(index + 1, 2.0 + 0.2 * index) for index in range(8))
    calibration = tuple(_record(index + 9, 3.2 + 0.2 * index) for index in range(4))
    validation = tuple(_record(index + 13, 4.0 + 0.4 * index) for index in range(4))
    test = tuple(_record(index + 17, 4.5 + 0.3 * index) for index in range(4))
    bundle = fit_buswise_conformal_bundle(
        train,
        calibration,
        bus_ids=("1", "2"),
        feature_keys=("f1", "f2"),
        miscoverage_alpha=0.1,
    )
    result = run_nominal_benchmark(
        _grid(),
        bundle,
        validation_records=validation,
        test_records=test,
        candidate_lambdas=(0.0, 0.5, 1.0),
        candidate_reserve_factors=(0.0, 0.1, 0.2),
        alpha=1.0,
        emergency_penalty_per_mw=1000.0,
    )
    assert result.selected_lambda is not None
    assert result.selected_raw_lambda is not None
    assert len(result.policy_results) == 6
    assert any(policy.policy_name == "conformal risk-budgeted dispatch" for policy in result.policy_results)
    assert any(policy.policy_name == "uncalibrated risk-budgeted dispatch" for policy in result.policy_results)


def test_nominal_benchmark_includes_robust_dispatch_when_library_is_provided() -> None:
    train = tuple(_record(index + 1, 2.0 + 0.2 * index) for index in range(8))
    calibration = tuple(_record(index + 9, 3.2 + 0.2 * index) for index in range(4))
    validation = tuple(_record(index + 13, 4.0 + 0.4 * index) for index in range(4))
    test = tuple(_record(index + 17, 4.5 + 0.3 * index) for index in range(4))
    bundle = fit_buswise_conformal_bundle(
        train,
        calibration,
        bus_ids=("1", "2"),
        feature_keys=("f1", "f2"),
        miscoverage_alpha=0.1,
    )
    robust_scenario_library = build_train_cal_robust_scenario_library(
        bundle,
        train + calibration,
        max_scenarios=3,
    )
    result = run_nominal_benchmark(
        _grid(),
        bundle,
        validation_records=validation,
        test_records=test,
        candidate_lambdas=(0.0, 0.5, 1.0),
        candidate_reserve_factors=(0.0, 0.1, 0.2),
        robust_scenario_library=robust_scenario_library,
        alpha=1.0,
        emergency_penalty_per_mw=1000.0,
    )
    assert len(result.policy_results) == 7
    assert any(policy.policy_name == "robust dispatch" for policy in result.policy_results)
