from __future__ import annotations

import numpy as np

from conformal_dispatch.calibration import fit_buswise_conformal_bundle
from conformal_dispatch.data import SnapshotRecord
from conformal_dispatch.dispatch_eval import GridCase, Generator
from conformal_dispatch.robust_dispatch import build_train_cal_robust_scenario_library, solve_robust_dispatch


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


def _record(index: int, value_1: float, value_2: float) -> SnapshotRecord:
    return SnapshotRecord(
        timestamp=index,
        record_id=f"20200101_p{index:03d}",
        features={"f1": float(index), "f2": float(index + 1)},
        net_bus_loads={"1": value_1, "2": value_2},
        line_limits={"l1": 30.0},
    )


def test_build_train_cal_robust_scenario_library_returns_zero_sum_residuals() -> None:
    train = (
        _record(1, 2.0, 4.0),
        _record(2, 2.4, 4.1),
        _record(3, 2.8, 4.6),
        _record(4, 3.4, 4.8),
    )
    calibration = (
        _record(5, 4.4, 5.1),
        _record(6, 4.8, 5.7),
    )
    bundle = fit_buswise_conformal_bundle(
        train,
        calibration,
        bus_ids=("1", "2"),
        feature_keys=("f1", "f2"),
        miscoverage_alpha=0.1,
    )
    library = build_train_cal_robust_scenario_library(
        bundle,
        train + calibration,
        max_scenarios=3,
    )
    assert library.source_split == "train+cal"
    assert len(library.scenarios) >= 1
    for scenario in library.scenarios:
        assert abs(sum(scenario.net_load_perturbation)) <= 1e-9


def test_solve_robust_dispatch_returns_feasible_dispatch_on_simple_case() -> None:
    train = (
        _record(1, 2.0, 4.0),
        _record(2, 2.4, 4.1),
        _record(3, 2.8, 4.6),
        _record(4, 3.4, 4.8),
    )
    calibration = (
        _record(5, 4.4, 5.1),
        _record(6, 4.8, 5.7),
    )
    bundle = fit_buswise_conformal_bundle(
        train,
        calibration,
        bus_ids=("1", "2"),
        feature_keys=("f1", "f2"),
        miscoverage_alpha=0.1,
    )
    library = build_train_cal_robust_scenario_library(
        bundle,
        train + calibration,
        max_scenarios=2,
    )
    plan = solve_robust_dispatch(
        _grid(),
        point_forecast=np.asarray([4.0, 5.0], dtype=float),
        scenario_library=library,
        line_limit_overrides={"l1": 30.0},
    )
    assert plan.schedule_feasible
    assert len(plan.dispatch) == 2
