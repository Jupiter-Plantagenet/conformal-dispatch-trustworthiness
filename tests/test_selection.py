from __future__ import annotations

import numpy as np

from conformal_dispatch.calibration import fit_buswise_conformal_bundle
from conformal_dispatch.data import SnapshotRecord
from conformal_dispatch.dispatch_eval import GridCase, Generator
from conformal_dispatch.selection import build_blocked_validation_buckets, select_parameter_robustly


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


def test_blocked_validation_buckets_cover_records() -> None:
    records = tuple(_record(index + 1, 3.0 + 0.1 * index) for index in range(10))
    buckets = build_blocked_validation_buckets(records, window_count=3)
    assert sum(len(bucket.records) for bucket in buckets) == len(records)
    assert len(buckets) == 3


def test_robust_selection_returns_candidate_value() -> None:
    train = tuple(_record(index + 1, 2.0 + 0.2 * index) for index in range(8))
    calibration = tuple(_record(index + 9, 3.2 + 0.2 * index) for index in range(4))
    validation = tuple(_record(index + 13, 4.0 + 0.4 * index) for index in range(4))
    bundle = fit_buswise_conformal_bundle(
        train,
        calibration,
        bus_ids=("1", "2"),
        feature_keys=("f1", "f2"),
        miscoverage_alpha=0.1,
    )
    result = select_parameter_robustly(
        _grid(),
        bundle,
        validation_buckets=build_blocked_validation_buckets(validation, window_count=2),
        candidate_values=(0.0, 0.5, 1.0),
        planner_kind="lambda",
        alpha=1.0,
        emergency_penalty_per_mw=1000.0,
        strategy_name="test",
    )
    assert result.selected_parameter_value in {0.0, 0.5, 1.0}
    assert len(result.candidates) == 3
