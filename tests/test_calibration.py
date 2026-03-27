from __future__ import annotations

from conformal_dispatch.calibration import (
    fit_buswise_conformal_bundle,
    interval_diagnostics,
    predict_calibrated_upper_net_load,
    predict_point_net_load,
    predict_raw_upper_net_load,
)
from conformal_dispatch.data import SnapshotRecord


def _make_record(timestamp: int, value: float) -> SnapshotRecord:
    return SnapshotRecord(
        timestamp=timestamp,
        record_id=f"20200101_p{timestamp:03d}",
        features={"f1": float(timestamp), "f2": float(timestamp + 1)},
        net_bus_loads={"1": value, "2": value + 1.0},
        line_limits={"l1": 20.0},
    )


def test_calibrated_upper_bound_dominates_raw_upper() -> None:
    train = tuple(_make_record(index + 1, 2.0 + index) for index in range(5))
    calibration = tuple(_make_record(index + 6, 5.5 + index) for index in range(3))
    bundle = fit_buswise_conformal_bundle(
        train,
        calibration,
        bus_ids=("1", "2"),
        feature_keys=("f1", "f2"),
        miscoverage_alpha=0.1,
    )
    probe = _make_record(20, 8.0)
    point = predict_point_net_load(bundle, probe)
    raw_upper = predict_raw_upper_net_load(bundle, probe)
    calibrated_upper = predict_calibrated_upper_net_load(bundle, probe)
    assert point.shape == (2,)
    assert raw_upper.shape == (2,)
    assert calibrated_upper.shape == (2,)
    assert (calibrated_upper >= raw_upper).all()

    diagnostics = interval_diagnostics(bundle, calibration)
    assert 0.0 <= diagnostics.empirical_upper_coverage <= 1.0
    assert diagnostics.mean_calibrated_upper_margin >= diagnostics.mean_raw_upper_margin
