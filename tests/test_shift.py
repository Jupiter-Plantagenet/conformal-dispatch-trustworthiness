from __future__ import annotations

import numpy as np

from conformal_dispatch.data import SnapshotRecord
from conformal_dispatch.dispatch_eval import GridCase, Generator
from conformal_dispatch.shift import ShiftSpec, StressTestSelectors, apply_shift, derive_stress_test_selectors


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
        net_bus_loads={"1": value, "2": value + 2.0},
        line_limits={"l1": 30.0},
    )


def test_apply_shift_changes_selected_buses_and_lines() -> None:
    selectors = StressTestSelectors(load_bias_buses=("2",), critical_line_ids=("l1",))
    shifted = apply_shift(
        _record(1, 5.0),
        ShiftSpec(family="load_bias", severity="high", zonal_load_uplift=0.2, line_derate=0.1),
        selectors,
    )
    assert shifted.net_bus_loads["1"] == 5.0
    assert shifted.net_bus_loads["2"] == 8.4
    assert shifted.line_limits["l1"] == 27.0


def test_selector_derivation_is_deterministic() -> None:
    selectors = derive_stress_test_selectors(
        tuple(_record(index + 1, 4.0 + index) for index in range(6)),
        _grid(),
        top_k_buses=1,
        top_k_lines=1,
    )
    assert selectors.load_bias_buses == ("2",)
    assert selectors.critical_line_ids == ("l1",)
