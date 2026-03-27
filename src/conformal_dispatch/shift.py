from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .calibration import BuswiseConformalBundle
from .data import SnapshotRecord
from .dispatch_eval import GridCase, evaluate_policy


@dataclass(frozen=True)
class ShiftSpec:
    family: str
    severity: str
    net_load_multiplier: float = 1.0
    zonal_load_uplift: float = 0.0
    line_derate: float = 0.0

    @property
    def condition_name(self) -> str:
        return f"{self.family}_{self.severity}"


@dataclass(frozen=True)
class StressTestSelectors:
    load_bias_buses: tuple[str, ...]
    critical_line_ids: tuple[str, ...]


def derive_stress_test_selectors(
    train_records: Sequence[SnapshotRecord],
    grid_case: GridCase,
    *,
    top_k_buses: int = 5,
    top_k_lines: int = 5,
    emergency_penalty_per_mw: float = 1000.0,
) -> StressTestSelectors:
    if not train_records:
        raise ValueError("train_records must be non-empty")
    bus_scores = {
        bus_id: float(np.mean([record.net_bus_loads[bus_id] for record in train_records]))
        for bus_id in grid_case.buses
    }
    ordered_buses = tuple(
        bus_id
        for bus_id, _ in sorted(
            bus_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_k_buses]
    )

    line_utilizations = {line_id: [] for line_id in grid_case.line_ids}
    for record in train_records:
        realized = tuple(float(record.net_bus_loads[bus_id]) for bus_id in grid_case.buses)
        oracle = evaluate_policy(
            grid_case,
            planned_net_load=realized,
            realized_net_load=realized,
            line_limit_overrides=record.line_limits,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        )
        if not oracle.evaluation.line_flows:
            continue
        for line_index, line_id in enumerate(grid_case.line_ids):
            limit = float(record.line_limits[line_id])
            utilization = 0.0 if limit <= 0 else abs(float(oracle.evaluation.line_flows[line_index])) / limit
            line_utilizations[line_id].append(utilization)
    line_scores = {
        line_id: (0.0 if not values else float(np.mean(values)))
        for line_id, values in line_utilizations.items()
    }
    ordered_lines = tuple(
        line_id
        for line_id, _ in sorted(
            line_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_k_lines]
    )
    return StressTestSelectors(
        load_bias_buses=ordered_buses,
        critical_line_ids=ordered_lines,
    )


def default_shift_specs() -> tuple[ShiftSpec, ...]:
    return (
        ShiftSpec(family="system_load_stress", severity="medium", net_load_multiplier=1.10),
        ShiftSpec(family="system_load_stress", severity="high", net_load_multiplier=1.20),
        ShiftSpec(family="load_bias", severity="medium", zonal_load_uplift=0.10),
        ShiftSpec(family="load_bias", severity="high", zonal_load_uplift=0.20),
        ShiftSpec(family="topology_derate", severity="medium", line_derate=0.15),
        ShiftSpec(family="topology_derate", severity="high", line_derate=0.25),
    )


def apply_shift(
    record: SnapshotRecord,
    spec: ShiftSpec,
    selectors: StressTestSelectors,
) -> SnapshotRecord:
    net_bus_loads = {str(key): float(value) for key, value in record.net_bus_loads.items()}
    line_limits = {str(key): float(value) for key, value in record.line_limits.items()}
    if spec.net_load_multiplier != 1.0:
        net_bus_loads = {
            bus_id: value * spec.net_load_multiplier
            for bus_id, value in net_bus_loads.items()
        }
    if spec.zonal_load_uplift > 0.0:
        for bus_id in selectors.load_bias_buses:
            if bus_id in net_bus_loads:
                net_bus_loads[bus_id] *= 1.0 + spec.zonal_load_uplift
    if spec.line_derate > 0.0:
        for line_id in selectors.critical_line_ids:
            if line_id in line_limits:
                line_limits[line_id] *= 1.0 - spec.line_derate
    return SnapshotRecord(
        timestamp=record.timestamp,
        record_id=f"{record.record_id}__{spec.condition_name}",
        features=dict(record.features),
        net_bus_loads=net_bus_loads,
        line_limits=line_limits,
    )


def apply_shift_set(
    records: Sequence[SnapshotRecord],
    spec: ShiftSpec,
    selectors: StressTestSelectors,
) -> tuple[SnapshotRecord, ...]:
    return tuple(apply_shift(record, spec, selectors) for record in records)
