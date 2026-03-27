from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linprog

from .calibration import BuswiseConformalBundle, predict_point_net_load
from .data import SnapshotRecord
from .dispatch_eval import DispatchPlan, GridCase, apply_line_limit_overrides


@dataclass(frozen=True)
class RobustScenario:
    name: str
    net_load_perturbation: tuple[float, ...]


@dataclass(frozen=True)
class RobustScenarioLibrary:
    scenarios: tuple[RobustScenario, ...]
    source_record_ids: tuple[str, ...]
    source_split: str = "train+cal"
    balance_tolerance: float = 1e-9

    def validate(self, *, expected_shape: tuple[int, ...] | None = None) -> None:
        if not self.scenarios:
            raise ValueError("robust scenario library must contain at least one scenario")
        if self.source_split != "train+cal":
            raise ValueError("robust scenario library must come from train+cal only")
        if not self.source_record_ids:
            raise ValueError("robust scenario library must record source record ids")
        for scenario in self.scenarios:
            perturbation = np.asarray(scenario.net_load_perturbation, dtype=float)
            if expected_shape is not None and perturbation.shape != expected_shape:
                raise ValueError("robust scenario perturbations must match the point forecast shape")
            if abs(float(np.sum(perturbation))) > self.balance_tolerance:
                raise ValueError("robust scenario perturbations must be zero-sum")


def _minimum_dispatch_schedule(grid_case: GridCase) -> tuple[float, ...]:
    return tuple(float(generator.min_output) for generator in grid_case.generators)


def _generator_incidence(grid_case: GridCase) -> np.ndarray:
    incidence = np.zeros((len(grid_case.buses), len(grid_case.generators)), dtype=float)
    bus_to_index = {bus_id: index for index, bus_id in enumerate(grid_case.buses)}
    for generator_index, generator in enumerate(grid_case.generators):
        incidence[bus_to_index[generator.bus], generator_index] = 1.0
    return incidence


def _project_zero_sum(vector: Sequence[float]) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    return values - float(np.mean(values))


def build_train_cal_robust_scenario_library(
    bundle: BuswiseConformalBundle,
    reference_records: Sequence[SnapshotRecord],
    *,
    max_scenarios: int = 8,
    balance_tolerance: float = 1e-9,
) -> RobustScenarioLibrary:
    if max_scenarios < 1:
        raise ValueError("max_scenarios must be at least 1")
    if not reference_records:
        raise ValueError("reference_records must be non-empty")

    candidates: list[tuple[float, str, np.ndarray]] = []
    seen: set[tuple[float, ...]] = set()
    for record in reference_records:
        point_forecast = predict_point_net_load(bundle, record)
        realized = np.asarray([float(record.net_bus_loads[bus_id]) for bus_id in bundle.bus_ids], dtype=float)
        projected_residual = _project_zero_sum(realized - point_forecast)
        residual_norm = float(np.linalg.norm(projected_residual, ord=1))
        if residual_norm <= balance_tolerance:
            continue
        rounded_key = tuple(float(value) for value in np.round(projected_residual, 6))
        if rounded_key in seen:
            continue
        seen.add(rounded_key)
        candidates.append((residual_norm, record.record_id, projected_residual))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:max_scenarios]
    zero = np.zeros(len(bundle.bus_ids), dtype=float)
    scenarios = [RobustScenario(name="zero", net_load_perturbation=tuple(float(value) for value in zero))]
    source_ids = ["zero"]
    for index, (_, record_id, projected_residual) in enumerate(chosen, start=1):
        scenarios.append(
            RobustScenario(
                name=f"residual_{index}_{record_id}",
                net_load_perturbation=tuple(float(value) for value in projected_residual),
            )
        )
        source_ids.append(record_id)

    library = RobustScenarioLibrary(
        scenarios=tuple(scenarios),
        source_record_ids=tuple(source_ids),
        source_split="train+cal",
        balance_tolerance=balance_tolerance,
    )
    library.validate(expected_shape=(len(bundle.bus_ids),))
    return library


def solve_robust_dispatch(
    grid_case: GridCase,
    point_forecast: Sequence[float],
    scenario_library: RobustScenarioLibrary,
    *,
    line_limit_overrides: dict[str, float] | None = None,
) -> DispatchPlan:
    active_grid = apply_line_limit_overrides(grid_case, line_limit_overrides)
    forecast = np.asarray(point_forecast, dtype=float)
    if forecast.shape != (len(active_grid.buses),):
        raise ValueError("point_forecast must have one entry per bus")
    scenario_library.validate(expected_shape=forecast.shape)

    generator_incidence = _generator_incidence(active_grid)
    ptdf_generator = active_grid.ptdf_matrix @ generator_incidence
    objective = np.asarray([generator.cost for generator in active_grid.generators], dtype=float)
    bounds = [
        (float(generator.min_output), float(generator.max_output))
        for generator in active_grid.generators
    ]
    equality_rows = [np.ones(len(active_grid.generators), dtype=float)]
    equality_rhs = [float(np.sum(forecast))]
    inequality_rows: list[np.ndarray] = []
    inequality_rhs: list[float] = []

    for scenario in scenario_library.scenarios:
        perturbation = np.asarray(scenario.net_load_perturbation, dtype=float)
        net_load = forecast + perturbation
        flow_load_term = active_grid.ptdf_matrix @ net_load
        for line_index in range(len(active_grid.line_ids)):
            upper_row = ptdf_generator[line_index].copy()
            lower_row = -ptdf_generator[line_index].copy()
            inequality_rows.append(upper_row)
            inequality_rhs.append(float(active_grid.line_limits[line_index] + flow_load_term[line_index]))
            inequality_rows.append(lower_row)
            inequality_rhs.append(float(active_grid.line_limits[line_index] - flow_load_term[line_index]))

    result = linprog(
        c=objective,
        A_ub=np.vstack(inequality_rows) if inequality_rows else None,
        b_ub=np.asarray(inequality_rhs, dtype=float) if inequality_rhs else None,
        A_eq=np.vstack(equality_rows),
        b_eq=np.asarray(equality_rhs, dtype=float),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return DispatchPlan(
            dispatch=_minimum_dispatch_schedule(active_grid),
            schedule_feasible=False,
            solver_status=result.message,
        )
    return DispatchPlan(
        dispatch=tuple(float(value) for value in result.x),
        schedule_feasible=True,
        solver_status=result.message,
    )
