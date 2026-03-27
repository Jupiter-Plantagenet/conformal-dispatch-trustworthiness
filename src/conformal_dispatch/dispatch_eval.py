from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linprog


REAL_TIME_UP_COST_MULTIPLIER = 10.0
REAL_TIME_DOWN_COST_MULTIPLIER = 1.0
EMERGENCY_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Generator:
    name: str
    bus: str
    cost: float
    max_output: float
    min_output: float = 0.0


@dataclass(frozen=True)
class GridCase:
    buses: tuple[str, ...]
    generators: tuple[Generator, ...]
    line_ids: tuple[str, ...]
    ptdf_matrix: np.ndarray
    line_limits: np.ndarray

    def __post_init__(self) -> None:
        if self.ptdf_matrix.shape != (len(self.line_ids), len(self.buses)):
            raise ValueError("ptdf_matrix must have shape (n_lines, n_buses)")
        if self.line_limits.shape != (len(self.line_ids),):
            raise ValueError("line_limits must have shape (n_lines,)")
        bus_set = set(self.buses)
        for generator in self.generators:
            if generator.bus not in bus_set:
                raise ValueError(f"generator bus {generator.bus!r} is not in buses")


@dataclass(frozen=True)
class DispatchPlan:
    dispatch: tuple[float, ...]
    schedule_feasible: bool
    solver_status: str


@dataclass(frozen=True)
class RedispatchEvaluation:
    schedule_cost: float
    redispatch_cost: float
    emergency_balance_mw: float
    operational_cost: float
    actual_dispatch: tuple[float, ...]
    line_flows: tuple[float, ...]
    feasible_without_emergency: bool
    solver_status: str


@dataclass(frozen=True)
class PolicyEvaluation:
    plan: DispatchPlan
    evaluation: RedispatchEvaluation


def _generator_incidence(grid_case: GridCase) -> np.ndarray:
    incidence = np.zeros((len(grid_case.buses), len(grid_case.generators)), dtype=float)
    bus_to_index = {bus_id: index for index, bus_id in enumerate(grid_case.buses)}
    for generator_index, generator in enumerate(grid_case.generators):
        incidence[bus_to_index[generator.bus], generator_index] = 1.0
    return incidence


def _minimum_dispatch_schedule(grid_case: GridCase) -> tuple[float, ...]:
    return tuple(float(generator.min_output) for generator in grid_case.generators)


def apply_line_limit_overrides(
    grid_case: GridCase,
    line_limit_overrides: Mapping[str, float] | None,
) -> GridCase:
    if not line_limit_overrides:
        return grid_case
    updated_limits = np.asarray(grid_case.line_limits, dtype=float).copy()
    line_index = {line_id: index for index, line_id in enumerate(grid_case.line_ids)}
    for line_id, value in line_limit_overrides.items():
        if line_id in line_index:
            updated_limits[line_index[line_id]] = float(value)
    return GridCase(
        buses=grid_case.buses,
        generators=grid_case.generators,
        line_ids=grid_case.line_ids,
        ptdf_matrix=grid_case.ptdf_matrix,
        line_limits=updated_limits,
    )


def solve_deterministic_dispatch(
    grid_case: GridCase,
    planned_net_load: Sequence[float],
    *,
    line_limit_overrides: Mapping[str, float] | None = None,
) -> DispatchPlan:
    active_grid = apply_line_limit_overrides(grid_case, line_limit_overrides)
    forecast = np.asarray(planned_net_load, dtype=float)
    if forecast.shape != (len(active_grid.buses),):
        raise ValueError("planned_net_load must have one entry per bus")

    incidence = _generator_incidence(active_grid)
    ptdf_generator = active_grid.ptdf_matrix @ incidence
    objective = np.asarray([generator.cost for generator in active_grid.generators], dtype=float)
    bounds = [
        (float(generator.min_output), float(generator.max_output))
        for generator in active_grid.generators
    ]
    equality_rows = [np.ones(len(active_grid.generators), dtype=float)]
    equality_rhs = [float(np.sum(forecast))]
    inequality_rows: list[np.ndarray] = []
    inequality_rhs: list[float] = []
    flow_load_term = active_grid.ptdf_matrix @ forecast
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


def evaluate_dispatch_with_ex_post_recourse(
    grid_case: GridCase,
    dispatch: Sequence[float],
    realized_net_load: Sequence[float],
    *,
    line_limit_overrides: Mapping[str, float] | None = None,
    emergency_penalty_per_mw: float,
) -> RedispatchEvaluation:
    active_grid = apply_line_limit_overrides(grid_case, line_limit_overrides)
    dispatch_vector = np.asarray(dispatch, dtype=float)
    if dispatch_vector.shape != (len(active_grid.generators),):
        raise ValueError("dispatch must have one entry per generator")
    realized = np.asarray(realized_net_load, dtype=float)
    if realized.shape != (len(active_grid.buses),):
        raise ValueError("realized_net_load must have one entry per bus")

    incidence = _generator_incidence(active_grid)
    generator_costs = np.asarray([generator.cost for generator in active_grid.generators], dtype=float)
    generator_mins = np.asarray([generator.min_output for generator in active_grid.generators], dtype=float)
    generator_maxs = np.asarray([generator.max_output for generator in active_grid.generators], dtype=float)
    n_generators = len(active_grid.generators)
    n_buses = len(active_grid.buses)
    ptdf_generator = active_grid.ptdf_matrix @ incidence
    schedule_cost = float(np.dot(dispatch_vector, generator_costs))

    objective = np.concatenate(
        (
            np.zeros(n_generators, dtype=float),
            REAL_TIME_UP_COST_MULTIPLIER * generator_costs,
            REAL_TIME_DOWN_COST_MULTIPLIER * generator_costs,
            np.full(n_buses, emergency_penalty_per_mw, dtype=float),
            np.full(n_buses, emergency_penalty_per_mw, dtype=float),
        )
    )
    equality_rows: list[np.ndarray] = []
    equality_rhs: list[float] = []
    for generator_index in range(n_generators):
        row = np.zeros(3 * n_generators + 2 * n_buses, dtype=float)
        row[generator_index] = 1.0
        row[n_generators + generator_index] = -1.0
        row[2 * n_generators + generator_index] = 1.0
        equality_rows.append(row)
        equality_rhs.append(float(dispatch_vector[generator_index]))

    balance_row = np.zeros(3 * n_generators + 2 * n_buses, dtype=float)
    balance_row[:n_generators] = 1.0
    balance_row[3 * n_generators : 3 * n_generators + n_buses] = 1.0
    balance_row[3 * n_generators + n_buses :] = -1.0
    equality_rows.append(balance_row)
    equality_rhs.append(float(np.sum(realized)))

    inequality_rows: list[np.ndarray] = []
    inequality_rhs: list[float] = []
    flow_load_term = active_grid.ptdf_matrix @ realized
    for line_index in range(len(active_grid.line_ids)):
        upper_row = np.zeros(3 * n_generators + 2 * n_buses, dtype=float)
        upper_row[:n_generators] = ptdf_generator[line_index]
        upper_row[3 * n_generators : 3 * n_generators + n_buses] = active_grid.ptdf_matrix[line_index]
        upper_row[3 * n_generators + n_buses :] = -active_grid.ptdf_matrix[line_index]
        inequality_rows.append(upper_row)
        inequality_rhs.append(float(active_grid.line_limits[line_index] + flow_load_term[line_index]))

        lower_row = -upper_row
        inequality_rows.append(lower_row)
        inequality_rhs.append(float(active_grid.line_limits[line_index] - flow_load_term[line_index]))

    bounds = (
        [(float(lower), float(upper)) for lower, upper in zip(generator_mins, generator_maxs)]
        + [(0.0, None)] * n_generators
        + [(0.0, None)] * n_generators
        + [(0.0, None)] * n_buses
        + [(0.0, None)] * n_buses
    )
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
        emergency_balance_mw = max(float(np.sum(np.abs(realized))), 1.0)
        operational_cost = schedule_cost + emergency_penalty_per_mw * emergency_balance_mw
        return RedispatchEvaluation(
            schedule_cost=schedule_cost,
            redispatch_cost=0.0,
            emergency_balance_mw=emergency_balance_mw,
            operational_cost=operational_cost,
            actual_dispatch=_minimum_dispatch_schedule(active_grid),
            line_flows=tuple(),
            feasible_without_emergency=False,
            solver_status=result.message,
        )

    actual_dispatch = np.asarray(result.x[:n_generators], dtype=float)
    upward_adjustment = np.asarray(result.x[n_generators : 2 * n_generators], dtype=float)
    downward_adjustment = np.asarray(result.x[2 * n_generators : 3 * n_generators], dtype=float)
    emergency_positive = np.asarray(result.x[3 * n_generators : 3 * n_generators + n_buses], dtype=float)
    emergency_negative = np.asarray(result.x[3 * n_generators + n_buses :], dtype=float)
    redispatch_cost = float(
        np.dot(REAL_TIME_UP_COST_MULTIPLIER * generator_costs, upward_adjustment)
        + np.dot(REAL_TIME_DOWN_COST_MULTIPLIER * generator_costs, downward_adjustment)
    )
    emergency_balance_mw = float(np.sum(emergency_positive) + np.sum(emergency_negative))
    operational_cost = schedule_cost + redispatch_cost + emergency_penalty_per_mw * emergency_balance_mw
    generation_by_bus = incidence @ actual_dispatch
    net_injection = generation_by_bus - realized + emergency_positive - emergency_negative
    line_flows = active_grid.ptdf_matrix @ net_injection
    return RedispatchEvaluation(
        schedule_cost=schedule_cost,
        redispatch_cost=redispatch_cost,
        emergency_balance_mw=emergency_balance_mw,
        operational_cost=operational_cost,
        actual_dispatch=tuple(float(value) for value in actual_dispatch),
        line_flows=tuple(float(value) for value in line_flows),
        feasible_without_emergency=emergency_balance_mw <= EMERGENCY_TOLERANCE,
        solver_status=result.message,
    )


def evaluate_policy(
    grid_case: GridCase,
    planned_net_load: Sequence[float],
    realized_net_load: Sequence[float],
    *,
    line_limit_overrides: Mapping[str, float] | None = None,
    emergency_penalty_per_mw: float = 1000.0,
) -> PolicyEvaluation:
    plan = solve_deterministic_dispatch(
        grid_case,
        planned_net_load,
        line_limit_overrides=line_limit_overrides,
    )
    evaluation = evaluate_dispatch_with_ex_post_recourse(
        grid_case,
        plan.dispatch,
        realized_net_load,
        line_limit_overrides=line_limit_overrides,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
    )
    return PolicyEvaluation(plan=plan, evaluation=evaluation)
