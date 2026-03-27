from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Sequence

from .calibration import BuswiseConformalBundle
from .data import SnapshotRecord
from .dispatch_eval import GridCase
from .risk_control import CandidateEvaluation, evaluate_candidate_grid
from .shift import StressTestSelectors, apply_shift_set, default_shift_specs


@dataclass(frozen=True)
class ValidationBucket:
    name: str
    records: tuple[SnapshotRecord, ...]
    role: str = "objective"


@dataclass(frozen=True)
class RobustSelectionCandidate:
    parameter_value: float
    objective_cost: float
    mean_bucket_cost: float
    max_violation_rate: float
    max_emergency_balance_mw: float
    worst_bucket_name: str
    feasible_under_risk_target: bool


@dataclass(frozen=True)
class RobustSelectionResult:
    strategy_name: str
    planner_kind: str
    selected_parameter_value: float
    all_candidates_infeasible: bool
    candidates: tuple[RobustSelectionCandidate, ...]


def build_blocked_validation_buckets(
    validation_records: Sequence[SnapshotRecord],
    *,
    window_count: int,
) -> tuple[ValidationBucket, ...]:
    if window_count <= 0:
        raise ValueError("window_count must be positive")
    if not validation_records:
        raise ValueError("validation_records must be non-empty")
    n_records = len(validation_records)
    window_size = ceil(n_records / window_count)
    buckets = []
    for window_index in range(window_count):
        start = window_index * window_size
        stop = min((window_index + 1) * window_size, n_records)
        if start >= n_records:
            break
        buckets.append(
            ValidationBucket(
                name=f"nominal_window_{window_index + 1}",
                records=tuple(validation_records[start:stop]),
                role="objective",
            )
        )
    return tuple(bucket for bucket in buckets if bucket.records)


def build_shift_aware_validation_buckets(
    validation_records: Sequence[SnapshotRecord],
    selectors: StressTestSelectors,
    *,
    window_count: int,
) -> tuple[ValidationBucket, ...]:
    nominal_buckets = list(build_blocked_validation_buckets(validation_records, window_count=window_count))
    for spec in default_shift_specs():
        if spec.severity != "high":
            continue
        nominal_buckets.append(
            ValidationBucket(
                name=spec.condition_name,
                records=apply_shift_set(validation_records, spec, selectors),
                role="constraint",
            )
        )
    return tuple(nominal_buckets)


def select_parameter_robustly(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    *,
    validation_buckets: Sequence[ValidationBucket],
    candidate_values: Sequence[float],
    planner_kind: str,
    alpha: float,
    emergency_penalty_per_mw: float,
    strategy_name: str,
) -> RobustSelectionResult:
    if not validation_buckets:
        raise ValueError("validation_buckets must be non-empty")
    if planner_kind not in {"lambda", "lambda_raw", "reserve_factor"}:
        raise ValueError("planner_kind must be 'lambda', 'lambda_raw', or 'reserve_factor'")

    bucket_curves: list[tuple[ValidationBucket, tuple[CandidateEvaluation, ...]]] = []
    for bucket in validation_buckets:
        bucket_curves.append(
            (
                bucket,
                evaluate_candidate_grid(
                    grid_case,
                    bundle,
                    bucket.records,
                    emergency_penalty_per_mw=emergency_penalty_per_mw,
                    candidate_values=candidate_values,
                    planner_kind=planner_kind,
                    alpha=alpha,
                ),
            )
        )

    candidates: list[RobustSelectionCandidate] = []
    for candidate_index, parameter_value in enumerate(candidate_values):
        bucket_stats = [(bucket, curve[candidate_index]) for bucket, curve in bucket_curves]
        objective_costs = [
            stat.mean_operational_cost
            for bucket, stat in bucket_stats
            if bucket.role == "objective"
        ]
        if not objective_costs:
            objective_costs = [stat.mean_operational_cost for _, stat in bucket_stats]
        worst_bucket, worst_stat = max(
            bucket_stats,
            key=lambda item: (
                item[1].violation_rate,
                item[1].mean_emergency_balance_mw,
                item[1].mean_operational_cost,
                item[0].name,
            ),
        )
        candidates.append(
            RobustSelectionCandidate(
                parameter_value=float(parameter_value),
                objective_cost=float(sum(objective_costs) / len(objective_costs)),
                mean_bucket_cost=float(
                    sum(stat.mean_operational_cost for _, stat in bucket_stats) / len(bucket_stats)
                ),
                max_violation_rate=float(max(stat.violation_rate for _, stat in bucket_stats)),
                max_emergency_balance_mw=float(max(stat.mean_emergency_balance_mw for _, stat in bucket_stats)),
                worst_bucket_name=worst_bucket.name,
                feasible_under_risk_target=all(stat.violation_rate <= alpha for _, stat in bucket_stats),
            )
        )

    feasible = [candidate for candidate in candidates if candidate.feasible_under_risk_target]
    if feasible:
        feasible.sort(
            key=lambda candidate: (
                candidate.objective_cost,
                candidate.max_violation_rate,
                candidate.parameter_value,
            )
        )
        selected = feasible[0]
        all_infeasible = False
    else:
        candidates.sort(
            key=lambda candidate: (
                candidate.max_violation_rate,
                candidate.max_emergency_balance_mw,
                candidate.objective_cost,
                candidate.parameter_value,
            )
        )
        selected = candidates[0]
        all_infeasible = True

    return RobustSelectionResult(
        strategy_name=strategy_name,
        planner_kind=planner_kind,
        selected_parameter_value=selected.parameter_value,
        all_candidates_infeasible=all_infeasible,
        candidates=tuple(candidates),
    )
