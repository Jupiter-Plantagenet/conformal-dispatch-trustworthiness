from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .calibration import (
    BuswiseConformalBundle,
    interval_diagnostics,
    predict_calibrated_upper_net_load,
    predict_point_net_load,
    predict_raw_upper_net_load,
)
from .data import SnapshotRecord
from .dispatch_eval import GridCase, PolicyEvaluation, evaluate_dispatch_with_ex_post_recourse, evaluate_policy
from .robust_dispatch import RobustScenarioLibrary, solve_robust_dispatch


@dataclass(frozen=True)
class CandidateEvaluation:
    parameter_value: float
    mean_operational_cost: float
    violation_rate: float
    mean_emergency_balance_mw: float
    mean_oracle_regret: float
    tail_oracle_regret: float
    feasible_under_risk_target: bool


@dataclass(frozen=True)
class PolicyAggregate:
    policy_name: str
    record_count: int
    mean_operational_cost: float
    violation_rate: float
    mean_emergency_balance_mw: float
    mean_schedule_cost: float
    mean_redispatch_cost: float
    mean_oracle_regret: float
    tail_oracle_regret: float
    mean_conservatism_mw: float


@dataclass(frozen=True)
class NominalBenchmarkResult:
    selected_lambda: float | None
    selected_raw_lambda: float | None
    selected_reserve_factor: float | None
    policy_results: tuple[PolicyAggregate, ...]
    validation_lambda_curve: tuple[CandidateEvaluation, ...]
    validation_raw_lambda_curve: tuple[CandidateEvaluation, ...]
    validation_reserve_curve: tuple[CandidateEvaluation, ...]
    test_lambda_curve: tuple[CandidateEvaluation, ...]
    upper_coverage: float
    mean_raw_upper_margin: float
    mean_calibrated_upper_margin: float


def adjusted_load(
    point_forecast: Sequence[float],
    upper_calibrated: Sequence[float],
    inflation: float,
) -> np.ndarray:
    point = np.asarray(point_forecast, dtype=float)
    upper = np.asarray(upper_calibrated, dtype=float)
    return point + float(inflation) * (upper - point)


def reserve_factor_load(point_forecast: Sequence[float], reserve_factor: float) -> np.ndarray:
    point = np.asarray(point_forecast, dtype=float)
    return point + float(reserve_factor) * np.maximum(point, 0.0)


def _realized_net_load(bundle: BuswiseConformalBundle, record: SnapshotRecord) -> np.ndarray:
    return np.asarray([float(record.net_bus_loads[bus_id]) for bus_id in bundle.bus_ids], dtype=float)


def _oracle_evaluation(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    record: SnapshotRecord,
    *,
    emergency_penalty_per_mw: float,
) -> PolicyEvaluation:
    realized = _realized_net_load(bundle, record)
    return evaluate_policy(
        grid_case,
        planned_net_load=realized,
        realized_net_load=realized,
        line_limit_overrides=record.line_limits,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
    )


def _aggregate_policy_evaluations(
    policy_name: str,
    evaluations: Sequence[PolicyEvaluation],
    oracle_evaluations: Sequence[PolicyEvaluation],
    conservatism_mw: Sequence[float],
) -> PolicyAggregate:
    operating_costs = np.asarray([evaluation.evaluation.operational_cost for evaluation in evaluations], dtype=float)
    schedule_costs = np.asarray([evaluation.evaluation.schedule_cost for evaluation in evaluations], dtype=float)
    redispatch_costs = np.asarray([evaluation.evaluation.redispatch_cost for evaluation in evaluations], dtype=float)
    emergency_balance = np.asarray([evaluation.evaluation.emergency_balance_mw for evaluation in evaluations], dtype=float)
    oracle_costs = np.asarray([evaluation.evaluation.operational_cost for evaluation in oracle_evaluations], dtype=float)
    oracle_regret = np.maximum(0.0, operating_costs - oracle_costs)
    violations = np.asarray(
        [
            1.0
            if (
                not evaluation.plan.schedule_feasible
                or not evaluation.evaluation.feasible_without_emergency
            )
            else 0.0
            for evaluation in evaluations
        ],
        dtype=float,
    )
    return PolicyAggregate(
        policy_name=policy_name,
        record_count=len(evaluations),
        mean_operational_cost=float(np.mean(operating_costs)),
        violation_rate=float(np.mean(violations)),
        mean_emergency_balance_mw=float(np.mean(emergency_balance)),
        mean_schedule_cost=float(np.mean(schedule_costs)),
        mean_redispatch_cost=float(np.mean(redispatch_costs)),
        mean_oracle_regret=float(np.mean(oracle_regret)),
        tail_oracle_regret=float(np.quantile(oracle_regret, 0.95)),
        mean_conservatism_mw=float(np.mean(np.asarray(conservatism_mw, dtype=float))),
    )


def evaluate_candidate_grid(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    records: Sequence[SnapshotRecord],
    *,
    emergency_penalty_per_mw: float,
    candidate_values: Sequence[float],
    planner_kind: str,
    alpha: float,
) -> tuple[CandidateEvaluation, ...]:
    if planner_kind not in {"lambda", "lambda_raw", "reserve_factor"}:
        raise ValueError("planner_kind must be 'lambda', 'lambda_raw', or 'reserve_factor'")
    oracle_evaluations = [
        _oracle_evaluation(
            grid_case,
            bundle,
            record,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        )
        for record in records
    ]
    candidates: list[CandidateEvaluation] = []
    for candidate_value in candidate_values:
        policy_evaluations: list[PolicyEvaluation] = []
        for record in records:
            point_forecast = predict_point_net_load(bundle, record)
            if planner_kind == "lambda":
                planned_net_load = adjusted_load(
                    point_forecast,
                    predict_calibrated_upper_net_load(bundle, record),
                    candidate_value,
                )
            elif planner_kind == "lambda_raw":
                planned_net_load = adjusted_load(
                    point_forecast,
                    predict_raw_upper_net_load(bundle, record),
                    candidate_value,
                )
            else:
                planned_net_load = reserve_factor_load(point_forecast, candidate_value)
            policy_evaluations.append(
                evaluate_policy(
                    grid_case,
                    planned_net_load=planned_net_load,
                    realized_net_load=_realized_net_load(bundle, record),
                    line_limit_overrides=record.line_limits,
                    emergency_penalty_per_mw=emergency_penalty_per_mw,
                )
            )
        aggregate = _aggregate_policy_evaluations(
            policy_name=f"{planner_kind}:{candidate_value}",
            evaluations=policy_evaluations,
            oracle_evaluations=oracle_evaluations,
            conservatism_mw=[0.0] * len(policy_evaluations),
        )
        candidates.append(
            CandidateEvaluation(
                parameter_value=float(candidate_value),
                mean_operational_cost=aggregate.mean_operational_cost,
                violation_rate=aggregate.violation_rate,
                mean_emergency_balance_mw=aggregate.mean_emergency_balance_mw,
                mean_oracle_regret=aggregate.mean_oracle_regret,
                tail_oracle_regret=aggregate.tail_oracle_regret,
                feasible_under_risk_target=aggregate.violation_rate <= alpha,
            )
        )
    return tuple(candidates)


def select_lambda_on_validation(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    validation_records: Sequence[SnapshotRecord],
    *,
    candidate_lambdas: Sequence[float],
    alpha: float,
    emergency_penalty_per_mw: float,
) -> tuple[float | None, tuple[CandidateEvaluation, ...]]:
    curve = evaluate_candidate_grid(
        grid_case,
        bundle,
        validation_records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=candidate_lambdas,
        planner_kind="lambda",
        alpha=alpha,
    )
    feasible = [candidate for candidate in curve if candidate.feasible_under_risk_target]
    if not feasible:
        return None, curve
    feasible.sort(key=lambda candidate: (candidate.mean_operational_cost, candidate.parameter_value))
    return feasible[0].parameter_value, curve


def select_raw_lambda_on_validation(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    validation_records: Sequence[SnapshotRecord],
    *,
    candidate_lambdas: Sequence[float],
    alpha: float,
    emergency_penalty_per_mw: float,
) -> tuple[float | None, tuple[CandidateEvaluation, ...]]:
    curve = evaluate_candidate_grid(
        grid_case,
        bundle,
        validation_records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=candidate_lambdas,
        planner_kind="lambda_raw",
        alpha=alpha,
    )
    feasible = [candidate for candidate in curve if candidate.feasible_under_risk_target]
    if not feasible:
        return None, curve
    feasible.sort(key=lambda candidate: (candidate.mean_operational_cost, candidate.parameter_value))
    return feasible[0].parameter_value, curve


def select_reserve_factor_on_validation(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    validation_records: Sequence[SnapshotRecord],
    *,
    candidate_factors: Sequence[float],
    alpha: float,
    emergency_penalty_per_mw: float,
) -> tuple[float | None, tuple[CandidateEvaluation, ...]]:
    curve = evaluate_candidate_grid(
        grid_case,
        bundle,
        validation_records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=candidate_factors,
        planner_kind="reserve_factor",
        alpha=alpha,
    )
    feasible = [candidate for candidate in curve if candidate.feasible_under_risk_target]
    if not feasible:
        return None, curve
    feasible.sort(key=lambda candidate: (candidate.mean_operational_cost, candidate.parameter_value))
    return feasible[0].parameter_value, curve


def _run_policy(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    records: Sequence[SnapshotRecord],
    *,
    policy_name: str,
    emergency_penalty_per_mw: float,
    reserve_factor: float | None = None,
    inflation_lambda: float | None = None,
    raw_inflation_lambda: float | None = None,
    use_raw_upper: bool = False,
    use_calibrated_upper: bool = False,
) -> PolicyAggregate:
    policy_evaluations: list[PolicyEvaluation] = []
    oracle_evaluations: list[PolicyEvaluation] = []
    conservatism_values: list[float] = []
    for record in records:
        point_forecast = predict_point_net_load(bundle, record)
        if reserve_factor is not None:
            planned_net_load = reserve_factor_load(point_forecast, reserve_factor)
        elif inflation_lambda is not None:
            planned_net_load = adjusted_load(
                point_forecast,
                predict_calibrated_upper_net_load(bundle, record),
                inflation_lambda,
            )
        elif raw_inflation_lambda is not None:
            planned_net_load = adjusted_load(
                point_forecast,
                predict_raw_upper_net_load(bundle, record),
                raw_inflation_lambda,
            )
        elif use_raw_upper:
            planned_net_load = predict_raw_upper_net_load(bundle, record)
        elif use_calibrated_upper:
            planned_net_load = predict_calibrated_upper_net_load(bundle, record)
        else:
            planned_net_load = point_forecast
        realized = _realized_net_load(bundle, record)
        policy_evaluations.append(
            evaluate_policy(
                grid_case,
                planned_net_load=planned_net_load,
                realized_net_load=realized,
                line_limit_overrides=record.line_limits,
                emergency_penalty_per_mw=emergency_penalty_per_mw,
            )
        )
        oracle_evaluations.append(
            _oracle_evaluation(
                grid_case,
                bundle,
                record,
                emergency_penalty_per_mw=emergency_penalty_per_mw,
            )
        )
        conservatism_values.append(float(np.sum(planned_net_load - point_forecast)))
    return _aggregate_policy_evaluations(
        policy_name=policy_name,
        evaluations=policy_evaluations,
        oracle_evaluations=oracle_evaluations,
        conservatism_mw=conservatism_values,
    )


def _run_robust_policy(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    records: Sequence[SnapshotRecord],
    *,
    policy_name: str,
    scenario_library: RobustScenarioLibrary,
    emergency_penalty_per_mw: float,
) -> PolicyAggregate:
    policy_evaluations: list[PolicyEvaluation] = []
    oracle_evaluations: list[PolicyEvaluation] = []
    conservatism_values: list[float] = []
    for record in records:
        point_forecast = predict_point_net_load(bundle, record)
        plan = solve_robust_dispatch(
            grid_case,
            point_forecast,
            scenario_library,
            line_limit_overrides=dict(record.line_limits),
        )
        realized = _realized_net_load(bundle, record)
        evaluation = evaluate_dispatch_with_ex_post_recourse(
            grid_case,
            plan.dispatch,
            realized,
            line_limit_overrides=record.line_limits,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        )
        policy_evaluations.append(PolicyEvaluation(plan=plan, evaluation=evaluation))
        oracle_evaluations.append(
            _oracle_evaluation(
                grid_case,
                bundle,
                record,
                emergency_penalty_per_mw=emergency_penalty_per_mw,
            )
        )
        conservatism_values.append(
            float(np.sum(np.asarray(plan.dispatch, dtype=float)) - np.sum(point_forecast))
        )
    return _aggregate_policy_evaluations(
        policy_name=policy_name,
        evaluations=policy_evaluations,
        oracle_evaluations=oracle_evaluations,
        conservatism_mw=conservatism_values,
    )


def evaluate_policy_suite(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    records: Sequence[SnapshotRecord],
    *,
    selected_lambda: float,
    selected_raw_lambda: float | None,
    selected_reserve_factor: float | None,
    robust_scenario_library: RobustScenarioLibrary | None = None,
    emergency_penalty_per_mw: float = 1000.0,
) -> tuple[PolicyAggregate, ...]:
    policy_results = [
        _run_policy(
            grid_case,
            bundle,
            records,
            policy_name="point dispatch",
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        ),
        _run_policy(
            grid_case,
            bundle,
            records,
            policy_name="fixed reserve factor",
            reserve_factor=0.0 if selected_reserve_factor is None else selected_reserve_factor,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        ),
    ]
    if robust_scenario_library is not None:
        policy_results.append(
            _run_robust_policy(
                grid_case,
                bundle,
                records,
                policy_name="robust dispatch",
                scenario_library=robust_scenario_library,
                emergency_penalty_per_mw=emergency_penalty_per_mw,
            )
        )
    policy_results.extend(
        [
            _run_policy(
            grid_case,
            bundle,
            records,
            policy_name="uncalibrated upper-quantile dispatch",
            use_raw_upper=True,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        ),
        _run_policy(
            grid_case,
            bundle,
            records,
            policy_name="uncalibrated risk-budgeted dispatch",
            raw_inflation_lambda=0.0 if selected_raw_lambda is None else selected_raw_lambda,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        ),
        _run_policy(
            grid_case,
            bundle,
            records,
            policy_name="conformal upper-bound dispatch",
            use_calibrated_upper=True,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        ),
        _run_policy(
            grid_case,
            bundle,
            records,
            policy_name="conformal risk-budgeted dispatch",
            inflation_lambda=selected_lambda,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        ),
        ]
    )
    return tuple(policy_results)


def run_nominal_benchmark(
    grid_case: GridCase,
    bundle: BuswiseConformalBundle,
    *,
    validation_records: Sequence[SnapshotRecord],
    test_records: Sequence[SnapshotRecord],
    candidate_lambdas: Sequence[float],
    candidate_reserve_factors: Sequence[float],
    robust_scenario_library: RobustScenarioLibrary | None = None,
    alpha: float = 0.05,
    emergency_penalty_per_mw: float = 1000.0,
) -> NominalBenchmarkResult:
    selected_lambda, validation_lambda_curve = select_lambda_on_validation(
        grid_case,
        bundle,
        validation_records,
        candidate_lambdas=candidate_lambdas,
        alpha=alpha,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
    )
    selected_raw_lambda, validation_raw_lambda_curve = select_raw_lambda_on_validation(
        grid_case,
        bundle,
        validation_records,
        candidate_lambdas=candidate_lambdas,
        alpha=alpha,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
    )
    selected_reserve_factor, validation_reserve_curve = select_reserve_factor_on_validation(
        grid_case,
        bundle,
        validation_records,
        candidate_factors=candidate_reserve_factors,
        alpha=alpha,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
    )
    if selected_lambda is None:
        raise ValueError("no validation lambda satisfied the operational risk target")

    policy_results = list(
        evaluate_policy_suite(
            grid_case,
            bundle,
            test_records,
            selected_lambda=selected_lambda,
            selected_raw_lambda=selected_raw_lambda,
            selected_reserve_factor=selected_reserve_factor,
            robust_scenario_library=robust_scenario_library,
            emergency_penalty_per_mw=emergency_penalty_per_mw,
        )
    )
    test_lambda_curve = evaluate_candidate_grid(
        grid_case,
        bundle,
        test_records,
        emergency_penalty_per_mw=emergency_penalty_per_mw,
        candidate_values=candidate_lambdas,
        planner_kind="lambda",
        alpha=alpha,
    )
    diagnostics = interval_diagnostics(bundle, test_records)
    return NominalBenchmarkResult(
        selected_lambda=selected_lambda,
        selected_raw_lambda=selected_raw_lambda,
        selected_reserve_factor=selected_reserve_factor,
        policy_results=tuple(policy_results),
        validation_lambda_curve=validation_lambda_curve,
        validation_raw_lambda_curve=validation_raw_lambda_curve,
        validation_reserve_curve=validation_reserve_curve,
        test_lambda_curve=test_lambda_curve,
        upper_coverage=diagnostics.empirical_upper_coverage,
        mean_raw_upper_margin=diagnostics.mean_raw_upper_margin,
        mean_calibrated_upper_margin=diagnostics.mean_calibrated_upper_margin,
    )
