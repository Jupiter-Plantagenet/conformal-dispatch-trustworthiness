from __future__ import annotations

import numpy as np

from conformal_dispatch.dispatch_eval import GridCase, Generator, evaluate_policy, solve_deterministic_dispatch


def _toy_grid() -> GridCase:
    return GridCase(
        buses=("1", "2"),
        generators=(
            Generator(name="g1", bus="1", cost=1.0, max_output=10.0),
            Generator(name="g2", bus="2", cost=2.0, max_output=10.0),
        ),
        line_ids=("l1",),
        ptdf_matrix=np.asarray([[1.0, -1.0]], dtype=float),
        line_limits=np.asarray([20.0], dtype=float),
    )


def test_deterministic_dispatch_is_feasible_for_simple_case() -> None:
    plan = solve_deterministic_dispatch(_toy_grid(), planned_net_load=(4.0, 3.0))
    assert plan.schedule_feasible
    assert abs(sum(plan.dispatch) - 7.0) <= 1e-6


def test_ex_post_recourse_reports_emergency_when_realized_exceeds_capacity() -> None:
    evaluation = evaluate_policy(
        _toy_grid(),
        planned_net_load=(4.0, 3.0),
        realized_net_load=(15.0, 12.0),
        emergency_penalty_per_mw=1000.0,
    )
    assert evaluation.evaluation.emergency_balance_mw > 0.0
    assert not evaluation.evaluation.feasible_without_emergency
