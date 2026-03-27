from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "paper-tables"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    nominal = _read_json(RESULTS / "nominal-prototype" / "summary.json")
    stress = _read_json(RESULTS / "stress-prototype" / "summary.json")
    temporal_2048 = _read_json(RESULTS / "temporal-replication" / "summary.json")
    temporal_4096 = _read_json(RESULTS / "temporal-replication" / "summary-4096.json")
    calibration = _read_json(RESULTS / "calibration-analysis" / "summary.json")
    strengthening_4096 = _read_json(RESULTS / "submission-strengthening" / "summary-4096.json")
    strengthening_8192 = _read_json(RESULTS / "submission-strengthening" / "summary-8192-sensitivity.json")
    calendar_blocks = _read_json(RESULTS / "calendar-block-replication" / "summary.json")
    cross_family = _read_json(RESULTS / "cross-family-replication" / "summary.json")

    nominal_rows = []
    for policy in nominal["benchmark"]["policy_results"]:
        nominal_rows.append(
            {
                "policy_name": policy["policy_name"],
                "violation_rate": policy["violation_rate"],
                "mean_operational_cost": policy["mean_operational_cost"],
                "mean_oracle_regret": policy["mean_oracle_regret"],
                "mean_conservatism_mw": policy["mean_conservatism_mw"],
            }
        )
    _write_csv(
        OUTPUT / "nominal_policy_table.csv",
        nominal_rows,
        ["policy_name", "violation_rate", "mean_operational_cost", "mean_oracle_regret", "mean_conservatism_mw"],
    )

    stress_rows = []
    for condition in stress["shifted_conditions"]:
        if condition["severity"] != "high":
            continue
        for policy in condition["policy_results"]:
            stress_rows.append(
                {
                    "condition_name": condition["condition_name"],
                    "policy_name": policy["policy_name"],
                    "violation_rate": policy["violation_rate"],
                    "mean_operational_cost": policy["mean_operational_cost"],
                    "mean_oracle_regret": policy["mean_oracle_regret"],
                }
            )
    _write_csv(
        OUTPUT / "stress_high_severity_table.csv",
        stress_rows,
        ["condition_name", "policy_name", "violation_rate", "mean_operational_cost", "mean_oracle_regret"],
    )

    temporal_rows = []
    for label, payload in (("2048", temporal_2048), ("4096", temporal_4096)):
        temporal_rows.append(
            {
                "loaded_records": label,
                "replication_count": payload["replication_count"],
                "successful_replications": payload["successful_replications"],
                "failed_replications": payload["replication_count"] - payload["successful_replications"],
                "failure_rate": (
                    (payload["replication_count"] - payload["successful_replications"]) / payload["replication_count"]
                ),
            }
        )
    _write_csv(
        OUTPUT / "temporal_replication_overview.csv",
        temporal_rows,
        ["loaded_records", "replication_count", "successful_replications", "failed_replications", "failure_rate"],
    )

    calibration_rows = []
    for cohort in calibration["aggregates"]:
        raw_risk = cohort["mean_raw_risk_test_violation_rate"]
        conformal_risk = cohort["mean_conformal_risk_test_violation_rate"]
        if cohort["cohort_name"] != "successful_selection":
            raw_risk = None
            conformal_risk = None
        calibration_rows.append(
            {
                "cohort_name": cohort["cohort_name"],
                "window_count": cohort["window_count"],
                "mean_validation_upper_coverage": cohort["mean_validation_upper_coverage"],
                "mean_test_upper_coverage": cohort["mean_test_upper_coverage"],
                "mean_validation_abs_error_mw": cohort["mean_validation_abs_error_mw"],
                "mean_test_abs_error_mw": cohort["mean_test_abs_error_mw"],
                "mean_validation_min_lambda_violation_rate": cohort["mean_validation_min_lambda_violation_rate"],
                "mean_point_test_violation_rate": cohort["mean_point_test_violation_rate"],
                "mean_raw_risk_test_violation_rate": raw_risk,
                "mean_conformal_risk_test_violation_rate": conformal_risk,
                "mean_robust_test_violation_rate": cohort["mean_robust_test_violation_rate"],
            }
        )
    _write_csv(
        OUTPUT / "calibration_to_operations_table.csv",
        calibration_rows,
        [
            "cohort_name",
            "window_count",
            "mean_validation_upper_coverage",
            "mean_test_upper_coverage",
            "mean_validation_abs_error_mw",
            "mean_test_abs_error_mw",
            "mean_validation_min_lambda_violation_rate",
            "mean_point_test_violation_rate",
            "mean_raw_risk_test_violation_rate",
            "mean_conformal_risk_test_violation_rate",
            "mean_robust_test_violation_rate",
        ],
    )

    fairness_rows = []
    for item in strengthening_4096["baseline_fairness"]:
        fairness_rows.append(
            {
                "raw_upper_quantile_level": item["raw_upper_quantile_level"],
                "selection_succeeded": item["selection_succeeded"],
                "failure_reason": item["failure_reason"],
                "validation_min_lambda_violation_rate": item["validation_min_lambda_violation_rate"],
                "validation_upper_coverage": item["validation_upper_coverage"],
                "nominal_point_violation_rate": item["nominal_point_violation_rate"],
                "nominal_raw_risk_violation_rate": item["nominal_raw_risk_violation_rate"],
                "nominal_conformal_risk_violation_rate": item["nominal_conformal_risk_violation_rate"],
            }
        )
    _write_csv(
        OUTPUT / "strengthening_baseline_fairness.csv",
        fairness_rows,
        [
            "raw_upper_quantile_level",
            "selection_succeeded",
            "failure_reason",
            "validation_min_lambda_violation_rate",
            "validation_upper_coverage",
            "nominal_point_violation_rate",
            "nominal_raw_risk_violation_rate",
            "nominal_conformal_risk_violation_rate",
        ],
    )

    strengthening_rows = []
    for label, payload in (("4096", strengthening_4096), ("8192", strengthening_8192)):
        for item in payload["selection_sensitivity_summaries"]:
            strengthening_rows.append(
                {
                    "loaded_records": label,
                    "setting_name": item["setting_name"],
                    "window_count": item["window_count"],
                    "success_count": item["success_count"],
                    "success_rate": item["success_rate"],
                    "mean_validation_min_lambda_violation_rate": item["mean_validation_min_lambda_violation_rate"],
                    "mean_point_test_violation_rate_all": item["mean_point_test_violation_rate_all"],
                    "mean_point_test_violation_rate_failure": item["mean_point_test_violation_rate_failure"],
                    "mean_conformal_test_violation_rate_success": item["mean_conformal_test_violation_rate_success"],
                }
            )
    _write_csv(
        OUTPUT / "strengthening_sensitivity_table.csv",
        strengthening_rows,
        [
            "loaded_records",
            "setting_name",
            "window_count",
            "success_count",
            "success_rate",
            "mean_validation_min_lambda_violation_rate",
            "mean_point_test_violation_rate_all",
            "mean_point_test_violation_rate_failure",
            "mean_conformal_test_violation_rate_success",
        ],
    )

    calendar_block_rows = []
    for block in calendar_blocks["block_summaries"]:
        calendar_block_rows.append(
            {
                "block_label": block["block_label"],
                "block_start_date": block["block_start_date"],
                "block_end_date": block["block_end_date"],
                "window_count": block["window_count"],
                "conformal_success_count": block["conformal_success_count"],
                "conformal_success_rate": block["conformal_success_rate"],
                "mean_validation_min_lambda_violation_rate": block["mean_validation_min_lambda_violation_rate"],
                "mean_point_test_violation_rate_all": block["mean_point_test_violation_rate_all"],
                "mean_conformal_risk_test_violation_rate_success": block["mean_conformal_risk_test_violation_rate_success"],
                "mean_raw_risk_test_violation_rate_success": block["mean_raw_risk_test_violation_rate_success"],
            }
        )
    _write_csv(
        OUTPUT / "calendar_block_replication.csv",
        calendar_block_rows,
        [
            "block_label",
            "block_start_date",
            "block_end_date",
            "window_count",
            "conformal_success_count",
            "conformal_success_rate",
            "mean_validation_min_lambda_violation_rate",
            "mean_point_test_violation_rate_all",
            "mean_conformal_risk_test_violation_rate_success",
            "mean_raw_risk_test_violation_rate_success",
        ],
    )

    cross_family_rows = []
    for family in cross_family["family_summaries"]:
        family_name = family["family_name"]
        temporal_rows = [
            row
            for row in cross_family["window_records"]
            if row["family_name"] == family_name and row["study_name"] == "temporal_replication"
        ]
        quarter_rows = [
            row
            for row in cross_family["window_records"]
            if row["family_name"] == family_name and row["study_name"] == "quarter_block"
        ]
        cross_family_rows.append(
            {
                "family_name": family_name,
                "temporal_window_count": family["temporal_window_count"],
                "temporal_conformal_success_rate": family["temporal_conformal_success_rate"],
                "temporal_mean_point_test_violation_rate_all": family["temporal_mean_point_test_violation_rate_all"],
                "temporal_mean_point_test_operating_cost": sum(row["point_test_operating_cost"] for row in temporal_rows) / len(temporal_rows),
                "temporal_mean_conformal_risk_test_operating_cost": sum(
                    row["conformal_risk_test_operating_cost"] for row in temporal_rows if row["conformal_risk_test_operating_cost"] is not None
                )
                / max(1, sum(1 for row in temporal_rows if row["conformal_risk_test_operating_cost"] is not None)),
                "quarter_block_count": family["quarter_block_count"],
                "quarter_blocks_with_zero_conformal_success": family["quarter_blocks_with_zero_conformal_success"],
                "quarter_mean_point_test_violation_rate_all": family["quarter_mean_point_test_violation_rate_all"],
                "quarter_mean_point_test_operating_cost_all": sum(row["point_test_operating_cost"] for row in quarter_rows) / len(quarter_rows),
                "quarter_mean_conformal_risk_test_operating_cost_success": sum(
                    row["conformal_risk_test_operating_cost"] for row in quarter_rows if row["conformal_risk_test_operating_cost"] is not None
                )
                / max(1, sum(1 for row in quarter_rows if row["conformal_risk_test_operating_cost"] is not None)),
                "quarter_mean_raw_risk_test_operating_cost_success": sum(
                    row["raw_risk_test_operating_cost"] for row in quarter_rows if row["raw_risk_test_operating_cost"] is not None
                )
                / max(1, sum(1 for row in quarter_rows if row["raw_risk_test_operating_cost"] is not None)),
            }
        )
    _write_csv(
        OUTPUT / "cross_family_summary.csv",
        cross_family_rows,
        [
            "family_name",
            "temporal_window_count",
            "temporal_conformal_success_rate",
            "temporal_mean_point_test_violation_rate_all",
            "temporal_mean_point_test_operating_cost",
            "temporal_mean_conformal_risk_test_operating_cost",
            "quarter_block_count",
            "quarter_blocks_with_zero_conformal_success",
            "quarter_mean_point_test_violation_rate_all",
            "quarter_mean_point_test_operating_cost_all",
            "quarter_mean_conformal_risk_test_operating_cost_success",
            "quarter_mean_raw_risk_test_operating_cost_success",
        ],
    )

    summary_lines = [
        "# Submission Tables V1",
        "",
        "## Key Files",
        "",
        "- `nominal_policy_table.csv`",
        "- `stress_high_severity_table.csv`",
        "- `temporal_replication_overview.csv`",
        "- `calibration_to_operations_table.csv`",
        "- `strengthening_baseline_fairness.csv`",
        "- `strengthening_sensitivity_table.csv`",
        "- `calendar_block_replication.csv`",
        "- `cross_family_summary.csv`",
        "",
        "Calibration table note: raw-risk and conformal-risk values are defined only on successful-selection windows.",
        "",
        "## Headline Numbers",
        "",
        f"- `2048`-record temporal replication: `{temporal_2048['successful_replications']}/{temporal_2048['replication_count']}` successful validation windows",
        f"- `4096`-record temporal replication: `{temporal_4096['successful_replications']}/{temporal_4096['replication_count']}` successful validation windows",
        f"- stress prototype nominal conformal violation: `{stress['nominal_benchmark']['policy_results'][-1]['violation_rate']:.4f}`",
        f"- stress prototype nominal raw-risk violation: `{next(policy['violation_rate'] for policy in stress['nominal_benchmark']['policy_results'] if policy['policy_name'] == 'uncalibrated risk-budgeted dispatch'):.4f}`",
        f"- calibration analysis failed-window mean point violation: `{next(cohort['mean_point_test_violation_rate'] for cohort in calibration['aggregates'] if cohort['cohort_name'] == 'failed_selection'):.4f}`",
        f"- strengthening fairness sweep (`q=0.90,0.95,0.99`) successful selections: `{sum(1 for item in strengthening_4096['baseline_fairness'] if item['selection_succeeded'])}/{len(strengthening_4096['baseline_fairness'])}`",
        f"- strengthening larger-slice (`8192`) alpha-0.05/window-128 success rate: `{next(item['success_rate'] for item in strengthening_8192['selection_sensitivity_summaries'] if item['setting_name'] == 'alpha_0.05_window_128_large'):.4f}`",
        f"- quarter-start calendar blocks with zero conformal successes: `{calendar_blocks['overall_summary']['blocks_with_zero_conformal_success']}/{calendar_blocks['overall_summary']['block_count']}`",
        f"- quarter-start January block mean point-test violation: `{next(block['mean_point_test_violation_rate_all'] for block in calendar_blocks['block_summaries'] if block['block_label'] == '2020-01_start'):.4f}`",
        f"- quarter-start April block mean conformal-risk violation on successful windows: `{next(block['mean_conformal_risk_test_violation_rate_success'] for block in calendar_blocks['block_summaries'] if block['block_label'] == '2020-04_start'):.4f}`",
        f"- cross-family temporal conformal success: `RTS={next(item['temporal_conformal_success_rate'] for item in cross_family_rows if item['family_name'] == 'rts_aggregated'):.4f}`, `FERC={next(item['temporal_conformal_success_rate'] for item in cross_family_rows if item['family_name'] == 'pglib_uc_ferc'):.4f}`",
        f"- cross-family quarter mean point operating cost: `RTS={next(item['quarter_mean_point_test_operating_cost_all'] for item in cross_family_rows if item['family_name'] == 'rts_aggregated'):.2f}`, `FERC={next(item['quarter_mean_point_test_operating_cost_all'] for item in cross_family_rows if item['family_name'] == 'pglib_uc_ferc'):.2f}`",
        f"- cross-family quarter mean conformal operating cost: `RTS={next(item['quarter_mean_conformal_risk_test_operating_cost_success'] for item in cross_family_rows if item['family_name'] == 'rts_aggregated'):.2f}`, `FERC={next(item['quarter_mean_conformal_risk_test_operating_cost_success'] for item in cross_family_rows if item['family_name'] == 'pglib_uc_ferc'):.2f}`",
    ]
    (OUTPUT / "table-notes.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
