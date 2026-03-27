from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "paper-figures"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def build_calibration_bridge_figure() -> None:
    payload = _read_json(RESULTS / "calibration-analysis" / "summary.json")
    windows = payload["window_records"]
    x = np.asarray([item["validation_min_lambda_violation_rate"] for item in windows], dtype=float)
    y = np.asarray([item["point_test_violation_rate"] for item in windows], dtype=float)
    ok = np.asarray([bool(item["selection_succeeded"]) for item in windows], dtype=bool)
    labels = [f"W{int(item['window_index'])}" for item in windows]

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.scatter(x[~ok], y[~ok], s=95, marker="x", color="#b23a48", label="Validation failed", linewidths=2.0)
    ax.scatter(x[ok], y[ok], s=95, marker="o", color="#2a6f97", label="Validation succeeded")
    ax.axvline(0.05, color="#555555", linestyle="--", linewidth=1.2, label="Validation target")
    for x_value, y_value, label in zip(x, y, labels):
        ax.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Minimum validation violation rate over lambda grid")
    ax.set_ylabel("Point-dispatch test violation rate")
    ax.set_title("Validation failure aligns with high downstream risk")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "calibration_to_operations_bridge")


def build_temporal_replication_figure() -> None:
    payload = _read_json(RESULTS / "calibration-analysis" / "summary.json")
    windows = payload["window_records"]
    indices = np.asarray([int(item["window_index"]) for item in windows], dtype=int)
    point = np.asarray([item["point_test_violation_rate"] for item in windows], dtype=float)
    selected_lambda = [item["selected_lambda"] for item in windows]
    selection_succeeded = [bool(item["selection_succeeded"]) for item in windows]

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})

    colors = ["#2a6f97" if ok else "#b23a48" for ok in selection_succeeded]
    axes[0].bar(indices, point, color=colors, width=0.7)
    axes[0].axhline(0.05, color="#555555", linestyle="--", linewidth=1.1, label="Operational target")
    axes[0].set_ylabel("Point test\nviolation rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Deterministic temporal replication on the 4096-record slice")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="upper right")

    lambda_values = [0.0 if value is None else float(value) for value in selected_lambda]
    hatch = ["////" if value is None else "" for value in selected_lambda]
    bars = axes[1].bar(indices, lambda_values, color=colors, width=0.7)
    for bar, pattern in zip(bars, hatch):
        if pattern:
            bar.set_hatch(pattern)
            bar.set_edgecolor("#333333")
    axes[1].set_ylabel("Selected\nlambda")
    axes[1].set_xlabel("Temporal window")
    axes[1].set_xticks(indices)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(axis="y", alpha=0.25)

    note = "Hatched bars denote windows with no feasible validation lambda."
    fig.text(0.13, 0.01, note, fontsize=9)
    _save(fig, "temporal_replication_windows")


def _policy_lookup(policy_results: list[dict], policy_name: str) -> dict:
    for item in policy_results:
        if item["policy_name"] == policy_name:
            return item
    raise KeyError(policy_name)


def build_stress_comparison_figure() -> None:
    payload = _read_json(RESULTS / "stress-benchmark" / "summary.json")
    nominal = payload["nominal_benchmark"]["policy_results"]
    shifted = {
        item["condition_name"]: item["policy_results"]
        for item in payload["shifted_conditions"]
        if item["severity"] == "high"
    }
    conditions = [
        ("nominal", nominal),
        ("system_load_stress_high", shifted["system_load_stress_high"]),
        ("load_bias_high", shifted["load_bias_high"]),
        ("topology_derate_high", shifted["topology_derate_high"]),
    ]
    condition_labels = ["Nominal", "System load", "Load bias", "Topology derate"]
    policies = [
        ("point dispatch", "Point"),
        ("robust dispatch", "Robust"),
        ("uncalibrated risk-budgeted dispatch", "Raw risk"),
        ("conformal risk-budgeted dispatch", "Conformal risk"),
    ]
    colors = ["#6c757d", "#2a9d8f", "#e9c46a", "#d62828"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    x = np.arange(len(conditions))
    width = 0.18

    for offset, ((policy_name, short_name), color) in enumerate(zip(policies, colors)):
        violation = np.asarray(
            [_policy_lookup(results, policy_name)["violation_rate"] for _, results in conditions],
            dtype=float,
        )
        cost = np.asarray(
            [_policy_lookup(results, policy_name)["mean_operational_cost"] for _, results in conditions],
            dtype=float,
        )
        axes[0].bar(x + (offset - 1.5) * width, violation, width=width, label=short_name, color=color)
        axes[1].bar(x + (offset - 1.5) * width, cost / 1000.0, width=width, label=short_name, color=color)

    axes[0].set_xticks(x, condition_labels)
    axes[1].set_xticks(x, condition_labels)
    axes[0].set_ylabel("Violation rate")
    axes[1].set_ylabel("Mean operating cost (thousand $)")
    axes[0].set_ylim(0.0, 0.32)
    axes[0].set_title("Operational risk")
    axes[1].set_title("Operating cost")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncols=2, loc="upper left")
    fig.suptitle("Key policy comparison on nominal and high-severity conditions")
    _save(fig, "stress_policy_comparison")


def build_strengthening_sensitivity_figure() -> None:
    small = _read_json(RESULTS / "submission-strengthening" / "summary-4096.json")
    large = _read_json(RESULTS / "submission-strengthening" / "summary-8192-sensitivity.json")
    rows = []
    for label, payload in (("4096", small), ("8192", large)):
        for item in payload["selection_sensitivity_summaries"]:
            rows.append(
                (
                    f"{label}\n{item['setting_name'].replace('_', ' ')}",
                    float(item["success_rate"]),
                    float(item["mean_point_test_violation_rate_all"]),
                )
            )

    labels = [row[0] for row in rows]
    success = np.asarray([row[1] for row in rows], dtype=float)
    point_risk = np.asarray([row[2] for row in rows], dtype=float)
    x = np.arange(len(labels))
    width = 0.38

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
    axes[0].bar(x, success, color="#2a6f97", width=0.65)
    axes[0].set_ylabel("Selection success rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_title("Strengthening sensitivity study across slice sizes and validation settings")

    axes[1].bar(x, point_risk, color="#b23a48", width=0.65)
    axes[1].set_ylabel("Mean point-test\nviolation rate")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    axes[1].set_xlabel("Setting")
    _save(fig, "strengthening_sensitivity_summary")


def build_calendar_block_replication_figure() -> None:
    payload = _read_json(RESULTS / "calendar-block-replication" / "summary.json")
    blocks = payload["block_summaries"]
    labels = [item["block_label"].replace("_start", "").replace("2020-", "") for item in blocks]
    success = np.asarray([float(item["conformal_success_rate"]) for item in blocks], dtype=float)
    point = np.asarray([float(item["mean_point_test_violation_rate_all"]) for item in blocks], dtype=float)
    conformal = np.asarray(
        [
            np.nan if item["mean_conformal_risk_test_violation_rate_success"] is None else float(item["mean_conformal_risk_test_violation_rate_success"])
            for item in blocks
        ],
        dtype=float,
    )
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True)
    axes[0].bar(x, success, color="#2a6f97", width=0.62)
    axes[0].set_ylabel("Conformal\nsuccess rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_title("Quarter-start calendar blocks show strong regime dependence")

    axes[1].bar(x - 0.15, point, width=0.3, color="#6c757d", label="Point")
    valid = ~np.isnan(conformal)
    axes[1].bar(x[valid] + 0.15, conformal[valid], width=0.3, color="#d62828", label="Conformal risk")
    axes[1].set_ylabel("Mean test\nviolation rate")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("Quarter-start block")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, loc="upper right")
    _save(fig, "calendar_block_replication_summary")


def build_cross_family_replication_figure() -> None:
    payload = _read_json(RESULTS / "cross-family-replication" / "summary.json")
    family_order = ["rts_aggregated", "pglib_uc_ferc"]
    family_labels = ["RTS aggregated", "PGLib-UC FERC"]
    family_summaries = {item["family_name"]: item for item in payload["family_summaries"]}
    window_records = payload["window_records"]

    temporal_success = np.asarray(
        [family_summaries[name]["temporal_conformal_success_rate"] for name in family_order],
        dtype=float,
    )
    quarter_success = np.asarray(
        [
            1.0 - (
                family_summaries[name]["quarter_blocks_with_zero_conformal_success"]
                / max(family_summaries[name]["quarter_block_count"], 1)
            )
            for name in family_order
        ],
        dtype=float,
    )
    quarter_point_cost = np.asarray(
        [
            np.mean(
                [
                    row["point_test_operating_cost"]
                    for row in window_records
                    if row["family_name"] == name and row["study_name"] == "quarter_block"
                ]
            )
            for name in family_order
        ],
        dtype=float,
    )
    quarter_raw_cost = np.asarray(
        [
            np.mean(
                [
                    row["raw_risk_test_operating_cost"]
                    for row in window_records
                    if row["family_name"] == name
                    and row["study_name"] == "quarter_block"
                    and row["raw_risk_test_operating_cost"] is not None
                ]
            )
            for name in family_order
        ],
        dtype=float,
    )
    quarter_conformal_cost = np.asarray(
        [
            np.mean(
                [
                    row["conformal_risk_test_operating_cost"]
                    for row in window_records
                    if row["family_name"] == name
                    and row["study_name"] == "quarter_block"
                    and row["conformal_risk_test_operating_cost"] is not None
                ]
            )
            for name in family_order
        ],
        dtype=float,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6))
    x = np.arange(len(family_labels))
    width = 0.28

    axes[0].bar(x - width / 2, temporal_success, width=width, color="#2a6f97", label="Temporal windows")
    axes[0].bar(x + width / 2, quarter_success, width=width, color="#76c893", label="Quarter blocks")
    axes[0].set_xticks(x, family_labels)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Conformal selection success rate")
    axes[0].set_title("Shared one-bus transfer check")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="upper left")

    axes[1].bar(x - width, quarter_point_cost / 1000.0, width=width, color="#6c757d", label="Point")
    axes[1].bar(x, quarter_raw_cost / 1000.0, width=width, color="#e9c46a", label="Raw risk")
    axes[1].bar(x + width, quarter_conformal_cost / 1000.0, width=width, color="#d62828", label="Conformal risk")
    axes[1].set_xticks(x, family_labels)
    axes[1].set_ylabel("Mean quarter-block operating cost (thousand $)")
    axes[1].set_title("Quarter-block cost on zero-violation windows")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, loc="upper right")

    fig.suptitle("Cross-family shared-abstraction study is easier, but still benchmark-dependent")
    _save(fig, "cross_family_replication_summary")


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    build_calibration_bridge_figure()
    build_temporal_replication_figure()
    build_stress_comparison_figure()
    build_strengthening_sensitivity_figure()
    build_calendar_block_replication_figure()
    build_cross_family_replication_figure()
    print(f"wrote figures to {OUTPUT}")


if __name__ == "__main__":
    main()

