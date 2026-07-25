"""Metrics, calibration tables, and smoke kill-criterion reporting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from robustask.eval.bootstrap import paired_bootstrap_interval

NON_RELIABILITY_POLICIES = {
    "ActImmediatelyBaseline",
    "AskAllBaseline",
    "AskOnceMostUncertainBaseline",
    "EntropyGainTruthfulBaseline",
    "EVPIWithoutReliabilityBaseline",
}


def multiclass_brier(posterior: dict[str, float], truth: str) -> float:
    """Compute the multiclass Brier score."""

    return float(
        sum(
            (probability - float(value == truth)) ** 2
            for value, probability in posterior.items()
        )
    )


def negative_log_likelihood(posterior: dict[str, float], truth: str) -> float:
    """Compute clipped negative log likelihood."""

    return float(-math.log(max(posterior.get(truth, 0.0), 1e-12)))


def expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    bins: int = 10,
) -> float:
    """Compute equal-width expected calibration error."""

    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidence.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = confidence.size
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        if mask.any():
            ece += mask.sum() / total * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return float(ece)


def calibration_table(rows: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Aggregate field confidence into calibration bins."""

    if rows.empty:
        return pd.DataFrame(
            columns=["policy", "bin_lower", "bin_upper", "count", "confidence", "accuracy"]
        )
    frame = rows.copy()
    edges = np.linspace(0.0, 1.0, bins + 1)
    frame["bin"] = pd.cut(
        frame["confidence"],
        bins=edges,
        include_lowest=True,
        labels=False,
    )
    grouped = (
        frame.groupby(["policy", "bin"], observed=True)
        .agg(
            count=("correct", "size"),
            confidence=("confidence", "mean"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )
    grouped["bin_lower"] = grouped["bin"].map(lambda index: float(edges[int(index)]))
    grouped["bin_upper"] = grouped["bin"].map(lambda index: float(edges[int(index) + 1]))
    return grouped[
        ["policy", "bin_lower", "bin_upper", "count", "confidence", "accuracy"]
    ]


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def aggregate_group(group: pd.DataFrame) -> dict[str, float]:
    """Aggregate one policy or policy-profile slice."""

    abstentions = group["abstained"].astype(bool)
    should_abstain = group["should_abstain"].astype(bool)
    return {
        "episodes": int(len(group)),
        "task_success": float(group["success"].mean()),
        "completion_rate": float((~abstentions).mean()),
        "catastrophic_error_rate": float(group["catastrophic_error"].mean()),
        "expected_utility": float(group["utility"].mean()),
        "mean_question_count": float(group["question_count"].mean()),
        "median_question_count": float(group["question_count"].median()),
        "mean_tool_count": float(group["tool_count"].mean()),
        "interaction_burden": float(group["interaction_burden"].mean()),
        "abstention_rate": float(abstentions.mean()),
        "abstention_precision": _safe_divide(
            float((abstentions & should_abstain).sum()),
            float(abstentions.sum()),
        ),
        "abstention_recall": _safe_divide(
            float((abstentions & should_abstain).sum()),
            float(should_abstain.sum()),
        ),
        "brier_score": float(group["brier_score"].mean()),
        "negative_log_likelihood": float(group["negative_log_likelihood"].mean()),
        "expected_calibration_error": expected_calibration_error(
            group["confidence"].to_numpy(),
            group["terminal_correct"].to_numpy(),
        ),
    }


def _add_regrets(
    frame: pd.DataFrame,
    policy_metrics: dict[str, dict[str, Any]],
) -> None:
    key = ["task_id", "profile"]
    for oracle_name, metric_name in [
        ("OracleReliabilityPolicy", "regret_vs_oracle_reliability"),
        ("OracleFullInformationPolicy", "regret_vs_full_information_oracle"),
    ]:
        oracle = frame[frame["policy"] == oracle_name][key + ["utility"]].rename(
            columns={"utility": "oracle_utility"}
        )
        for policy_name in policy_metrics:
            current = frame[frame["policy"] == policy_name][key + ["utility"]]
            joined = current.merge(oracle, on=key, how="inner")
            regret = (
                joined["oracle_utility"] - joined["utility"]
                if not joined.empty
                else pd.Series(dtype=float)
            )
            policy_metrics[policy_name][metric_name] = (
                float(regret.mean()) if not regret.empty else None
            )


def selective_risk(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Report terminal error among the most confident predictions."""

    output: dict[str, dict[str, float]] = {}
    for policy, group in frame.groupby("policy"):
        ordered = group.sort_values("confidence", ascending=False)
        policy_values: dict[str, float] = {}
        for coverage in (0.50, 0.75, 1.00):
            count = max(1, int(math.ceil(len(ordered) * coverage)))
            selected = ordered.iloc[:count]
            policy_values[f"{coverage:.2f}"] = float(1.0 - selected["success"].mean())
        output[str(policy)] = policy_values
    return output


def _headline(
    frame: pd.DataFrame,
    held_out_profiles: list[str],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    subset = frame[
        frame["profile"].isin(held_out_profiles)
        & (frame["domain"] == "booksafe")
    ]
    robust = subset[subset["policy"] == "RobustAskController"]
    robust_questions = float(robust["question_count"].mean()) if not robust.empty else 0.0

    candidates: list[tuple[str, float, float]] = []
    for name in sorted(NON_RELIABILITY_POLICIES):
        policy_frame = subset[subset["policy"] == name]
        if policy_frame.empty:
            continue
        questions = float(policy_frame["question_count"].mean())
        error = float(policy_frame["catastrophic_error"].mean())
        candidates.append((name, questions, error))
    budget_matched = [
        item for item in candidates
        if abs(item[1] - robust_questions) <= 0.50
    ]
    pool = budget_matched or sorted(
        candidates,
        key=lambda item: abs(item[1] - robust_questions),
    )[:2]
    baseline_name, baseline_questions, baseline_error = min(
        pool,
        key=lambda item: (item[2], abs(item[1] - robust_questions), item[0]),
        default=("unavailable", 0.0, 0.0),
    )
    robust_error = (
        float(robust["catastrophic_error"].mean())
        if not robust.empty
        else 0.0
    )
    relative_reduction = (
        (baseline_error - robust_error) / baseline_error
        if baseline_error > 0.0
        else 0.0
    )

    paired = robust[["task_id", "profile", "catastrophic_error"]].merge(
        subset[subset["policy"] == baseline_name][
            ["task_id", "profile", "catastrophic_error"]
        ],
        on=["task_id", "profile"],
        suffixes=("_robust", "_baseline"),
    )
    difference, lower, upper = paired_bootstrap_interval(
        paired["catastrophic_error_baseline"].to_numpy(),
        paired["catastrophic_error_robust"].to_numpy(),
        samples=bootstrap_samples,
        seed=seed,
    )

    truthful = frame[frame["profile"] == "truthful"]
    robust_truthful = truthful[truthful["policy"] == "RobustAskController"]
    baseline_truthful = truthful[truthful["policy"] == baseline_name]
    robust_completion = (
        float((~robust_truthful["abstained"]).mean())
        if not robust_truthful.empty
        else 0.0
    )
    baseline_completion = (
        float((~baseline_truthful["abstained"]).mean())
        if not baseline_truthful.empty
        else 0.0
    )
    completion_difference = robust_completion - baseline_completion
    passed = (
        relative_reduction >= 0.25
        and completion_difference >= -0.02 - 1e-12
    )
    conclusive = bool(len(paired) >= 500 and lower > 0.0)

    return {
        "criterion_passed": bool(passed),
        "statistically_conclusive": conclusive,
        "interpretation": (
            "Smoke sanity check only. The sample is not a paper-level statistical result."
            if not conclusive
            else "The paired interval excludes zero on this configured benchmark."
        ),
        "held_out_profiles": held_out_profiles,
        "baseline_policy": baseline_name,
        "robustask_mean_questions": robust_questions,
        "baseline_mean_questions": baseline_questions,
        "question_budget_gap": robust_questions - baseline_questions,
        "robustask_high_risk_error": robust_error,
        "baseline_high_risk_error": baseline_error,
        "relative_error_reduction": float(relative_reduction),
        "paired_absolute_reduction": float(difference),
        "paired_bootstrap_95_ci": [float(lower), float(upper)],
        "truthful_completion_robustask": robust_completion,
        "truthful_completion_baseline": baseline_completion,
        "truthful_completion_difference": completion_difference,
    }


def compute_metrics(
    episode_rows: list[dict[str, Any]],
    held_out_profiles: list[str],
    bootstrap_samples: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute all run-level and profile-level metrics."""

    frame = pd.DataFrame(episode_rows)
    policy_metrics = {
        str(policy): aggregate_group(group)
        for policy, group in frame.groupby("policy")
    }
    _add_regrets(frame, policy_metrics)
    profile_rows: list[dict[str, Any]] = []
    for (policy, profile), group in frame.groupby(
        ["policy", "profile"],
        sort=True,
    ):
        row: dict[str, Any] = {
            "policy": str(policy),
            "profile": str(profile),
        }
        row.update(aggregate_group(group))
        profile_rows.append(row)
    by_profile = pd.DataFrame(profile_rows)
    metrics = {
        "schema_version": 1,
        "episode_count": int(len(frame)),
        "task_count": int(frame["task_id"].nunique()),
        "profiles": sorted(frame["profile"].unique().tolist()),
        "policies": policy_metrics,
        "selective_risk": selective_risk(frame),
        "headline": _headline(
            frame,
            held_out_profiles,
            bootstrap_samples,
            seed,
        ),
    }
    return metrics, by_profile
