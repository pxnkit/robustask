"""Shared offline evaluator for controllers and baselines."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from robustask.actions import (
    Abstain,
    Act,
    Ask,
    CrossCheck,
    Rephrase,
    Tool,
    action_to_dict,
)
from robustask.agents.deterministic import DeterministicAgent
from robustask.belief import initialize_belief, update_belief
from robustask.eval.baselines import Policy, build_policies
from robustask.logging_utils import (
    seed_everything,
    stable_seed,
    write_json,
    write_jsonl,
)
from robustask.losses import best_terminal_decision, is_catastrophic, realized_loss
from robustask.metrics import (
    calibration_table,
    compute_metrics,
    multiclass_brier,
    negative_log_likelihood,
)
from robustask.plotting import plot_catastrophic_error_by_profile
from robustask.schema import (
    BeliefState,
    ControllerConfig,
    DecisionContext,
    TaskInstance,
    UserProfile,
)
from robustask.simulators import UserSimulator, build_profiles
from robustask.tasks.booksafe import generate_booksafe_tasks
from robustask.tasks.toylogic import generate_toylogic_tasks

REQUIRED_ARTIFACTS = (
    "metrics.json",
    "metrics_by_profile.csv",
    "trajectories.jsonl",
    "calibration.csv",
    "summary.md",
    "catastrophic_error_by_profile.png",
)


def build_tasks(config: dict[str, Any]) -> list[TaskInstance]:
    """Build the configured task mixture without external data."""

    total = int(config.get("task_count", 100))
    mix = config.get("task_mix", {"toylogic": 0.5, "booksafe": 0.5})
    toy_count = int(round(total * float(mix.get("toylogic", 0.0))))
    book_count = total - toy_count
    seed = int(config.get("seed", 13))
    toy_config = config.get("toylogic", {})
    book_config = config.get("booksafe", {})
    tasks = generate_toylogic_tasks(
        toy_count,
        seed=stable_seed(seed, "toylogic"),
        k_missing=toy_config.get("k_missing", [1, 2, 3]),
    )
    tasks.extend(
        generate_booksafe_tasks(
            book_count,
            seed=stable_seed(seed, "booksafe"),
            min_fields=int(book_config.get("min_fields", 2)),
            max_fields=int(book_config.get("max_fields", 3)),
            act_threshold=float(book_config.get("act_threshold", 2.0)),
            abstain_threshold=float(book_config.get("abstain_threshold", 5.0)),
            abstention_loss=float(book_config.get("abstention_loss", 2.0)),
        )
    )
    return tasks


def _context(
    policy: Policy,
    task: TaskInstance,
    simulator: UserSimulator,
    turn: int,
    max_information_actions: int,
    information_actions: int,
    asked_fields: list[str],
    rephrased_fields: list[str],
    cross_checked_fields: list[str],
    tool_fields: list[str],
) -> DecisionContext:
    oracle_reliability = None
    oracle_goal = None
    if policy.policy_name == "OracleReliabilityPolicy":
        oracle_reliability = {
            field.name: simulator.oracle_reliability(field.name, turn)
            for field in task.spec.fields
        }
    if policy.policy_name == "OracleFullInformationPolicy":
        oracle_goal = task.hidden.correct_goal
    return DecisionContext(
        turn=turn,
        max_information_actions=max_information_actions,
        information_actions=information_actions,
        asked_fields=list(asked_fields),
        rephrased_fields=list(rephrased_fields),
        cross_checked_fields=list(cross_checked_fields),
        tool_fields=list(tool_fields),
        oracle_reliability_by_field=oracle_reliability,
        oracle_goal=oracle_goal,
    )


def _calibration_rows(
    task: TaskInstance,
    profile: UserProfile,
    policy: Policy,
    belief: BeliefState,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in task.spec.fields:
        posterior = belief.field_posteriors[field.name]
        truth = task.hidden.field_values[field.name]
        prediction = max(posterior, key=lambda value: (posterior[value], value))
        rows.append(
            {
                "task_id": task.spec.task_id,
                "domain": task.spec.domain,
                "profile": profile.name,
                "policy": policy.policy_name,
                "field": field.name,
                "confidence": float(max(posterior.values())),
                "correct": int(prediction == truth),
                "true_probability": float(posterior.get(truth, 0.0)),
                "brier_score": multiclass_brier(posterior, truth),
                "negative_log_likelihood": negative_log_likelihood(posterior, truth),
            }
        )
    return rows


def run_episode(
    task: TaskInstance,
    profile: UserProfile,
    policy: Policy,
    seed: int,
    max_information_actions: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one policy through one task and one hidden profile."""

    belief = initialize_belief(task.spec)
    simulator = UserSimulator(task.spec, task.hidden, profile, seed)
    agent = DeterministicAgent(policy)
    asked_fields: list[str] = []
    rephrased_fields: list[str] = []
    cross_checked_fields: list[str] = []
    tool_fields: list[str] = []
    information_actions = 0
    question_count = 0
    tool_count = 0
    burden = 0.0
    trajectories: list[dict[str, Any]] = []
    terminal_action: Act | Abstain | None = None

    for turn in range(1, max_information_actions + 3):
        context = _context(
            policy,
            task,
            simulator,
            turn,
            max_information_actions,
            information_actions,
            asked_fields,
            rephrased_fields,
            cross_checked_fields,
            tool_fields,
        )
        decision_before, risk_before = best_terminal_decision(task.spec, belief)
        action = agent.act(task.spec, belief, context)
        trajectory = {
            "task_id": task.spec.task_id,
            "domain": task.spec.domain,
            "profile": profile.name,
            "policy": policy.policy_name,
            "turn": turn,
            "action": action_to_dict(action),
            "best_terminal_decision_before": decision_before,
            "posterior_risk_before": risk_before,
            "goal_posterior_before": dict(belief.goal_posterior),
        }

        if isinstance(action, (Act, Abstain)):
            terminal_action = action
            trajectory["terminal"] = True
            trajectories.append(trajectory)
            break

        observation = simulator.respond(action, turn)
        trajectory["terminal"] = False
        trajectory["observation"] = observation.model_dump()
        belief = update_belief(task.spec, belief, observation)
        trajectory["goal_posterior_after"] = dict(belief.goal_posterior)
        trajectories.append(trajectory)

        information_actions += 1
        burden += observation.cost
        if isinstance(action, Ask):
            asked_fields.append(action.field)
            question_count += 1
        elif isinstance(action, Rephrase):
            rephrased_fields.append(action.field)
            question_count += 1
        elif isinstance(action, CrossCheck):
            cross_checked_fields.append(action.field)
            question_count += 1
        elif isinstance(action, Tool):
            if action.field is not None:
                tool_fields.append(action.field)
            tool_count += 1

    if terminal_action is None:
        terminal_action = Abstain("episode safety limit reached")

    final_decision, final_risk = best_terminal_decision(task.spec, belief)
    abstained = isinstance(terminal_action, Abstain)
    if isinstance(terminal_action, Act):
        loss = realized_loss(
            task.spec,
            terminal_action.decision,
            task.hidden.correct_goal,
        )
        success = terminal_action.decision == task.hidden.correct_goal
        catastrophic = is_catastrophic(task.spec, loss)
        terminal_correct = success
        decision = terminal_action.decision
    else:
        loss = float(
            task.spec.metadata.get(
                "abstention_loss",
                2.0 if task.spec.domain == "booksafe" else 0.3,
            )
        )
        success = False
        catastrophic = False
        terminal_correct = False
        decision = None

    calibration = _calibration_rows(task, profile, policy, belief)
    act_threshold = float(task.spec.metadata.get("act_threshold", 0.18))
    result = {
        "task_id": task.spec.task_id,
        "domain": task.spec.domain,
        "profile": profile.name,
        "held_out_profile": profile.name in {
            "fatigued_overconfident",
            "unsure_systematic",
            "contradictory_fatigue",
        },
        "policy": policy.policy_name,
        "success": bool(success),
        "terminal_correct": bool(terminal_correct),
        "catastrophic_error": bool(catastrophic),
        "abstained": bool(abstained),
        "should_abstain": bool(final_risk > act_threshold),
        "decision": decision,
        "realized_loss": float(loss),
        "utility": float(-loss - burden),
        "question_count": int(question_count),
        "tool_count": int(tool_count),
        "information_actions": int(information_actions),
        "interaction_burden": float(burden),
        "final_risk": float(final_risk),
        "confidence": float(max(belief.goal_posterior.values())),
        "brier_score": float(
            sum(row["brier_score"] for row in calibration) / len(calibration)
        ),
        "negative_log_likelihood": float(
            sum(row["negative_log_likelihood"] for row in calibration)
            / len(calibration)
        ),
    }
    return result, trajectories, calibration


def _summary_markdown(metrics: dict[str, Any], elapsed: float) -> str:
    headline = metrics["headline"]
    status = "PASS" if headline["criterion_passed"] else "NOT MET"
    lines = [
        "# RobustAsk run summary",
        "",
        f"Completed {metrics['episode_count']} episodes across {metrics['task_count']} tasks in {elapsed:.2f} seconds.",
        "",
        "## Smoke kill criterion",
        "",
        f"Status: **{status}**",
        "",
        f"RobustAsk high-risk error on held-out noisy profiles: {headline['robustask_high_risk_error']:.3f}",
        "",
        f"Budget-matched comparison policy: {headline['baseline_policy']}",
        "",
        f"Comparison high-risk error: {headline['baseline_high_risk_error']:.3f}",
        "",
        f"Relative error reduction: {headline['relative_error_reduction']:.1%}",
        "",
        f"Mean question budget gap: {headline['question_budget_gap']:+.3f}",
        "",
        f"Truthful-user completion difference: {headline['truthful_completion_difference']:+.1%}",
        "",
        headline["interpretation"],
        "",
        "## Policy metrics",
        "",
        "| Policy | Success | Catastrophic error | Questions | Abstention | Utility |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy, values in sorted(metrics["policies"].items()):
        lines.append(
            f"| {policy} | {values['task_success']:.3f} | "
            f"{values['catastrophic_error_rate']:.3f} | "
            f"{values['mean_question_count']:.3f} | "
            f"{values['abstention_rate']:.3f} | "
            f"{values['expected_utility']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This offline run validates code paths and checks metric direction. It does not establish a research claim. Larger seeded runs and human validation are required.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_artifacts(output: str | Path) -> list[str]:
    """Return missing or empty required artifact names."""

    root = Path(output)
    failures: list[str] = []
    for name in REQUIRED_ARTIFACTS:
        path = root / name
        if not path.exists() or path.stat().st_size == 0:
            failures.append(name)
    if not failures:
        try:
            with (root / "metrics.json").open("r", encoding="utf-8") as stream:
                json.load(stream)
        except (OSError, json.JSONDecodeError):
            failures.append("metrics.json is not valid JSON")
    return failures


def run_evaluation(
    config: dict[str, Any],
    output: str | Path,
) -> dict[str, Any]:
    """Run a complete benchmark and write all required artifacts."""

    started = time.perf_counter()
    seed = int(config.get("seed", 13))
    seed_everything(seed)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)

    tasks = build_tasks(config)
    profiles = build_profiles(
        list(config.get("profiles", ["truthful"])),
        config.get("profile_parameters"),
    )
    controller_config = ControllerConfig.model_validate(config.get("controller", {}))
    policies = build_policies(
        list(config.get("policies", ["robustask"])),
        controller_config,
    )
    max_information_actions = int(config.get("max_information_actions", 3))

    results: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    for task in tasks:
        for profile in profiles:
            for policy in policies:
                episode_seed = stable_seed(
                    seed,
                    task.spec.task_id,
                    profile.name,
                    policy.policy_name,
                )
                result, trace, calibration = run_episode(
                    task,
                    profile,
                    policy,
                    episode_seed,
                    max_information_actions,
                )
                results.append(result)
                trajectories.extend(trace)
                calibration_rows.extend(calibration)

    metrics, by_profile = compute_metrics(
        results,
        list(config.get("held_out_profiles", [])),
        int(config.get("bootstrap_samples", 300)),
        seed,
    )
    elapsed = time.perf_counter() - started
    metrics["run"] = {
        "seed": seed,
        "elapsed_seconds": elapsed,
        "offline": True,
        "task_generator": "built_in_synthetic",
        "external_data_used": False,
    }

    write_json(output_path / "metrics.json", metrics)
    by_profile.to_csv(output_path / "metrics_by_profile.csv", index=False)
    pd.DataFrame(results).to_csv(output_path / "episodes.csv", index=False)
    write_jsonl(output_path / "trajectories.jsonl", trajectories)
    calibration_frame = pd.DataFrame(calibration_rows)
    calibration_table(calibration_frame).to_csv(
        output_path / "calibration.csv",
        index=False,
    )
    (output_path / "summary.md").write_text(
        _summary_markdown(metrics, elapsed),
        encoding="utf-8",
    )
    plot_catastrophic_error_by_profile(
        results,
        output_path / "catastrophic_error_by_profile.png",
    )

    failures = validate_artifacts(output_path)
    if failures:
        raise RuntimeError(f"required artifacts missing or invalid: {failures}")
    return metrics
