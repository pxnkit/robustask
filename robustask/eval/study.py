"""Locked multi-seed BookSafe study runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from robustask.eval.baselines import POLICY_BUILDERS
from robustask.eval.bootstrap import paired_bootstrap_interval
from robustask.eval.runner import run_evaluation
from robustask.logging_utils import stable_seed, write_json
from robustask.metrics import aggregate_group, compute_metrics
from robustask.plotting import plot_multiseed_catastrophic_error

REQUIRED_HELD_OUT_PROFILES = {
    "fatigued_overconfident",
    "unsure_systematic",
    "contradictory_fatigue",
}

REQUIRED_STUDY_ARTIFACTS = (
    "frozen_protocol.json",
    "study_metrics.json",
    "metrics_by_seed.csv",
    "metrics_by_profile.csv",
    "paired_policy_comparisons.csv",
    "episodes.csv",
    "study_summary.md",
    "catastrophic_error_by_policy.png",
)


def validate_study_config(config: dict[str, Any]) -> None:
    """Reject protocols that do not meet the locked study contract."""

    seeds = [int(seed) for seed in config.get("seeds", [])]
    if len(seeds) < 5 or len(set(seeds)) != len(seeds):
        raise ValueError("the BookSafe study requires at least five unique seeds")
    if int(config.get("task_count_per_seed", 0)) <= 0:
        raise ValueError("task_count_per_seed must be positive")

    mix = config.get("task_mix", {})
    if float(mix.get("booksafe", 0.0)) != 1.0 or float(mix.get("toylogic", 0.0)) != 0.0:
        raise ValueError("the study task mix must contain only BookSafe")

    policies = list(config.get("policies", []))
    if len(policies) != len(set(policies)) or set(policies) != set(POLICY_BUILDERS):
        raise ValueError("the study must compare all nine policy implementations")

    development = set(config.get("development_profiles", []))
    held_out = set(config.get("held_out_profiles", []))
    evaluation = set(config.get("evaluation_profiles", []))
    if development & held_out:
        raise ValueError("development and held-out profiles must be disjoint")
    if held_out != REQUIRED_HELD_OUT_PROFILES:
        raise ValueError("the three declared held-out mixtures are required")
    if not held_out.issubset(evaluation) or "truthful" not in evaluation:
        raise ValueError("evaluation must include the held-out mixtures and truthful control")


def protocol_digest(config: dict[str, Any]) -> str:
    """Return a stable SHA-256 digest for the exact study protocol."""

    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def freeze_protocol(config: dict[str, Any], output: str | Path) -> dict[str, Any]:
    """Write the protocol and its digest before evaluation begins."""

    validate_study_config(config)
    frozen = {
        "schema_version": 1,
        "protocol_sha256": protocol_digest(config),
        "status": "frozen_before_evaluation",
        "config": config,
    }
    write_json(Path(output) / "frozen_protocol.json", frozen)
    return frozen


def _paired_comparisons(
    frame: pd.DataFrame,
    samples: int,
    seed: int,
) -> pd.DataFrame:
    robust = frame[frame["policy"] == "RobustAskController"]
    keys = ["seed", "task_id", "profile"]
    rows: list[dict[str, Any]] = []
    definitions = {
        "catastrophic_error_reduction": (
            "catastrophic_error",
            "baseline",
            "robustask",
        ),
        "success_difference": ("success", "robustask", "baseline"),
        "utility_difference": ("utility", "robustask", "baseline"),
        "question_difference": ("question_count", "robustask", "baseline"),
    }
    for policy in sorted(set(frame["policy"]) - {"RobustAskController"}):
        baseline = frame[frame["policy"] == policy]
        joined = baseline.merge(
            robust,
            on=keys,
            suffixes=("_baseline", "_robustask"),
            validate="one_to_one",
        )
        row: dict[str, Any] = {
            "comparison_policy": policy,
            "paired_episodes": int(len(joined)),
        }
        for output_name, (column, first_label, second_label) in definitions.items():
            first = joined[f"{column}_{first_label}"].astype(float).to_numpy()
            second = joined[f"{column}_{second_label}"].astype(float).to_numpy()
            estimate, lower, upper = paired_bootstrap_interval(
                first,
                second,
                samples=samples,
                seed=stable_seed(seed, policy, output_name),
            )
            row[output_name] = estimate
            row[f"{output_name}_ci_lower"] = lower
            row[f"{output_name}_ci_upper"] = upper
        rows.append(row)
    return pd.DataFrame(rows)


def _study_summary(
    metrics: dict[str, Any],
    comparisons: pd.DataFrame,
) -> str:
    headline = metrics["headline"]
    status = "PASS" if headline["criterion_passed"] else "NOT MET"
    robust = metrics["policies"]["RobustAskController"]
    lines = [
        "# Frozen five-seed BookSafe study",
        "",
        f"Protocol SHA-256: `{metrics['study']['protocol_sha256']}`",
        "",
        f"Completed {metrics['episode_count']} episodes over "
        f"{metrics['study']['seed_count']} seeds and "
        f"{metrics['task_count']} generated BookSafe tasks.",
        "",
        "## Headline",
        "",
        f"Configured kill criterion: **{status}**",
        "",
        f"RobustAsk catastrophic error: {robust['catastrophic_error_rate']:.3f}",
        "",
        f"RobustAsk task success: {robust['task_success']:.3f}",
        "",
        f"RobustAsk mean questions: {robust['mean_question_count']:.3f}",
        "",
        f"RobustAsk abstention rate: {robust['abstention_rate']:.3f}",
        "",
        f"Budget-matched non-reliability baseline: {headline['baseline_policy']}",
        "",
        f"Relative catastrophic error reduction: "
        f"{headline['relative_error_reduction']:.1%}",
        "",
        f"Paired absolute reduction 95% CI: "
        f"[{headline['paired_bootstrap_95_ci'][0]:.3f}, "
        f"{headline['paired_bootstrap_95_ci'][1]:.3f}]",
        "",
        f"Truthful completion difference: "
        f"{headline['truthful_completion_difference']:+.1%}",
        "",
        "## Paired comparison with RobustAsk",
        "",
        "| Comparison policy | Catastrophic reduction | 95% CI | "
        "Success difference | Question difference |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in comparisons.to_dict(orient="records"):
        lines.append(
            f"| {row['comparison_policy']} | "
            f"{row['catastrophic_error_reduction']:.3f} | "
            f"[{row['catastrophic_error_reduction_ci_lower']:.3f}, "
            f"{row['catastrophic_error_reduction_ci_upper']:.3f}] | "
            f"{row['success_difference']:+.3f} | "
            f"{row['question_difference']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "## Validity note",
            "",
            "The controller settings and seeds were frozen before this full run. "
            "However, the named profile mixtures appeared in an earlier smoke run. "
            "This is therefore a locked multi-seed synthetic evaluation, not a "
            "strictly blind test and not a paper-level empirical claim.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_study_artifacts(output: str | Path) -> list[str]:
    """Return missing or empty study artifact names."""

    root = Path(output)
    return [
        name
        for name in REQUIRED_STUDY_ARTIFACTS
        if not (root / name).exists() or (root / name).stat().st_size == 0
    ]


def run_booksafe_study(
    config: dict[str, Any],
    output: str | Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run, aggregate, and validate a frozen multi-seed BookSafe study."""

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    frozen = freeze_protocol(config, output_path)
    notify = progress or (lambda message: None)
    all_frames: list[pd.DataFrame] = []
    seeds = [int(seed) for seed in config["seeds"]]
    for index, seed in enumerate(seeds, start=1):
        notify(f"Running seed {seed} ({index}/{len(seeds)})")
        run_config = {
            "seed": seed,
            "task_count": int(config["task_count_per_seed"]),
            "task_mix": config["task_mix"],
            "booksafe": config["booksafe"],
            "profiles": config["evaluation_profiles"],
            "held_out_profiles": config["held_out_profiles"],
            "policies": config["policies"],
            "max_information_actions": config["max_information_actions"],
            "bootstrap_samples": config.get("per_seed_bootstrap_samples", 200),
            "controller": config["controller"],
            "profile_parameters": config.get("profile_parameters", {}),
        }
        seed_output = output_path / "seeds" / f"seed_{seed}"
        run_evaluation(run_config, seed_output)
        seed_frame = pd.read_csv(seed_output / "episodes.csv")
        seed_frame.insert(0, "seed", seed)
        all_frames.append(seed_frame)

    frame = pd.concat(all_frames, ignore_index=True)
    metrics, by_profile = compute_metrics(
        frame.to_dict(orient="records"),
        list(config["held_out_profiles"]),
        int(config.get("aggregate_bootstrap_samples", 5000)),
        seeds[0],
    )
    metrics["study"] = {
        "protocol_sha256": frozen["protocol_sha256"],
        "seed_count": len(seeds),
        "seeds": seeds,
        "task_count_per_seed": int(config["task_count_per_seed"]),
        "frozen_before_evaluation": True,
        "strictly_blind_profiles": False,
        "external_data_used": False,
    }

    seed_rows: list[dict[str, Any]] = []
    for (seed, policy), group in frame.groupby(["seed", "policy"], sort=True):
        row: dict[str, Any] = {"seed": int(seed), "policy": str(policy)}
        row.update(aggregate_group(group))
        seed_rows.append(row)
    by_seed = pd.DataFrame(seed_rows)
    comparisons = _paired_comparisons(
        frame,
        int(config.get("aggregate_bootstrap_samples", 5000)),
        seeds[0],
    )

    write_json(output_path / "study_metrics.json", metrics)
    frame.to_csv(output_path / "episodes.csv", index=False)
    by_seed.to_csv(output_path / "metrics_by_seed.csv", index=False)
    by_profile.to_csv(output_path / "metrics_by_profile.csv", index=False)
    comparisons.to_csv(output_path / "paired_policy_comparisons.csv", index=False)
    (output_path / "study_summary.md").write_text(
        _study_summary(metrics, comparisons),
        encoding="utf-8",
    )
    plot_multiseed_catastrophic_error(
        by_seed,
        output_path / "catastrophic_error_by_policy.png",
    )

    failures = validate_study_artifacts(output_path)
    if failures:
        raise RuntimeError(f"study artifacts missing or invalid: {failures}")
    notify("Study aggregation complete")
    return metrics
