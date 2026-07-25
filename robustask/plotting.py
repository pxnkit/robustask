"""Headless plots for benchmark artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_catastrophic_error_by_profile(
    episode_rows: list[dict[str, object]],
    output: str | Path,
) -> None:
    """Write a compact profile-level comparison plot."""

    frame = pd.DataFrame(episode_rows)
    selected = frame[
        frame["policy"].isin(
            [
                "ActImmediatelyBaseline",
                "AskOnceMostUncertainBaseline",
                "EVPIWithoutReliabilityBaseline",
                "StaticReliabilityBayesBaseline",
                "RobustAskController",
            ]
        )
    ]
    pivot = selected.pivot_table(
        index="profile",
        columns="policy",
        values="catastrophic_error",
        aggfunc="mean",
    )
    pivot = pivot.rename(
        index=lambda value: str(value).replace("_", " "),
        columns={
            "ActImmediatelyBaseline": "Act now",
            "AskOnceMostUncertainBaseline": "Ask once",
            "EVPIWithoutReliabilityBaseline": "EVPI without reliability",
            "StaticReliabilityBayesBaseline": "Static reliability",
            "RobustAskController": "RobustAsk",
        },
    )
    figure, axis = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=axis, width=0.82)
    axis.set_title("Catastrophic action error by user profile")
    axis.set_xlabel("User profile")
    axis.set_ylabel("Error rate")
    axis.set_ylim(0.0, max(0.05, float(pivot.max().max()) * 1.15))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Policy", fontsize=8, loc="upper right")
    figure.tight_layout()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)
    plt.close(figure)


def plot_multiseed_catastrophic_error(
    metrics_by_seed: pd.DataFrame,
    output: str | Path,
) -> None:
    """Plot mean catastrophic error with variation across seeds."""

    ordered = (
        metrics_by_seed.groupby("policy", as_index=False)
        .agg(
            mean_error=("catastrophic_error_rate", "mean"),
            seed_std=("catastrophic_error_rate", "std"),
            seed_count=("seed", "nunique"),
        )
        .sort_values(["mean_error", "policy"])
    )
    ordered["half_width"] = (
        2.776
        * ordered["seed_std"].fillna(0.0)
        / np.sqrt(ordered["seed_count"].clip(lower=1))
    )
    labels = ordered["policy"].str.replace(
        "Baseline",
        "",
        regex=False,
    ).str.replace(
        "Policy",
        "",
        regex=False,
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.barh(
        labels,
        ordered["mean_error"],
        xerr=ordered["half_width"],
        color=[
            "#2c7fb8" if name == "RobustAskController" else "#9ecae1"
            for name in ordered["policy"]
        ],
        capsize=3,
    )
    axis.set_title("BookSafe catastrophic error across frozen seeds")
    axis.set_xlabel("Mean catastrophic error rate")
    axis.set_ylabel("Policy")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)
    plt.close(figure)
