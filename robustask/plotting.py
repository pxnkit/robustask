"""Headless plots for benchmark artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
