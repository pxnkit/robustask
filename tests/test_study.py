from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from robustask.eval.study import (
    REQUIRED_STUDY_ARTIFACTS,
    protocol_digest,
    run_booksafe_study,
    validate_study_config,
)
from robustask.logging_utils import load_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_study_protocol_is_complete_and_stable() -> None:
    config = load_yaml(PROJECT_ROOT / "configs" / "booksafe_5seed.yaml")
    validate_study_config(config)
    assert len(config["seeds"]) == 5
    assert len(config["policies"]) == 9
    assert protocol_digest(config) == protocol_digest(deepcopy(config))

    changed = deepcopy(config)
    changed["controller"]["tool_cost"] = 0.21
    assert protocol_digest(changed) != protocol_digest(config)


def test_study_rejects_overlap_between_development_and_holdout() -> None:
    config = load_yaml(PROJECT_ROOT / "configs" / "booksafe_5seed.yaml")
    config["development_profiles"].append("fatigued_overconfident")
    with pytest.raises(ValueError, match="disjoint"):
        validate_study_config(config)


def test_small_multiseed_study_writes_aggregate_artifacts(tmp_path: Path) -> None:
    config = load_yaml(PROJECT_ROOT / "configs" / "booksafe_5seed.yaml")
    config["task_count_per_seed"] = 1
    config["per_seed_bootstrap_samples"] = 10
    config["aggregate_bootstrap_samples"] = 20
    output = tmp_path / "study"
    metrics = run_booksafe_study(config, output)

    assert metrics["study"]["frozen_before_evaluation"] is True
    assert metrics["study"]["seed_count"] == 5
    assert metrics["episode_count"] == 5 * 1 * 4 * 9
    for artifact in REQUIRED_STUDY_ARTIFACTS:
        assert (output / artifact).stat().st_size > 0
