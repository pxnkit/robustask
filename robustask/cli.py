"""Command line interface for offline RobustAsk experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from robustask.eval.runner import run_evaluation, validate_artifacts
from robustask.logging_utils import load_yaml
from robustask.tasks.questbench_adapter import prepare_questbench

app = typer.Typer(
    name="robustask",
    help="Reliability-aware clarification benchmark",
    no_args_is_help=True,
)
prepare_app = typer.Typer(help="Prepare optional local datasets")
app.add_typer(prepare_app, name="prepare")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@app.command()
def smoke(
    seed: Annotated[int, typer.Option(help="Run seed")] = 13,
    out: Annotated[Path, typer.Option(help="Artifact directory")] = Path("artifacts/smoke"),
    quick_test: Annotated[
        bool,
        typer.Option("--quick-test", hidden=True),
    ] = False,
) -> None:
    """Run the required built-in offline smoke benchmark."""

    config = load_yaml(PROJECT_ROOT / "configs" / "smoke.yaml")
    config["seed"] = seed
    if quick_test:
        config["task_count"] = 12
        config["profiles"] = [
            "truthful",
            "systematically_mistaken",
            "fatigued_overconfident",
        ]
        config["held_out_profiles"] = ["fatigued_overconfident"]
        config["policies"] = [
            "act_immediately",
            "ask_once_most_uncertain",
            "evpi_without_reliability",
            "oracle_reliability",
            "oracle_full_information",
            "robustask",
        ]
        config["bootstrap_samples"] = 50
    metrics = run_evaluation(config, out)
    headline = metrics["headline"]
    typer.echo(
        f"Smoke complete with {metrics['episode_count']} episodes. "
        f"Kill criterion: {'PASS' if headline['criterion_passed'] else 'NOT MET'}"
    )
    typer.echo(f"Artifacts: {out.resolve()}")


@app.command()
def evaluate(
    config: Annotated[Path, typer.Option(help="YAML experiment configuration")],
    out: Annotated[Path, typer.Option(help="Artifact directory")],
) -> None:
    """Evaluate all policies in a YAML configuration."""

    metrics = run_evaluation(load_yaml(config), out)
    typer.echo(
        f"Evaluation complete with {metrics['episode_count']} episodes at {out.resolve()}"
    )


@prepare_app.command("questbench")
def prepare_questbench_command(
    source: Annotated[
        Path | None,
        typer.Option(help="Local repository, directory, or CSV path"),
    ] = None,
    out: Annotated[Path, typer.Option(help="Normalized output directory")] = Path(
        "data/questbench"
    ),
    seed: Annotated[int, typer.Option(help="Fallback generator seed")] = 13,
    download: Annotated[
        bool,
        typer.Option(help="Explicitly request a supported download"),
    ] = False,
) -> None:
    """Prepare local Logic-Q data or a labeled generated fallback."""

    manifest = prepare_questbench(source, out, seed=seed, download=download)
    typer.echo(json.dumps(manifest, indent=2, sort_keys=True))


@app.command("inspect-run")
def inspect_run(
    run_dir: Annotated[Path, typer.Argument(help="Artifact directory")],
) -> None:
    """Validate required artifacts and print the run summary."""

    failures = validate_artifacts(run_dir)
    if failures:
        typer.echo(f"Run is incomplete: {', '.join(failures)}", err=True)
        raise typer.Exit(code=1)
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as stream:
        metrics = json.load(stream)
    typer.echo((run_dir / "summary.md").read_text(encoding="utf-8"))
    typer.echo(
        f"Validated {metrics['episode_count']} episodes and all required artifacts."
    )


if __name__ == "__main__":
    app()
