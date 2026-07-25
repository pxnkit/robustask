from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from robustask.cli import app
from robustask.eval.runner import REQUIRED_ARTIFACTS


def test_smoke_cli_creates_expected_files(tmp_path: Path) -> None:
    output = tmp_path / "smoke"
    result = CliRunner().invoke(
        app,
        [
            "smoke",
            "--seed",
            "13",
            "--out",
            str(output),
            "--quick-test",
        ],
    )
    assert result.exit_code == 0, result.output
    for artifact in REQUIRED_ARTIFACTS:
        path = output / artifact
        assert path.exists()
        assert path.stat().st_size > 0
