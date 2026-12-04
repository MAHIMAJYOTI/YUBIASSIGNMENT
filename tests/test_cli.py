"""``yubival value`` against a saved artifact."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from typer.testing import CliRunner

from yubival.cli import app
from yubival.models.train import load_artifact, save_artifact

from market_cache import medium_artifact

runner = CliRunner()


def _saved(tmp_path: Path) -> Path:
    return save_artifact(medium_artifact(), tmp_path / "model.joblib")


def test_artifact_round_trip(tmp_path: Path) -> None:
    loaded = load_artifact(_saved(tmp_path))
    assert loaded.model_version == medium_artifact().model_version
    assert loaded.labels_through == medium_artifact().labels_through


def test_value_command_prints_estimate_and_intervals(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    as_of = medium_artifact().labels_through
    result = runner.invoke(
        app,
        [
            "value",
            "--rating", "BBB",
            "--sector", "Industrials",
            "--maturity", (as_of + timedelta(days=1825)).isoformat(),
            "--coupon", "0.05",
            "--as-of", as_of.isoformat(),
            "--artifact", str(path),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    for text in ("point: spread", "80%:", "90%:", "95%:", "method: ACI"):
        assert text in result.output


def test_value_command_rejects_bad_input(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    as_of = medium_artifact().labels_through
    result = runner.invoke(
        app,
        [
            "value",
            "--rating", "ZZZ",
            "--sector", "Industrials",
            "--maturity", (as_of - timedelta(days=10)).isoformat(),
            "--coupon", "-0.01",
            "--as-of", as_of.isoformat(),
            "--artifact", str(path),
        ],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "unknown rating" in result.output
    assert "coupon" in result.output


def test_missing_artifact_is_a_clear_error(tmp_path: Path) -> None:
    as_of = medium_artifact().labels_through
    result = runner.invoke(
        app,
        [
            "value",
            "--rating", "BBB",
            "--sector", "Industrials",
            "--maturity", (as_of + timedelta(days=1825)).isoformat(),
            "--coupon", "0.05",
            "--as-of", as_of.isoformat(),
            "--artifact", str(tmp_path / "missing.joblib"),
        ],
    )  # fmt: skip
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
