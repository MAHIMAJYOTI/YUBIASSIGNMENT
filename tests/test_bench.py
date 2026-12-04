"""Benchmark modes: quick for run-all and Docker, full for make bench."""

from __future__ import annotations

import pytest

from yubival.bench.benchmark import BENCH_MODES, run_benchmarks

from market_cache import medium_valuer


def test_quick_mode_uses_fewer_repeats_than_full() -> None:
    quick, full = BENCH_MODES["quick"], BENCH_MODES["full"]
    assert full["single_repeats"] == 200
    for key in ("single_repeats", "batch_repeats", "warmup"):
        assert 0 < quick[key] <= full[key]
    assert quick["single_repeats"] < full["single_repeats"]


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mode"):
        run_benchmarks(medium_valuer(), {}, mode="fast")
