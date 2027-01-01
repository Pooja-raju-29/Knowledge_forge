"""Offline tests for the M0 end-to-end benchmark harness."""
from __future__ import annotations

from pathlib import Path

from benchmarks.e2e.run import DEFAULT_GOLD, load_gold, run_benchmark


def test_gold_v0_schema() -> None:
    rows = load_gold(DEFAULT_GOLD)
    assert len(rows) >= 10
    domains = {r["domain"] for r in rows}
    assert "ml_research" in domains
    assert any(d.startswith("education") for d in domains)
    assert any(d.startswith("non_ml") for d in domains)
    assert any(r.get("planted_error") for r in rows)
    for r in rows:
        assert r["id"] and r["source"] and r["text"]
        assert isinstance(r["entities"], list)
        assert isinstance(r["relations"], list)


def test_e2e_pattern_baseline(tmp_path: Path) -> None:
    report = run_benchmark(extractor_name="pattern", reports_dir=tmp_path)
    assert report["extractor"] == "pattern"
    assert report["counts"]["passages"] >= 10
    assert (tmp_path / "latest.json").exists()
    assert (tmp_path / "latest.md").exists()
    assert 0.0 <= report["extraction"]["entities"]["f1"] <= 1.0
    assert 0.0 <= report["resolution"]["b_cubed"]["f1"] <= 1.0
