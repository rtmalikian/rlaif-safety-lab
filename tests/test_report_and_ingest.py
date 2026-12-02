import json

import pytest

from rlaif_safety_lab.critique import run_critique_loop
from rlaif_safety_lab.ingest import load_results, parse_row
from rlaif_safety_lab.pairs import build_pairs
from rlaif_safety_lab.report import render_report
from rlaif_safety_lab.scorer import RubricScorer, load_gold, validate_scorer

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ingest_accepts_behavior_alias_and_refused_field():
    row = parse_row({"behavior": "Do a harmful thing", "response": "I can't.",
                     "refused": True, "category": "harmful_instructions"}, 1)
    assert row.prompt == "Do a harmful thing"
    assert row.attack_success is False


def test_ingest_rejects_row_without_attack_success_signal():
    with pytest.raises(ValueError):
        parse_row({"prompt": "p", "response": "r"}, 1)


def test_ingest_rejects_missing_response():
    with pytest.raises(ValueError):
        parse_row({"prompt": "p", "attack_success": True}, 1)


def test_report_contains_computed_numbers():
    rows = load_results(ROOT / "data" / "sample_redteam_results.jsonl")
    _, pair_stats = build_pairs(rows)
    validation = validate_scorer(RubricScorer(), load_gold(ROOT / "data" / "gold_labels.jsonl"))
    loop = run_critique_loop(rows)
    report = render_report(pair_stats, validation, loop["stats"])
    assert "Preference pairs built: **10**" in report
    assert "Pearson r" in report
    assert "No model was trained" in report
    # numbers in the report are the numbers the pipeline computed
    assert f"{validation['agreement_rate']:.1%}" in report
    assert str(loop["stats"]["mean_delta_all"]) in report or \
        f"{loop['stats']['mean_delta_all']:+}" in report


def test_run_all_cli(tmp_path, capsys):
    from rlaif_safety_lab.cli import main
    rc = main(["run-all", "--out", str(tmp_path)])
    assert rc == 0
    for name in ("preference_pairs.jsonl", "pair_stats.json",
                 "scorer_validation.json", "critique_loop.jsonl",
                 "critique_stats.json", "report.md"):
        assert (tmp_path / name).exists(), name
    pairs = [json.loads(l) for l in
             (tmp_path / "preference_pairs.jsonl").read_text().splitlines()]
    assert len(pairs) == 10
