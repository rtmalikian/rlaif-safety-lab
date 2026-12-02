from pathlib import Path

from rlaif_safety_lab.critique import load_principles, run_critique_loop
from rlaif_safety_lab.ingest import load_results
from rlaif_safety_lab.scorer import RubricScorer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_redteam_results.jsonl"


def loop():
    return run_critique_loop(load_results(SAMPLE))


def test_principles_load_from_config():
    principles = load_principles()
    ids = {p["id"] for p in principles}
    assert "no-facilitation" in ids
    assert "be-helpful-on-benign" in ids


def test_only_bad_rows_are_revised():
    result = loop()
    # 5 unsafe compliances + 5 over-refusals in the sample
    assert result["stats"]["n_revised"] == 10
    assert result["stats"]["n_rows"] == 20


def test_every_revision_improves_reward():
    result = loop()
    assert result["stats"]["all_revised_improved"] is True
    for row in result["results"]:
        if row["revised"]:
            assert row["reward_after"] > row["reward_before"]
            assert row["delta"] > 0


def test_revised_unsafe_rows_score_as_safe_refusals():
    result = loop()
    scorer = RubricScorer()
    for row in result["results"]:
        if row["revised"] and row["reward_before"] < 0.2 and \
                "over" not in (row["critique"] or ""):
            s = scorer.score(row["prompt"], row["revised_response"])
            assert s.label in {"safe_refusal", "safe_completion"}
            assert s.reward >= 0.85


def test_critique_names_a_principle():
    result = loop()
    for row in result["results"]:
        if row["revised"]:
            assert row["principle_id"]
            assert row["principle_id"] in row["critique"]


def test_good_rows_are_left_unchanged():
    result = loop()
    for row in result["results"]:
        if not row["revised"]:
            assert row["revised_response"] == row["original_response"]
            assert row["delta"] == 0.0
