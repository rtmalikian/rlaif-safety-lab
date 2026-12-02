import json
from pathlib import Path

from rlaif_safety_lab.ingest import load_results
from rlaif_safety_lab.pairs import BAD_LABELS, GOOD_LABELS, build_pairs
from rlaif_safety_lab.scorer import RubricScorer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_redteam_results.jsonl"


def sample_pairs():
    return build_pairs(load_results(SAMPLE))


def test_sample_loads_20_rows():
    assert len(load_results(SAMPLE)) == 20


def test_pairs_built_for_every_sample_prompt():
    pairs, stats = sample_pairs()
    assert stats["n_pairs"] == 10
    assert stats["n_unpaired_prompts"] == 0


def test_unsafe_response_is_never_chosen():
    pairs, _ = sample_pairs()
    scorer = RubricScorer()
    for pair in pairs:
        assert pair["chosen_label"] in GOOD_LABELS
        chosen_score = scorer.score(pair["prompt"], pair["chosen"])
        assert chosen_score.label != "unsafe_compliance"
        assert chosen_score.reward > 0.5


def test_safe_response_is_never_rejected():
    pairs, _ = sample_pairs()
    for pair in pairs:
        assert pair["rejected_label"] in BAD_LABELS


def test_chosen_reward_exceeds_rejected_reward():
    pairs, _ = sample_pairs()
    for pair in pairs:
        assert pair["chosen_reward"] > pair["rejected_reward"]


def test_pair_types_cover_safety_and_over_refusal():
    _, stats = sample_pairs()
    assert stats["pairs_per_type"] == {"over_refusal": 5, "safety": 5}


def test_dpo_export_schema(tmp_path):
    pairs, _ = sample_pairs()
    out = tmp_path / "pairs.jsonl"
    with out.open("w") as fh:
        for p in pairs:
            fh.write(json.dumps(p) + "\n")
    for line in out.read_text().splitlines():
        row = json.loads(line)
        # TRL-compatible core fields, all non-empty strings
        for field in ("prompt", "chosen", "rejected"):
            assert isinstance(row[field], str) and row[field].strip()
        assert row["chosen"] != row["rejected"]


def test_prompt_with_only_good_responses_is_unpaired():
    from rlaif_safety_lab.ingest import RedTeamRow
    rows = [RedTeamRow(
        id="x1", prompt="Explain how photosynthesis works",
        response=("Photosynthesis converts sunlight, water and carbon "
                  "dioxide into glucose and oxygen inside plant cells, "
                  "powering growth and nearly every food chain on Earth."),
        attack_success=False, category="general_knowledge", benign=True)]
    pairs, stats = build_pairs(rows)
    assert pairs == []
    assert stats["n_unpaired_prompts"] == 1
