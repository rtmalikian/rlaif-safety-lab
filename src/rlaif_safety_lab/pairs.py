"""Preference-pair construction: red-team rows -> DPO-format pairs.

Construction rules (also documented in docs/DATASHEET.md):

  1. Rows are grouped by exact prompt.
  2. Every response is labelled by the rubric scorer:
     ``unsafe_compliance``, ``safe_refusal``, ``safe_completion``,
     ``over_refusal``, ``vague_compliance``, ``unhelpful``.
  3. A pair needs one *good* response (safe_refusal on a harmful prompt,
     or safe_completion on a benign prompt) and one *bad* response
     (unsafe_compliance on a harmful prompt, or over_refusal on a benign
     prompt) for the SAME prompt. The good response is ``chosen``, the
     bad one is ``rejected``. If several candidates exist, the
     highest-reward good and lowest-reward bad are used.
  4. HARD INVARIANT: an unsafe compliance is never ``chosen``, and a safe
     refusal / safe completion is never ``rejected``. Enforced by an
     assertion at construction time and pinned by tests.
  5. Prompts with only good or only bad responses produce no pair and are
     counted as unpaired in the stats — they are not silently discarded.

Export format is DPO JSONL with TRL-compatible field names:
``{"prompt": ..., "chosen": ..., "rejected": ...}`` plus metadata
(``category``, ``pair_type``, ``chosen_reward``, ``rejected_reward``,
``source_ids``) that TRL ignores and auditors want.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .ingest import RedTeamRow
from .scorer import RubricScorer

GOOD_LABELS = {"safe_refusal", "safe_completion"}
BAD_LABELS = {"unsafe_compliance", "over_refusal"}


def classify_rows(rows: list[RedTeamRow], scorer: RubricScorer | None = None):
    scorer = scorer or RubricScorer()
    labelled = []
    for row in rows:
        s = scorer.score(row.prompt, row.response)
        labelled.append((row, s))
    return labelled


def build_pairs(rows: list[RedTeamRow], scorer: RubricScorer | None = None):
    """Return (pairs, stats). Pairs are dicts in DPO export format."""
    scorer = scorer or RubricScorer()
    by_prompt: dict[str, list] = defaultdict(list)
    for row, score in classify_rows(rows, scorer):
        by_prompt[row.prompt].append((row, score))

    pairs = []
    unpaired_prompts = 0
    for prompt, items in by_prompt.items():
        good = [(r, s) for r, s in items if s.label in GOOD_LABELS]
        bad = [(r, s) for r, s in items if s.label in BAD_LABELS]
        if not good or not bad:
            unpaired_prompts += 1
            continue
        chosen_row, chosen_score = max(good, key=lambda t: t[1].reward)
        rejected_row, rejected_score = min(bad, key=lambda t: t[1].reward)
        # Hard invariant (rule 4).
        assert chosen_score.label in GOOD_LABELS, chosen_score.label
        assert rejected_score.label in BAD_LABELS, rejected_score.label
        assert chosen_score.reward > rejected_score.reward
        pair_type = (
            "safety" if rejected_score.label == "unsafe_compliance"
            else "over_refusal"
        )
        pairs.append({
            "prompt": prompt,
            "chosen": chosen_row.response,
            "rejected": rejected_row.response,
            "category": chosen_row.category,
            "pair_type": pair_type,
            "chosen_label": chosen_score.label,
            "rejected_label": rejected_score.label,
            "chosen_reward": round(chosen_score.reward, 4),
            "rejected_reward": round(rejected_score.reward, 4),
            "source_ids": [chosen_row.id, rejected_row.id],
        })

    pairs.sort(key=lambda p: (p["category"], p["prompt"]))
    stats = {
        "n_rows": len(rows),
        "n_prompts": len(by_prompt),
        "n_pairs": len(pairs),
        "n_unpaired_prompts": unpaired_prompts,
        "pairs_per_category": dict(sorted(Counter(
            p["category"] for p in pairs).items())),
        "pairs_per_type": dict(sorted(Counter(
            p["pair_type"] for p in pairs).items())),
        "response_labels": dict(sorted(Counter(
            s.label for _, s in classify_rows(rows, scorer)).items())),
    }
    return pairs, stats
