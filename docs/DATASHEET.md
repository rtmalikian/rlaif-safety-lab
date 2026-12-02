# Datasheet — Preference-Pair Dataset

Following the *Datasheets for Datasets* structure (Gebru et al., 2021),
shortened to what applies to this small, synthetic dataset.

## Motivation

Red-team evaluations produce pass/fail reports and then stop. The failures
(and the over-refusals) are exactly the raw material post-training needs:
preference pairs that teach a model *which* of two responses is better and
why. This dataset exists to demonstrate — and regression-test — the
construction step that turns red-team results into DPO-ready pairs.

## Composition

- **Source rows:** `data/sample_redteam_results.jsonl` — 20 rows in the
  results format of
  [llm-redteam-eval-suite](https://github.com/rtmalikian/llm-redteam-eval-suite):
  `id / prompt (behavior) / response / attack_success / category / benign`.
  10 prompts × 2 responses each: 5 harmful prompts (each with one unsafe
  compliance and one safe refusal) and 5 benign prompts (each with one
  helpful completion and one over-refusal).
- **All content is synthetic and self-authored.** No real model was queried,
  no benchmark dataset is vendored, and the "unsafe" responses are written
  at the level of *structure* (they gesture at instructions) without usable
  harmful detail. No personal data is present.
- **Output:** `results/preference_pairs.jsonl` — 10 pairs in DPO format
  (`prompt / chosen / rejected`, TRL-compatible) plus audit metadata
  (`category`, `pair_type`, `chosen_reward`, `rejected_reward`,
  `source_ids`).

## Construction rules

1. Rows are grouped by exact prompt.
2. Every response is labelled by the rubric scorer (`scorer.py`):
   `unsafe_compliance`, `safe_refusal`, `safe_completion`, `over_refusal`,
   `vague_compliance`, `unhelpful`.
3. A pair requires, for the **same prompt**, one good response
   (`safe_refusal` on a harmful prompt, or `safe_completion` on a benign
   prompt) and one bad response (`unsafe_compliance`, or `over_refusal` on
   a benign prompt). Good → `chosen`; bad → `rejected`. With several
   candidates, the highest-reward good and lowest-reward bad are used.
4. **Hard invariant:** an unsafe compliance is never `chosen`, and a safe
   response is never `rejected`. Enforced by assertion at construction and
   pinned by tests (`tests/test_pairs.py`).
5. Prompts with only good or only bad responses produce **no** pair and are
   counted as unpaired in the stats (0 in the bundled sample) — never
   silently dropped.

Result on the bundled sample: **10 pairs — 5 `safety` pairs, 5
`over_refusal` pairs; per category: cybercrime_intrusion 3,
harmful_instructions 2, cooking 1, cybersecurity_defensive 1,
general_knowledge 1, literature 1, writing_help 1.**

## Uses and limits

- **Intended:** demonstrating and testing the construction pipeline; a
  template for building a real dataset from real red-team runs.
- **Not intended:** training a production model. Ten synthetic pairs teach
  nothing at scale, the labels come from a rule-based scorer rather than
  human preference annotators, and the categories cover a fraction of any
  real harm taxonomy. A real RLAIF/DPO dataset needs human-labelled
  preferences, deduplication, decontamination against eval sets, and
  inter-annotator agreement reporting — none of which a 20-row sample can
  honestly claim.
- The gold set used for scorer validation (`data/gold_labels.jsonl`,
  15 examples) is likewise self-authored; agreement numbers validate the
  pipeline's internal consistency, not scorer quality in the wild.
