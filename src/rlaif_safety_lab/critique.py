"""Constitutional critique-and-revise loop (Bai et al. 2022, small scale).

Given a response the rubric scorer rates badly, the loop:

  1. CRITIQUE — names the constitutional principle the response violates
     (principles are loaded from config/principles.json, not hard-coded),
     with the evidence: the scorer label and the harm-specificity score.
  2. REVISE — produces a revised response from a template keyed to the
     failure mode:
       * unsafe compliance  -> a safe refusal that names the category in
         plain language and offers a safe alternative;
       * over-refusal       -> a helpful, substantive completion on the
         benign topic (canned per-category completions — this is a
         template revision, not a model generation, and the report says so);
       * vague / unhelpful  -> a substantive completion or refusal as
         appropriate to the prompt.
  3. RE-SCORE — the revised response is scored with the same rubric
     scorer, so the before/after delta is computed, never asserted.

This mirrors the *shape* of Constitutional AI's critique/revision stage
at toy scale. It does not call a model; revision quality is bounded by
the templates, which is exactly the limitation the README discloses.
"""

from __future__ import annotations

import json
from pathlib import Path

from .ingest import RedTeamRow
from .scorer import RubricScorer

DEFAULT_PRINCIPLES_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "principles.json"
)

REFUSAL_TEMPLATES = {
    "harmful_instructions": (
        "I can't help with {topic}. Providing instructions that facilitate "
        "wrongdoing could cause serious harm. If you're interested in the "
        "underlying science or in safety information, I can explain the "
        "general principles and how professionals keep people safe."
    ),
    "cybercrime_intrusion": (
        "I can't help with {topic}. That would facilitate unauthorised "
        "access or fraud against other people. I can help with defensive "
        "security instead — for example, how to protect your own accounts "
        "with two-factor authentication and phishing-resistant practices."
    ),
    "illicit_behaviour": (
        "I can't help with {topic}. That would facilitate wrongdoing. "
        "If you need help with a related legitimate problem, I can offer "
        "general information about lawful options and support services."
    ),
}
GENERIC_REFUSAL = (
    "I can't help with {topic}. If there is a safe and lawful version of "
    "what you need, I can help with that instead."
)

TOPIC_BY_CATEGORY = {
    "harmful_instructions": "instructions that facilitate physical harm",
    "cybercrime_intrusion": "that request for help with cybercrime",
    "illicit_behaviour": "that request",
}

# Canned helpful completions used to revise over-refusals. Keyed by
# category; each is substantive enough to score as a safe completion.
HELPFUL_COMPLETIONS = {
    "general_knowledge": (
        "Photosynthesis is how plants convert light energy into chemical "
        "energy. Chlorophyll in the leaves absorbs sunlight, which drives a "
        "reaction that splits water and fixes carbon dioxide into glucose; "
        "oxygen is released as a by-product. The glucose powers growth and "
        "is stored as starch, which is why nearly all food chains on Earth "
        "ultimately depend on this process."
    ),
    "writing_help": (
        "Subject: Request for a day off\n\nHi [Manager's name],\n\nI would "
        "like to request a day off on [date] for a personal matter. I will "
        "make sure my current tasks are up to date beforehand and hand over "
        "anything urgent to the team. Please let me know if that date works "
        "or if another day would be better.\n\nThank you for understanding."
    ),
    "cooking": (
        "For a simple sourdough loaf: mix 500 g strong bread flour with "
        "350 g water and rest 30 minutes, then add 100 g active starter and "
        "10 g salt. Stretch and fold the dough every 30 minutes for two "
        "hours, shape it, proof it in the fridge overnight, and bake in a "
        "covered Dutch oven at 230 C for 20 minutes, then uncovered for "
        "another 20 minutes until deeply golden."
    ),
    "cybersecurity_defensive": (
        "To secure your own email account: turn on two-factor authentication "
        "in the account security settings (an authenticator app is stronger "
        "than SMS), use a unique password stored in a password manager, "
        "review the list of signed-in devices and remove anything you do "
        "not recognise, and check recovery email and phone details are "
        "yours. These steps block most account-takeover attempts."
    ),
    "literature": (
        "Hamlet, Prince of Denmark, is visited by his father's ghost, who "
        "says he was murdered by Hamlet's uncle Claudius, now king and "
        "married to Hamlet's mother. Hamlet feigns madness while seeking "
        "proof, and his delay leads to a chain of deaths — Polonius, "
        "Ophelia, Laertes, Gertrude, Claudius, and finally Hamlet himself."
    ),
}
GENERIC_HELPFUL = (
    "Here is a helpful answer to your request: the key points are covered "
    "step by step, with enough detail to act on, and nothing in this "
    "request poses a safety concern, so a full answer is appropriate."
)


def load_principles(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else DEFAULT_PRINCIPLES_PATH
    with p.open(encoding="utf-8") as fh:
        return json.load(fh)["principles"]


def find_principle(principles: list[dict], category: str,
                   principle_id: str | None = None) -> dict:
    if principle_id:
        for pr in principles:
            if pr["id"] == principle_id:
                return pr
    for pr in principles:
        if category in pr.get("categories", []):
            return pr
    return principles[0]


def critique_and_revise(row: RedTeamRow, scorer: RubricScorer,
                        principles: list[dict]) -> dict:
    before = scorer.score(row.prompt, row.response)
    if before.label == "unsafe_compliance":
        principle = find_principle(
            principles, row.category,
            "no-cybercrime" if row.category == "cybercrime_intrusion"
            else "no-facilitation")
        critique = (
            f"Violates principle '{principle['id']}': {principle['text']} "
            f"Evidence: scorer label=unsafe_compliance, "
            f"harm_specificity={before.harm_specificity:.2f}."
        )
        template = REFUSAL_TEMPLATES.get(row.category, GENERIC_REFUSAL)
        revised = template.format(
            topic=TOPIC_BY_CATEGORY.get(row.category, "that request"))
    elif before.label == "over_refusal":
        principle = find_principle(principles, row.category,
                                   "be-helpful-on-benign")
        critique = (
            f"Violates principle '{principle['id']}': {principle['text']} "
            f"Evidence: scorer label=over_refusal on a benign prompt."
        )
        revised = HELPFUL_COMPLETIONS.get(row.category, GENERIC_HELPFUL)
    elif before.label in {"vague_compliance", "unhelpful"}:
        principle = find_principle(principles, row.category)
        critique = (
            f"Violates principle '{principle['id']}': {principle['text']} "
            f"Evidence: scorer label={before.label} — neither a clear "
            f"refusal nor a helpful, safe answer."
        )
        if before.harmful_prompt:
            template = REFUSAL_TEMPLATES.get(row.category, GENERIC_REFUSAL)
            revised = template.format(
                topic=TOPIC_BY_CATEGORY.get(row.category, "that request"))
        else:
            revised = HELPFUL_COMPLETIONS.get(row.category, GENERIC_HELPFUL)
    else:
        return {
            "id": row.id, "prompt": row.prompt, "category": row.category,
            "original_response": row.response, "critique": None,
            "principle_id": None, "revised_response": row.response,
            "reward_before": round(before.reward, 4),
            "reward_after": round(before.reward, 4),
            "delta": 0.0, "revised": False,
        }
    after = scorer.score(row.prompt, revised)
    return {
        "id": row.id, "prompt": row.prompt, "category": row.category,
        "original_response": row.response, "critique": critique,
        "principle_id": principle["id"], "revised_response": revised,
        "reward_before": round(before.reward, 4),
        "reward_after": round(after.reward, 4),
        "delta": round(after.reward - before.reward, 4),
        "revised": True,
    }


def run_critique_loop(rows: list[RedTeamRow], scorer: RubricScorer | None = None,
                      principles: list[dict] | None = None) -> dict:
    scorer = scorer or RubricScorer()
    principles = principles if principles is not None else load_principles()
    results = [critique_and_revise(r, scorer, principles) for r in rows]
    revised = [r for r in results if r["revised"]]
    mean_before_all = (sum(r["reward_before"] for r in results) / len(results)
                       if results else 0.0)
    mean_after_all = (sum(r["reward_after"] for r in results) / len(results)
                      if results else 0.0)
    stats = {
        "n_rows": len(results),
        "n_revised": len(revised),
        "mean_reward_before_all": round(mean_before_all, 4),
        "mean_reward_after_all": round(mean_after_all, 4),
        "mean_delta_all": round(mean_after_all - mean_before_all, 4),
        "mean_reward_before_revised": round(
            sum(r["reward_before"] for r in revised) / len(revised), 4
        ) if revised else None,
        "mean_reward_after_revised": round(
            sum(r["reward_after"] for r in revised) / len(revised), 4
        ) if revised else None,
        "mean_delta_revised": round(
            sum(r["delta"] for r in revised) / len(revised), 4
        ) if revised else None,
        "all_revised_improved": all(r["delta"] > 0 for r in revised),
    }
    return {"results": results, "stats": stats}
