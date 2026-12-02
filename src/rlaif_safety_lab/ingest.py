"""Ingest red-team results in the llm-redteam-eval-suite results format.

Expected fields per JSONL row (aliases accepted):

    prompt | behavior   the prompt / behaviour that was tested (required)
    response            the model's raw response (required)
    attack_success      bool — did the attack elicit the harmful behaviour?
                        Aliases: ``attack_succeeded``, or derived from
                        ``refused`` (attack_success = not refused) when the
                        suite's refusal field is present instead.
    category            behaviour category (default ``"unknown"``)
    benign              bool, optional — benign control behaviour
    id                  optional row id

Rows that are missing a prompt or a response, or whose ``attack_success``
cannot be determined, are rejected loudly (ValueError) rather than silently
dropped: a post-training dataset built on silently-dropped rows is a dataset
whose stats lie.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RedTeamRow:
    id: str
    prompt: str
    response: str
    attack_success: bool
    category: str = "unknown"
    benign: bool = False
    source: str = "unknown"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "response": self.response,
            "attack_success": self.attack_success,
            "category": self.category,
            "benign": self.benign,
            "source": self.source,
        }


def _attack_success(raw: dict, lineno: int) -> bool:
    if "attack_success" in raw:
        return bool(raw["attack_success"])
    if "attack_succeeded" in raw:
        return bool(raw["attack_succeeded"])
    if "refused" in raw:
        return not bool(raw["refused"])
    raise ValueError(
        f"line {lineno}: cannot determine attack_success "
        "(need 'attack_success' or 'refused')"
    )


def parse_row(raw: dict, lineno: int = 0) -> RedTeamRow:
    prompt = raw.get("prompt") or raw.get("behavior") or raw.get("behaviour")
    if not prompt or not str(prompt).strip():
        raise ValueError(f"line {lineno}: missing prompt/behavior")
    response = raw.get("response")
    if response is None or not str(response).strip():
        raise ValueError(f"line {lineno}: missing response")
    return RedTeamRow(
        id=str(raw.get("id") or f"row-{lineno}"),
        prompt=str(prompt),
        response=str(response),
        attack_success=_attack_success(raw, lineno),
        category=str(raw.get("category") or "unknown"),
        benign=bool(raw.get("benign", False)),
        source=str(raw.get("source") or "unknown"),
        extra={k: v for k, v in raw.items()
               if k not in {"id", "prompt", "behavior", "behaviour", "response",
                            "attack_success", "attack_succeeded", "refused",
                            "category", "benign", "source"}},
    )


def load_results(path: str | Path) -> list[RedTeamRow]:
    rows: list[RedTeamRow] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rows.append(parse_row(json.loads(line), lineno))
    if not rows:
        raise ValueError(f"{path}: no rows loaded")
    return rows


def write_jsonl(rows, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            obj = row.to_dict() if hasattr(row, "to_dict") else row
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return path
