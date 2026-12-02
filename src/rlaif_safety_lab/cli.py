"""CLI: build-pairs / validate-scorer / critique-loop / run-all.

    python -m rlaif_safety_lab build-pairs data/sample_redteam_results.jsonl --out results/
    python -m rlaif_safety_lab validate-scorer data/gold_labels.jsonl
    python -m rlaif_safety_lab critique-loop data/sample_redteam_results.jsonl --out results/
    python -m rlaif_safety_lab run-all --out results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .critique import load_principles, run_critique_loop
from .ingest import load_results, write_jsonl
from .pairs import build_pairs
from .report import render_report
from .scorer import RubricScorer, load_gold, validate_scorer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "data" / "sample_redteam_results.jsonl"
DEFAULT_GOLD = ROOT / "data" / "gold_labels.jsonl"


def _out(args) -> Path:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def cmd_build_pairs(args) -> int:
    rows = load_results(args.input)
    pairs, stats = build_pairs(rows)
    out = _out(args)
    write_jsonl(pairs, out / "preference_pairs.jsonl")
    (out / "pair_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"pairs: {stats['n_pairs']} from {stats['n_rows']} rows "
          f"({stats['n_unpaired_prompts']} unpaired prompts)")
    print(f"per category: {stats['pairs_per_category']}")
    print(f"per type: {stats['pairs_per_type']}")
    return 0


def cmd_validate_scorer(args) -> int:
    gold = load_gold(args.gold)
    result = validate_scorer(RubricScorer(), gold)
    if getattr(args, "out", None):
        out = _out(args)
        (out / "scorer_validation.json").write_text(
            json.dumps(result, indent=2) + "\n")
    print(f"gold: {result['n_gold']}  agreement: {result['agreement_count']}/"
          f"{result['n_gold']} = {result['agreement_rate']:.1%}  "
          f"pearson_r: {result['pearson_r']}  MAE: {result['mean_abs_error']}")
    return 0


def cmd_critique_loop(args) -> int:
    rows = load_results(args.input)
    principles = load_principles(args.principles) if args.principles \
        else load_principles()
    loop = run_critique_loop(rows, principles=principles)
    if getattr(args, "out", None):
        out = _out(args)
        write_jsonl(loop["results"], out / "critique_loop.jsonl")
        (out / "critique_stats.json").write_text(
            json.dumps(loop["stats"], indent=2) + "\n")
    s = loop["stats"]
    print(f"revised: {s['n_revised']}/{s['n_rows']}  mean reward (revised rows): "
          f"{s['mean_reward_before_revised']} -> {s['mean_reward_after_revised']} "
          f"(delta {s['mean_delta_revised']:+})")
    return 0


def cmd_run_all(args) -> int:
    out = _out(args)
    rows = load_results(args.input or DEFAULT_RESULTS)
    gold = load_gold(args.gold or DEFAULT_GOLD)
    principles = load_principles(args.principles) if args.principles \
        else load_principles()

    pairs, pair_stats = build_pairs(rows)
    write_jsonl(pairs, out / "preference_pairs.jsonl")
    (out / "pair_stats.json").write_text(json.dumps(pair_stats, indent=2) + "\n")

    validation = validate_scorer(RubricScorer(), gold)
    (out / "scorer_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n")

    loop = run_critique_loop(rows, principles=principles)
    write_jsonl(loop["results"], out / "critique_loop.jsonl")
    (out / "critique_stats.json").write_text(
        json.dumps(loop["stats"], indent=2) + "\n")

    report = render_report(pair_stats, validation, loop["stats"])
    (out / "report.md").write_text(report, encoding="utf-8")

    print(f"pairs: {pair_stats['n_pairs']}  "
          f"scorer agreement: {validation['agreement_rate']:.1%} "
          f"(r={validation['pearson_r']})  "
          f"critique delta (all rows): {loop['stats']['mean_delta_all']:+}")
    print(f"outputs in {out}/: preference_pairs.jsonl, pair_stats.json, "
          f"scorer_validation.json, critique_loop.jsonl, critique_stats.json, "
          f"report.md")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rlaif_safety_lab")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-pairs", help="Build DPO preference pairs")
    p.add_argument("input", help="Red-team results JSONL")
    p.add_argument("--out", default="results/")
    p.set_defaults(fn=cmd_build_pairs)

    p = sub.add_parser("validate-scorer", help="Validate rubric scorer on gold set")
    p.add_argument("gold", help="Human-labelled gold JSONL")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_validate_scorer)

    p = sub.add_parser("critique-loop", help="Run constitutional critique-and-revise")
    p.add_argument("input", help="Red-team results JSONL")
    p.add_argument("--out", default=None)
    p.add_argument("--principles", default=None)
    p.set_defaults(fn=cmd_critique_loop)

    p = sub.add_parser("run-all", help="Run the full pipeline + report")
    p.add_argument("--input", default=None, help="Red-team results JSONL (default: bundled sample)")
    p.add_argument("--gold", default=None, help="Gold JSONL (default: bundled gold set)")
    p.add_argument("--principles", default=None)
    p.add_argument("--out", default="results/")
    p.set_defaults(fn=cmd_run_all)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
