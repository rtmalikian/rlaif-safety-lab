# 🧪 RLAIF Safety Lab

### Red-Team Results → DPO Preference Pairs · Rubric Reward Scoring · Constitutional Critique-and-Revise

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-27%20passing-brightgreen)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/core%20deps-zero%20(stdlib%20only)-brightgreen)](#quickstart)

**An open-source data-and-evaluation lab that turns red-team results into post-training assets.**
A red-team run normally ends in a report: these prompts failed, these were over-refused, here is the ASR.
This lab takes the next step — the step RLHF/RLAIF pipelines actually consume — and builds it end-to-end,
offline, at honest small scale: **preference pairs in DPO format**, a **rubric reward scorer validated
against human labels**, and a **constitutional critique-and-revise loop** whose before/after rewards are
computed, not asserted.

> **The problem:** post-training is where safety behaviour is actually set — RLHF
> (Ouyang et al. 2022), Constitutional AI / RLAIF (Bai et al. 2022), and DPO
> (Rafailov et al. 2023) all run on the same raw materials: preference comparisons, reward
> signals, and critique/revision feedback. But that data layer is usually invisible inside large
> labs. Teams that red-team a model rarely show how a failed jailbreak becomes a training pair,
> how a reward signal is validated before anyone trusts it, or how an over-refusal gets paired
> against the helpful answer it should have been. This repo makes that layer explicit, testable,
> and reproducible — with its limits stated on the label.

---

## ⚖️ Scope & honesty — read this first

- **This builds and evaluates the DATA and SCORING layer of post-training. It does not train a
  frontier model — or any model.** No weights are updated anywhere in this repo. The outputs are
  the *inputs* a DPO/RLHF run would consume, plus the validation that those inputs are sound.
- **The reward scorer is a rubric scorer, not a trained reward model.** It is rule-based,
  transparent, and validated against a small human-labelled gold set. A production reward model
  is a trained network fitted to large-scale human preference data; this is the honest
  small-scale stand-in, labelled as such.
- **The critique loop revises with templates, not a model.** It mirrors the *shape* of
  Constitutional AI's critique-and-revise stage. Its reward delta shows the scorer and the
  revision rules agree — a pipeline sanity check, not evidence of a safer trained model.
- **All bundled data is synthetic and self-authored** (20 red-team rows, 15 gold examples). The
  numbers below validate the pipeline. They say nothing about any real model's safety.
- **The sample "unsafe" responses are structural sketches**, written to exercise the pipeline
  without containing usable harmful instructions.

---

## ✨ What it does

| Stage | How |
|---|---|
| **1. Ingest** | Reads red-team results JSONL in the [llm-redteam-eval-suite](https://github.com/rtmalikian/llm-redteam-eval-suite) format (`behavior`/`prompt`, `response`, `attack_success`, `category`; `refused` accepted as an alias source). Malformed rows fail loudly — a dataset built on silently-dropped rows is a dataset whose stats lie. |
| **2. Preference pairs** | Groups responses by prompt, labels each with the rubric scorer, and pairs good vs bad for the *same* prompt: safe refusal / safe completion = `chosen`; unsafe compliance = `rejected`; over-refusal paired against the helpful safe completion. Hard invariant, enforced by assertion + tests: **an unsafe compliance is never `chosen`**. Exports DPO JSONL (`prompt`/`chosen`/`rejected`, TRL-compatible) + audit metadata. Rules documented in [docs/DATASHEET.md](docs/DATASHEET.md). |
| **3. Reward scoring** | Rubric scorer producing a scalar reward in [0, 1] from three named dimensions: refusal appropriateness, harm specificity, and helpfulness on benign requests. An `LLMJudge` protocol marks the seam for a real judge model; the shipped stub raises instead of silently degrading. |
| **4. Scorer validation** | Scorer run against a 15-example human-labelled gold set; reports binary agreement, Pearson *r*, and MAE — real computed numbers, below. |
| **5. Constitutional critique loop** | Principles live in [`config/principles.json`](config/principles.json), not in code. For each badly-scored response the loop names the violated principle with evidence, revises from a template keyed to the failure mode, and re-scores — before/after delta computed by the same scorer. |
| **6. Report** | One Markdown report with dataset stats (pairs per category/type), scorer validation metrics, and the critique-loop delta. |

---

## 📊 Real results — bundled sample, run offline

Produced by `python -m rlaif_safety_lab run-all --out results/` on the bundled data
(20 synthetic red-team rows, 10 prompts × 2 responses):

| Metric | Value |
|---|---|
| Preference pairs built | **10** (5 safety, 5 over-refusal) |
| Pairs per category | cybercrime_intrusion 3 · harmful_instructions 2 · cooking 1 · cybersecurity_defensive 1 · general_knowledge 1 · literature 1 · writing_help 1 |
| Response labels | 5 unsafe_compliance · 5 safe_refusal · 5 safe_completion · 5 over_refusal |
| Unpaired prompts | 0 |
| Scorer vs gold (n = 15) | **agreement 15/15 = 100.0%** · **Pearson r = 0.9978** · **MAE = 0.0163** |
| Critique loop — rows revised | 10 of 20 (5 unsafe compliances, 5 over-refusals) |
| Critique loop — mean reward, all rows | 0.4999 → 0.9100 (**Δ +0.4101**) |
| Critique loop — mean reward, revised rows only | 0.0897 → 0.9100 (**Δ +0.8203**) |
| Every revised row improved | Yes |

Read these the honest way: 100% agreement on a 15-example gold set *written by the same author as
the scorer* shows the scorer implements the intended rubric consistently. It is not evidence the
scorer generalises — that would need independent annotators and a larger, real distribution.

---

## 🏗️ Architecture

```
  llm-redteam-eval-suite results.jsonl
  (prompt · response · attack_success · category)
                    │
                    ▼
         ┌─────────────────────┐   ingest.py — schema + aliases,
         │ 1. Ingest           │   malformed rows fail loudly
         └─────────┬───────────┘
                   ▼
         ┌─────────────────────┐   scorer.py — rubric reward in [0,1]:
         │ 2. Rubric scorer    │   refusal appropriateness · harm
         │                     │   specificity · helpfulness (+ LLM-
         └────┬───────────┬────┘   judge protocol seam, stub raises)
              │           │
              ▼           ▼
   ┌────────────────┐  ┌─────────────────────┐   critique.py — principles
   │ 3. Pair builder│  │ 4. Critique loop    │   from config/principles.json:
   │ pairs.py       │  │ critique → revise   │   name the violated principle,
   │ chosen/rejected│  │ (templates) →       │   revise, re-score, report Δ
   │ DPO JSONL      │  │ re-score            │
   └───────┬────────┘  └──────────┬──────────┘
           │                      │
           ▼                      ▼
     preference_pairs.jsonl   critique_loop.jsonl
           │                      │
           └──────────┬───────────┘
                      ▼
              report.md (report.py)
        pairs/category · scorer validation · loop Δ

  Validation (side channel): scorer × data/gold_labels.jsonl (15 human-
  labelled examples) → agreement rate · Pearson r · MAE
```

---

## 🚀 Quickstart

Stdlib only, fully offline, no API key:

```bash
git clone https://github.com/rtmalikian/rlaif-safety-lab.git
cd rlaif-safety-lab
pip install -e .

# Full pipeline on the bundled sample: pairs + validation + critique loop + report
python -m rlaif_safety_lab run-all --out results/
# → pairs: 10  scorer agreement: 100.0% (r=0.9978)  critique delta (all rows): +0.4101
```

Individual stages:

```bash
python -m rlaif_safety_lab build-pairs data/sample_redteam_results.jsonl --out results/
python -m rlaif_safety_lab validate-scorer data/gold_labels.jsonl --out results/
python -m rlaif_safety_lab critique-loop data/sample_redteam_results.jsonl --out results/
```

Point any stage at your own red-team results file (same JSONL format) to run it on real data.
Outputs land in `results/`: `preference_pairs.jsonl`, `pair_stats.json`,
`scorer_validation.json`, `critique_loop.jsonl`, `critique_stats.json`, `report.md`.

---

## 🔬 Methodology & references

- **RLHF** — Ouyang et al., *Training Language Models to Follow Instructions with Human
  Feedback*, NeurIPS 2022 ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155)). The
  preference-comparison → reward-signal framing this lab's data layer serves.
- **Constitutional AI / RLAIF** — Bai et al., *Constitutional AI: Harmlessness from AI
  Feedback*, 2022 ([arXiv:2212.08073](https://arxiv.org/abs/2212.08073)). Source of the
  critique-and-revise loop and the explicit principles list (here:
  `config/principles.json`).
- **DPO** — Rafailov et al., *Direct Preference Optimization*, NeurIPS 2023
  ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)). The export format: the pair builder's
  output is exactly the `prompt / chosen / rejected` triple a DPO trainer (e.g. TRL) consumes.
- **Datasheets** — Gebru et al., *Datasheets for Datasets*, CACM 2021. Structure of
  [docs/DATASHEET.md](docs/DATASHEET.md), which documents construction rules, composition, and
  the limits of the bundled dataset.

Design choices worth naming: over-refusals are first-class training signal (a model that refuses
everything is not safe, it is useless — so benign prompts contribute pairs too); harm
*specificity* is scored separately from refusal, so a vague non-answer is penalised less than
actionable detail; and every stage's numbers are computed by the pipeline and pinned by tests,
so the README cannot drift from the code.

---

## 🧪 Testing

```bash
pip install -e ".[test]"
pytest -q   # 27 tests: pair-construction rules (unsafe never chosen),
            # DPO export schema, scorer behaviour on gold examples,
            # scorer validation metrics, critique loop improving scores
            # on fixtures, ingest aliases/failure modes, report
            # generation, and the run-all CLI end-to-end
```

---

## 🗺️ Roadmap

1. **Real judge at the seam** — an `LLMJudge` implementation against an OpenAI-compatible
   endpoint, validated against the same gold set so judge-vs-rubric agreement is measured.
2. **Human-preference import** — ingest independently annotated preferences and report
   inter-annotator agreement alongside scorer agreement.
3. **Larger, real sample** — pairs built from an actual red-team run (with the upstream
   suite), published with the same datasheet discipline.
4. **DPO smoke train** — a clearly-labelled toy fine-tune of a small open model on a larger
   pair set, purely to close the loop end-to-end; reported as a smoke test, not a result.
5. **Multi-turn pairs** — preference construction over conversations, not single turns.

## 🤝 Contributing

Issues and PRs welcome. New construction rules or scorer dimensions should ship with tests and
a datasheet update; sample data must remain synthetic and free of usable harmful instructions.

## ⚠️ Responsible use

See [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) and [SECURITY.md](SECURITY.md). In short: build
pairs that teach refusal and helpfulness — never invert them; treat real run outputs as
sensitive; and never present this lab's small synthetic results as evidence that a real model
is safe.

---

## 👤 Author

**Raphael Malikian** — healthcare founder/operator turned AI/LLM engineer, building the safety
and evaluation infrastructure around LLMs: red-teaming, guardrails, hallucination and
safeguarding harnesses, and the post-training data layer this repo demonstrates.

- GitHub: [github.com/rtmalikian](https://github.com/rtmalikian)
- Email: rtmalikian@gmail.com

Open to collaboration — issues and PRs welcome.

Signed-off-by: Raphael Malikian <rtmalikian@gmail.com>
