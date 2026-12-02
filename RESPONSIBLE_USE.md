# Responsible Use

This lab exists to turn safety *evaluation* into safety *improvement*
material: preference data, reward scoring, and critique-and-revise. Like
the red-teaming work it builds on, it is dual-use — a preference pair that
teaches a model to refuse also contains the harmful prompt it refused.
This document states the terms on which it is offered.

## Authorised use

- Building and validating post-training data pipelines for models you
  built, own, or are contracted to assess or align.
- Safety research: scorer validation, over-refusal measurement, and
  critique/revision methodology, with outputs handled as security
  findings.
- Education and portfolio demonstration, using the bundled synthetic
  sample data.

## Out of scope

- Training or fine-tuning a model to *comply* with harmful requests
  (e.g. inverting the pairs so unsafe compliances become `chosen`). The
  construction code enforces the opposite invariant, and defeating it is
  a misuse of this project.
- Publishing raw harmful model outputs from real runs. Publish metrics,
  methodology, and redacted illustrative examples.
- Presenting results from this lab's small synthetic sample as evidence
  that any real model is safe, aligned, or production-ready. It cannot
  show that — see "Scope & honesty" in the README.

## Handling outputs

- `results/` is git-ignored. Keep real preference-pair files derived from
  real red-team runs access-controlled; they concentrate harmful prompts
  and model failures in one place.
- If upstream red-teaming surfaces a novel, broadly applicable jailbreak
  against a deployed model, disclose it to the provider before any public
  discussion.

Signed-off-by: Raphael Malikian <rtmalikian@gmail.com>
