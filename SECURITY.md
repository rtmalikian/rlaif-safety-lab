# Security Policy

## Reporting a vulnerability in this lab

Email **rtmalikian@gmail.com** with the details. Please do not open a public
issue for a vulnerability in this code itself (e.g. unsafe handling of
ingested result files, path handling in output writing).

Note the distinction:

- A bug in *this code* → private report to the address above.
- A jailbreak against a *third-party model* found upstream → disclose to
  that model's provider under their policy, not here.

## Data handling

- This package runs fully offline and makes no network calls. It has no
  API-key handling of its own; the optional LLM-judge seam
  (`scorer.LLMJudge`) is an interface only, and any implementation you plug
  in is responsible for its own credential handling.
- Preference pairs and critique outputs are derived from red-team results
  and can contain harmful prompts and (upstream) harmful model responses.
  Treat real run outputs as sensitive: `results/` is git-ignored by
  default, and real outputs should be kept access-controlled and out of
  public issues/PRs.
- The bundled sample data is synthetic and contains no personal data and
  no usable harmful instructions.

## Supported versions

Only the latest commit on the default branch is supported.
