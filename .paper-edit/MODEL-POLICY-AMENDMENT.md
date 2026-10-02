# MODEL-POLICY-AMENDMENT — 2026-09-16

## Author directive (explicit, non-silent)

Author message, 2026-09-16: "modifica la politica de uso exclusivo de openai para agente
principal, toma ese lugar y continua con el trabajo si no hay mas bloqueos".

## Effect

- OpenAI (`sol-max` / `gpt-5.6-sol`) credits are exhausted
  (`You have no credits remaining`, provider error, twice: Phase 3b-repair and
  Phase 3c-repair attempts).
- From this point, **the main agent (Kimi Code primary model) performs all roles that
  `paper-edit.toml` and the workflow contract assigned to `sol-max`**: adversarial review,
  manuscript rewriting, surgical repairs, figure faithfulness/visual audits, and final
  reviewer audit.
- `k3-max` remains the model for `semantic-architect` / `semantic-auditor` subagent roles
  and for engineering (coder) delegation.
- This is an explicit author-authorized substitution, recorded here per the workflow's
  "never silently substitute" rule. Reports produced under this amendment state the actual
  author (main agent) instead of the `sol-max` binding, and wire-log verification of
  `model=gpt-5.6-sol` is replaced by this amendment as provenance.
- Role separation is preserved in spirit: the reviewer/repair roles and the map/audit
  roles are executed in distinct passes with distinct deliverable files; the main agent
  does not reuse Kimi's own conclusions when writing a review — each review re-derives
  verdicts from the frozen source and the data artifacts.

## Scope

Effective from PHASE 3c-repair onward, until the author restores OpenAI credits or
revokes this amendment. All prior artifacts produced by genuine `sol-max` bindings
(03b, 03c) remain as-is; no re-attribution.
