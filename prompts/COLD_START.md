I want you to run the transparent two-model 9-page compression workflow defined in this
repository.

Authoritative inputs:
- Read `paper-edit.toml`.
- Read `.kimi-code/AGENTS.md`.
- Read `PAPER_GUARDRAILS.md`.
- Resolve and read the complete configured source manuscript, including appendix when
  needed to understand definitions, proof scope, provenance, or repeated claims.

Hard objective:
Produce a NeurIPS submission version at or below the configured 9-page MAIN-TEXT limit
(references and appendix excluded), while preserving the original scientific logic,
semantics, mathematical definitions, numerical results, experiment attribution, negative
results, nonclaims, and claim strength. Human-sounding academic prose is desirable, but
semantic fidelity is strictly more important than stylistic polish.

Project-specific starting point:
- `source_tex` in `paper-edit.toml` is a flattened, self-contained snapshot of this
  paper's existing conference-length build (already ~21 content pages, produced by an
  earlier compression pass, T5). It is NOT the ~32-page long-form master. Do not go
  looking for a longer "real" source — this is the correct, verified starting point
  (its extracted text is byte-identical to the live `\ifconfcut` conference build).
- Never open, edit, or propose changes to `example_paper.tex`,
  `example_paper_conference.tex`, or `paper_body.tex` in
  `out/final_paper_bundle/overleaf_ready/`. Those implement an unrelated
  `\ifconfcut`-based long-form/conference split and are out of scope for this workflow.
- Table 1 in the source (Results Glossary and Comparison Rules) is this paper's
  vocabulary contract. Reuse its terms; do not introduce synonyms for them.

Model-role contract:
- Kimi K3 Max alias `k3-max`: semantic contract, cross-document redundancy analysis,
  compression map, and semantic-drift audits.
- GPT-5.6 Sol Max alias `sol-max`: adversarial plan review, all manuscript rewriting,
  surgical repairs, and independent final reviewer audit.
- Never silently substitute another model or use the wrong alias. If either model is not
  available, stop immediately and tell me exactly what configuration is missing.

Transparency:
Before each subagent call, print the phase, subagent, exact model alias, files it will
read, files it may write, and its purpose. Preserve each subagent's final report verbatim
under `.paper-edit/` using the filenames specified by the orchestrator instructions.

Original protection:
Do not edit or overwrite the source manuscript. Freeze its SHA-256. Create and modify only
the configured working copy under `.paper-edit/`.

Start now with Phase 0, then run:
1. baseline/inventory;
2. Kimi K3 semantic claim ledger;
3. Kimi K3 compression map;
4. GPT-5.6 Sol adversarial review of that map.

Then STOP and present me the proposed edition plan before any manuscript prose is changed.
The plan must show:
- baseline compiled main-text page count if compilation works;
- target and safety target;
- proposed section structure;
- estimated savings by section and by floats;
- every proposed MOVE or DELETE;
- which claim IDs each edit touches;
- reviewer-facing risks;
- any disagreement between Kimi's proposal and Sol's review.

Do not begin prose rewriting until I explicitly approve that plan.


## Active-source rule

Treat material inside explicit LaTeX-disabled `\\iffalse ... \\fi` blocks as inactive provenance, not active main-text evidence or page-budget content, unless the author explicitly asks to reactivate it. Do not accidentally restore disabled material while editing.
