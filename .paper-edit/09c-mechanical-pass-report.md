# 09c — Mechanical + appendix pass report (paper_9p.tex)

Pass applied to `.paper-edit/paper_9p.tex` per `09b-mechanical-pass-spec.md`,
`09-execution-notes.md`, and `08a-appendix-scan-kimi.md`. Pre-pass SHA-256:
`2426bb39a0fc8eb8423275bdfde6bc4dd0caa5ad4735e8ee48b3d110837d2bb5` (3756
lines); post-pass SHA-256:
`0b469e064d792a789c6e2c25bc8a0a9f11e57bcc4dffceac3e91f0c07c1d3230` (3669
lines). A pre-pass byte copy was kept at `/tmp/paper_9p_prepass.tex` for the
self-diff (verification section below).

Note: 08a line numbers were stale (lead editor's reconstruction shifted
everything); all findings were re-located by content. The `\iffalse` blocks
verified at lines 864–1232 (main text), 2883–3040 and 3189–3246 (appendix,
pre-pass numbering) were never edited (md5-identical after the pass).

## Rule set A — em-dash ban (AC-31)

44 `---` instances replaced with minimal punctuation (12 colon, 4 semicolon,
13 comma, 15 parentheses; parenthetical pairs count as two instances).
Main text 27 instances, appendix 17.

Residual ` --- ` (spaced): **1** — the table missing-data cell
`& --- \\` in `tab:mrp2-ar-hits` (line 2834), a "no value" marker, not prose
punctuation; left, logged. Residual unspaced `---`: 2, both inside the
main-text `\iffalse` block (lines 1060–1061), not touched by design.
En-dash ranges (`2.4--2.6`, `b0--b100`, `$0.8956$--$0.8974$`, etc.) untouched.

## Rule set B — experiment-schema "row" → "configuration"

Active-region word occurrences of `row/rows`: 152 before → **30 after** (all
30 residual are protected matrix/table/record/run-count/symbol senses, listed
under "left alone" below). Renames applied (old → new, occurrences):

- `set row(s)` → `set configuration(s)` ×41; `set-row` → `set-configuration` ×1
- `token row` family → `token configuration` ×11 (`matched token row` ×3,
  `the token row('s)` ×5, `a token row` ×1, `than token rows` ×1, plus
  `token and set rows` subsumed)
- `mixed row(s)` → `mixed configuration(s)` ×5
- `active row(s)` → `active configuration(s)` ×6
- `every row` → `every configuration` ×6
- `all-fine row` ×2, `all-coarse row` ×1, `moderate-blur row` ×3,
  `best-quality row` ×3, `coarse-heavy rows` ×1, `language-model row` ×1,
  `all-fine b0 row` ×1, `a b75 row` ×1 → corresponding `configuration` forms
- `the b25 row` → `b25` ×3
- `interior row(s)` → `interior allocation(s)` ×2
- `reported row(s)` → `reported configuration(s)` ×3
- `model row` → `model configuration` ×2 (glossary definition row; the
  capitalized `Model row &` table headers at 2810/2832 are table-internal and
  were preserved per spec)
- `token-attention row` → `token-attention configuration` ×1
- `LCA row(s)` → `LCA configuration(s)` ×3 (514, 1255, 2302; the record-table
  sense "largest LCA rows" at 3140 left)
- singles: `WikiText-2 matrix row` ×1, `WikiText-2 rows` ×1, `rows at this
  length` ×1, `both rows` ×1, `any row reported` ×1, `order rows by
  validation loss` ×1, `those rows` ×1, `all five rows` ×1, `the six rows of
  an island` ×1, `order rows by quality` ×1, `that row` (glossary replicate)
  ×1, `a \emph{row}` (Research History definition) ×1, `A row that could not
  run` ×1, `why rows are compared` ×1, `four rows per dataset` ×1, `these
  rows are` ×1, `these rows test` ×1, `the row still does not learn` ×1
- heading: `Why the First Set Rows Stayed at Chance` → `Why the First Set
  Configurations Stayed at Chance` (label `sec:results-lca-calibration` kept)
- in C4 caption rewrites: `Censored rows` → `Censored cells` (figure-matrix
  sense), `short and bridge rows` → `short and bridge islands`, `the first
  feasible moderate-blur row` → `the feasible set cells begin at b50`,
  `the interior selected row` → `the interior point selected`
- `registered $(w,s)$ metadata` → `prespecified $(w,s)$ metadata` ×1 (R1/L-22)

## Rule set C — appendix targeted fixes

1. **b_lm (E-5, faithful-to-code, `bias=False`).** Removed `$+b_{\mathrm{lm}}$
   at four sites: `eq:readout-appendix` (spec-mandated), the restated readout
   equation in `sec:mrp6-anchor-span`, the inline restatement in the proof of
   `thm:contextual-path-factorization` (with "the anchor and the bias cancel"
   → "the anchor cancels"; the bias cancelled in the difference anyway, proof
   unchanged in substance), and the premise of `cor:loss-sensitivity-pooling`.
   Rationale for exceeding the literal two-site spec: leaving the bias in
   equations that cite or restate `eq:readout-appendix` would have created a
   direct internal contradiction with the author-resolved ruling (09). The
   glossary readout row already had the no-bias form ($f_t=h_t^{(0)}+W_o r_t$,
   "then decoded by $W_{\rm lm}$"); verified, no change needed. `b_lm` now: 0
   occurrences.
2. **Glossary code-literal sentence.** Replaced the false claim ("the code
   literal appears only in the appendix code correspondence") with: code
   literals are used only where they name executed modes and are cataloged in
   the code-correspondence subsection (pointer added).
3. **PROOFREAD comments and duplicates.** Both comments removed
   (glossary + L=4096). Glossary: the four restating rows (blur allocation,
   candidate fiber, score mode/routing bandwidth, PPL/NLL/peak VRAM) trimmed
   to definition + pointer (Section~\ref{sec:exp-setup},
   \ref{sec:model-overview}, Appendix~\ref{sec:bank-topology},
   \ref{sec:routing-operator}); the duplicated `dense`/`candidate_gather`
   mechanics sentence removed (it lives in Appendix A, and its undefined
   `$T$` shape symbol went with it). "Where the line stands": L=4096 numbers
   (0.9448±0.0029 vs 0.9461±0.0315, −13.7% peak VRAM, tenfold variance,
   0.9680±0.0046) and dropout-free L=2048 numbers (0.880 → 0.936±0.007, ~25%)
   compressed to pointers; numbers remain at their primary sites (main text
   §5.4, and Appendix B `sec:mrp6-limitations` controls paragraph,
   respectively — the App B instance kept per spec).
4. **Interpretive → descriptive captions (7).** `fig:sd-blur-path-frontier`,
   `fig:sd-operating-regime-map`, `fig:sd-group-routing-diagnostics`,
   `tab:mqar-prototype-comparison`, `fig:lca-blur-frontier`,
   `tab:lca-topk-bandwidth`, `fig:lca-topk-bandwidth`. Every dropped
   conclusion was verified to already exist in main-text prose (§5.2, §5.3,
   §5.4) before removal; no result was dropped. The operating-regime-map
   caption keeps factual per-island cell readings (sign of the PPL
   difference, the four larger-island improvements, feasibility at
   L4096/B4), reworded to match main-text claims exactly.
5. **R10 provenance blocks.**
   - Legacy Label Disposition: 30-line longtable replaced by one paragraph
     keeping the load-bearing content: legacy labels are deprecated and
     survive only in archived artifacts; no reported claim depends on them;
     the two retired-because-invalid statements (pooling gradient
     decomposition, Jacobian sandwich bound) are named as nonclaims; legacy
     residual policies / noncausal fiber / inactive backends excluded, with a
     pointer to the code-correspondence table. (No `\ref` to
     `tab:mrp6-legacy-disposition` or `sec:mrp6-legacy-disposition` existed.)
   - LR-Normalized Matched-Grid Provenance: already a single sentence whose
     entire content is the load-bearing exclusion/provenance fact (external
     artifact paths + current-comparison pointer); left unchanged.
   - Research History: 139 lines → ~60. Narrative chronology (Phase 1–6
     framing, "the campaign began", "we retracted the corresponding internal
     report", meta-justification preamble) removed. Kept: the vocabulary
     definitions used elsewhere (`registered`, `configuration`, `island`,
     `censored`, `probes`, `budget confound`, `trajectory probe`,
     `best-of-trajectory`), the phase outcomes as pointers to the main-text
     sections, and the full tokenizer-matched-transfer paragraph (a
     never-run, approval-gated registered protocol — a nonclaim bounding the
     paper's scope; only its duplicated one-tokenizer/one-budget preamble was
     trimmed, that fact lives in §6).
6. **Notation renames (per 09 rename map, occurrence-enumerated).**
   - memory-correction `κ = 1/(K n_t B)` → `η` ×9 (prop:refined-memory-law
     statement+proof). Coupling map `κ_t^g` unchanged (5 occurrences, Tier B).
   - coarse-head fraction `p` → `ρ` ×16: leftovers of the lead editor's E-2
     rename found in App B (`thm:exact-dense-score-memory` statement and
     proof, `prop:refined-memory-law` cross-reference,
     `prop:matrix-regularities` item 1). Same authorized rename; the distinct
     Boltzmann-law `p(τ)` (thm:boltzmann-maxent area) untouched. ρ verified
     free of collision (its prior uses are the coarse-head fraction itself
     and the reference law `ρ_t^{u,g}` in Tier B, a different object with a
     distinct decorated form).
   - layer index `ℓ` → `λ` ×9 (block recurrences `eq:block-attention`/
     `eq:block-ffn` and `for ℓ=0,…,K−1`; caption symbols `h_t^ℓ`, `q_t^ℓ` in
     `fig:benchmark-lm-paths`, `fig:benchmark-lca-paths`). λ was free (0
     prior occurrences). Logits `ℓ_t` kept (load-bearing, Theorem 1);
     pooling logits `ℓ^{pool,g}` kept (distinct superscripted object).
   - loss batch index `n` → `β` ×3 (the `\sum_{(n,t)}` / `x_{n,t+1}` /
     `x_{n,\le t}` in the training objective, `sec:lm-head`). β was free;
     Theorem 4's coarse-head count `n` untouched (verified all six `n`-sites:
     main text ×2, App B ×4).
7. `\iffalse` blocks: untouched (md5-verified ×3).
8. Main text: only rule sets A/B applied (verified, see below).

## Residual counts

- ` --- ` (spaced): **1** (table missing-data cell, line 2834 — left, logged).
  Unspaced `---`: 2, both inside the main-text `\iffalse` block.
- Experiment-schema `row` in active text: **0**. Residual `row/rows` word
  occurrences: 30, all protected senses (matrix rows: 347, 546, 1411 ×2,
  1964, 2185, 2188, 2200, 2202, 3450; table-internal headers/columns: 2810,
  2832, 3052, 3105, 3519; record-table/artifact row-count senses: 3036, 3045,
  3082, 3084, 3088, 3097, 3122, 3140 ×2, 3142; run-count senses: 671
  ("18 primary rows" = 6 configurations × 3 seeds), 3545 ("36-row calibration
  matrix"); symbol `$b_{\mathrm{row}}$` at 2321; diagram phrase "causal atom
  rows" at 3309).

## Uncertain / left alone (for the lead editor)

1. `& --- \\` missing-data table cell (2834): a glyph, not prose; replacing
   it would alter table content.
2. `$b_{\mathrm{row}}$ / $b_{\mathrm{token}}$` (2321): math symbol whose
   subscript is the old schema word; renaming math symbols was not in the
   map. (Candidate: `$b_{\mathrm{set}}$`.)
3. "causal atom rows" (3309, `fig:benchmark-lca-paths` caption): ambiguous
   between diagram-internal rows and the atom chain; left.
4. "18 primary rows" (671) and "36-row calibration matrix" (3545): run-count
   (configuration × seed) senses; "configuration" would falsify the counts.
   If a word change is wanted, "run" is the accurate term.
5. Fiber endpoints `ℓ_t^g`/`ν_t^g` (1830, 1843–1844): after the layer-index
   rename, a two-way ℓ collision with logits `ℓ_t` remains; the endpoints are
   locally defined inside one lemma+proof ("the two sides of
   eq:fiber-interval"), so per 09's scope-clarify option they were left.
6. Cross-reference type mismatch `Lemma~\ref{prop:empty-strict-past-fibers}`
   (label sits on a `lemma` environment; refs at 1346-area, 1469, etc.):
   noted in 08a, not in this pass's rule sets.
7. `registered` as a defined term elsewhere (registered matrix/recipe/
   implementation): only the `(w,s)` metadata instance was mandated (R1/L-22).
8. R10 line-level phrasings outside the three mandated blocks ("active
   branch" at 1318, host nicknames/launcher talk in Compute Resources,
   campaign-phase table at 3052–3090, "approval-gated" at the tokenizer
   paragraph): out of this pass's scope; the tokenizer nonclaim was kept
   deliberately (guardrail: do not erase nonclaims).
9. Borderline interpretive captions not among the mandated seven:
   `fig:benchmark-lca-paths` ("The figure therefore separates…"),
   `fig:benchmark-mqar-paths`, `fig:sd-mechanism-allocation` ("favorable
   quadrant is lower/right" reading aid). Left.
10. R28 near-variant seed/CI boilerplate in five captions: not in rule sets.
11. "set row" → "set configuration" was applied inside two table *cells*
    (3129 experiment-family description; 2687-area code-correspondence "any
    reported row" → "any reported configuration") — these are prose content
    of cells (experiment-schema sense), not the table-internal "row of this
    table" sense; flagged here for transparency.

## Verification (no number/claim/interval/qualifier changed)

- Byte-identity checks: three `\iffalse` blocks md5-identical; §4 theorem
  environments (lines 396–479, all four) md5-identical.
- `diff /tmp/paper_9p_prepass.tex paper_9p.tex`: 336 removed / 249 added
  lines. Every diff line carrying a digit was inspected: all are (a) rule-B
  renames on lines that happen to contain numbers, (b) em-dash
  re-punctuation, (c) the mandated C3 removal of duplicated numbers (each
  verified present at its primary site: main text 824–831 for the L=4096
  set; App B `sec:mrp6-limitations` for the L=2048 dropout-free set), or
  (d) the deleted PROOFREAD comment text itself. No number, interval, or
  claim direction was altered in place; no qualifier touched.
- Main-text-only diff (lines 1–1304, pre-`\appendix`): contains only rule-A
  punctuation changes and rule-B renames; no other main-text change.
- Symbol counts: `κ` 14→5 (only the coupling map remains), `η` 0→9,
  `ρ` 31→47 (+16 renames), `ℓ` 30→21, `λ` 0→9, `β` 0→3, `b_{\mathrm{lm}}`
  4→0, `PROOFREAD` 2→0.
- LaTeX structure sanity (no compile, per instructions): `\begin`/`\end`
  counts 178/178 with identical environment multisets; all cross-references
  introduced in this pass resolve to exactly one `\label` each
  (`sec:results-lca-calibration`, `sec:mrp6-code-correspondence`,
  `sec:mrp6-limitations`, `sec:exp-setup`, `sec:bank-topology`,
  `sec:routing-operator`, `sec:model-objects`, `sec:results-lca-frontier`,
  `sec:results-natural-ar`, `sec:results-sd-grid-final`).
