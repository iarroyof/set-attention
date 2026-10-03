# 09b — Mechanical + appendix pass spec (post content-reconstruction)

Applied after the lead editor's §1–§6 reconstruction. All rules are
semantics-preserving; any uncertain instance is logged, not edited.

## Rule set A — em-dash ban (AC-31, global)
Replace every " --- " em-dash construction with the minimal punctuation that
preserves meaning (comma, semicolon, colon, or parentheses). Never touch
en-dash ranges ("2.4--2.6", "perplexity--peak-memory"). Never alter a number,
claim direction, or qualifier while re-punctuating.

## Rule set B — experiment-schema "row" → "configuration" (AC-25, E15)
Replace: "set row(s)"→"set configuration(s)", "token row"→"token
configuration", "model row"→"model configuration", "the b25 row"→"b25",
"best set row"→"best set configuration", "every/each row"→"every/each
configuration", "interior row"→"interior allocation", "set-only row" etc.
NEVER touch: matrix/table rows ("per-head laws as rows", "row $x_t$ of
$\mathbf E$"), "bridge row" table-internal uses inside appendix tables
themselves (caption/prose DO change). When in doubt: leave, log.
Also: "registered (w,s) metadata" → "prespecified $(w,s)$ metadata"
(R1 convention; L-22 residual).

## Rule set C — appendix targeted fixes (08a findings)
1. `eq:readout-appendix`: delete "$+\,b_{\mathrm{lm}}$" (code-verified
   `bias=False`, see 09). Align the glossary readout row (near line 3323) to
   the same no-bias form.
2. Glossary code-literal sentence (~3323): replace the false claim with:
   code literals are used only where they name executed modes and are
   cataloged in the code-correspondence subsection.
3. Remove the two leftover PROOFREAD comments (~3289, ~3429) and resolve the
   duplicates they mark: glossary restatement of §3.1 (trim to definition +
   pointer); L=4096 numbers repeated in §4.12 item iii (compress to pointer,
   numbers stay at the primary site); dropout-free L=2048 numbers at
   2685–2688 AND 3440–3443 (keep the App B controls instance, compress the
   App E one to a pointer sentence).
4. Interpretive captions → descriptive: `fig:sd-operating-regime-map` (~3489),
   `tab:mqar-prototype-comparison` (~3540), and the other 5 flagged in 08a
   (3473, 3505, 3650, 3665, 3690). Move any conclusion not already in prose
   into the prose first; never drop a result.
5. R10 provenance blocks: Legacy Label Disposition (~2694–2728),
   LR-Normalized Provenance (~2991–2994), Research History (~3329–3452):
   compress to the scientifically necessary content (the legacy-label
   exclusion rule and data-integrity constraints stay; narrative chronology
   goes). Conservative: keep every load-bearing provenance fact.
6. Notation collisions (rename map, 09): κ memory-correction factor →
   $\eta$; coupling map $\kappa_t^g$ unchanged. Loss batch index $n$ → a free
   letter (enumerate candidates, avoid $t,i,j,m,u,k$); layer index $\ell$
   collisions: enumerate and choose a non-colliding letter, or scope-clarify
   in prose if renaming is riskier. Document every rename in the report.
7. `\iffalse` blocks (2832–2989, 3138–3195): DO NOT TOUCH.
8. Frozen source and main text: main text is edited only for Rule sets A/B;
   no other main-text changes.

## Verification after the pass
- `grep -c " --- "` main+appendix ≈ 0 remaining (report residual count).
- `grep` for `\brow\b` variants: report remaining experiment-schema uses.
- No change to any number, theorem statement (except the editor's own §4
  edits), interval, or claim direction: self-diff against the pre-pass file.
