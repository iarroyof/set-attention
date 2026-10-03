# 09 — Execution notes: author decisions (2026-10-02) and resolutions

Author replies to the PASS-4 checkpoint (verbatim substance):

- **E-1 title**: AFFIRMATIVE → new title "Multi-Resolution Set Routed Attention".
- **E-2 theorem editing**: AFFIRMATIVE → A3 byte-verbatim mandate relaxed for this
  reconstruction; theorem statements may be edited (remove code literals per AC-35,
  rename coarse-head fraction $p$, generalize $(w,s)$ per AC-38, name $A(n)$/$E(n)$
  per AC-41). Every edit re-verified by diff against the frozen source; mathematical
  content unchanged.
- **E-3 N-F3 in Intro**: CLARIFIED — the strikeouts targeted the specific experiment
  numbers/notation (undefined before Experiments), not the statistical fact itself.
  Abstract/Intro may state the paired result in general terms, as papers typically do
  (counts in words: "excludes zero in favor of the mostly-fine allocation at three of
  ten configurations, in favor of token attention at one, overlapping at the
  remaining six"); island codes and B16 stay out of Intro; named-island register
  remains in §5.2 / F2 caption / §6.
- **E-4 F2 regeneration**: AFFIRMATIVE (CI-exclusion encoding per AC-15).
- **E-5 $b_{\mathrm{lm}}$**: VERIFY IN CODE — done, see below.
- All other items (E11 thin-anchor sentence, AdaMRA citation, row→configuration,
  em-dash ban, appendix fixes, notation rename map): AFFIRMATIVE.

## b_lm verification (E-5) — RESOLVED

`src/models/set_only/set_only_lm.py:589`: `self.lm_head = nn.Linear(d_model,
vocab_size, bias=False)`; forward path returns `self.lm_head(token_repr)` (:1413).
The anchor pre-encoder (`CausalPreEncoder`, :57) is also `bias=False` and is disabled
in the reported configuration. **The executed model has no LM-head bias.** Ruling:
main-text equation `$\ell_t=W_{\rm lm}f_t$` is faithful; Appendix A
`eq:readout-appendix` loses `$+b_{\mathrm{lm}}$`; the glossary row is aligned to the
same no-bias form. This is a faithful-to-code correction, not a science change.

## Notation rename map (approved in principle; applied globally with diff verification)

- Theorem 3 coarse-head fraction `$p$` → `$\rho$` (main text + App B proofs; ρ verified
  free in both). Rationale: AC-38 collision with probability ($p_{\mathrm{next}}$, $p_t$).
- Appendix-internal collisions (08a): memory-correction κ (App B, ~2272) → `$\eta$`;
  coupling map `$\kappa_t^g$` keeps κ (indexed usage, distinct). Layer index `$\ell$`
  vs logits `$\ell_t$` vs fiber endpoint: logits `$\ell_t$` stay (load-bearing in
  Theorem 1); layer superscript `$(\ell)$` → `$(k)$`→ CONFLICT with top-k… resolved at
  application time by the appendix coder with occurrence enumeration; any choice is
  recorded here before application. Loss batch index `$n$` → `$i$`-free? — resolved
  likewise (Thm 4 `$n$` = coarse heads stays; loss index renamed).
- "row" (experiment schema) → "configuration" globally (94 appendix + ~40 main-text
  occurrences); mathematical "row" (matrix rows) untouched. "island" stays (it is a
  defined term in §5.1) — author questioned only "row" (AC-25).

## F2 redesign (E8 / AC-15)

Add per-cell paired-interval status markers on the b25 column of
`fig_sd_matrix_delta` (the paired register is b25-vs-token only): thick border +
direction marker for the three configurations whose Student-t interval excludes zero
in favor of b25 (L512/B3, L512/B4, L4096/B3); neutral marker for the six overlapping
configurations; B16 not shown (appendix register — caption already notes this).
Caption gains the marker legend. Data source: regenerated `paired_b25_token.tex` /
`tab_paired_b25_token.tsv` (05a), no recomputation.
