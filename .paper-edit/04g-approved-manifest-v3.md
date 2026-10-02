# 04g — Approved Manifest v3 — **STATUS: APPROVED (post-repair). Executable per 04f steps 4–6.**

Date: 2026-09-16. Orchestrator integration of the A1–A5 delta (`.paper-edit/02c-delta-map.md`,
k3-max) through its adversarial review (`.paper-edit/03c-sol-review-delta.md`, sol-max),
under `04f-author-reply-v2.md` (maximum authority) over `04e-approved-manifest-v2.md`.

**Repair round (2026-09-16):** the six REJECTs and fifteen blocking conditions were repaired in
`.paper-edit/02c-repair-map.md` (k3-max, `thinkingEffort=max`, verbatim) and re-reviewed in
`.paper-edit/03c-repair-sol-review.md` with verdict **APPROVE — no REJECT**. Per the author's
directive of 2026-09-16 (`.paper-edit/MODEL-POLICY-AMENDMENT.md`), the re-review and all
subsequent sol-max roles are performed by the main agent (OpenAI credits exhausted; explicit,
recorded substitution). Under 04f step 3 the gate is clean: no REJECT remains, and the interval
audit changes no conclusion beyond the authorized N-F3 weakening. The repair-round conditions in
03c-repair §5 are binding on execution. **Execution-time gates still in force:** raw-data
regeneration must reproduce the paired register 3/1/6 with L3584/B3 overlapping and must not flip
the two borderline route-removal cells; any deviation stops the pipeline at the author gate.

## Gate evaluation (04f step 3 — binding)

04f: continue without stopping only if the review has **no REJECT** and the interval audit changes
**no conclusion** beyond the authorized N-F3 weakening (3/10 b25, 1/10 token, L3584/B3 overlap).

**Result (repair round, 2026-09-16): CONTINUE.** Phase 3c-repair's verdict is **APPROVE — no
REJECT** (`.paper-edit/03c-repair-sol-review.md`). Therefore:
- **table regeneration is authorized** (04f step 4), with the regeneration-time gate (paired
  register must come out 3/1/6 with L3584/B3 overlapping; borderline route-removal cells must not
  flip);
- **F1/F2 production is authorized** (step 5) after regeneration, with the post-generation
  faithfulness/visual audit;
- **Phase 4 prose editing is authorized** (step 6) after both, with the pre-Phase-4 complete
  interval rescan and `\ref` scan (03c-repair §5.3);
- A4 (appendix register pass) remains gated behind the ≤9.0-page milestone plus its own
  map/review/author-approval checkpoint (04f step 7).

### Superseded pre-repair gate evaluation (record, 2026-09-16 morning)

Phase 3c's verdict was **REJECT** (12 APPROVE / 12 APPROVE-WITH-CONDITIONS / **6 REJECT** over 30
determinations), which tripped the stop condition. At that point:
- table regeneration, F1/F2 production, and Phase 4 were gated off;
- this manifest was a repair contract, not an approval.
The repair cycle below resolved all of it.

## Statistical-gate detail (confirmed clean)

The A5 audit itself found **no conclusion change beyond the authorized N-F3 weakening**:
- Paired b25−token recomputation (n=5, t=2.776·sd/√n) reproduced exactly: b25 favored at L512/B3,
  L512/B4, L4096/B3 (last by ≈0.68 PPL); token at L512/B16; six overlap; L3584/B3 −51.8±55.0 no
  longer excludes zero. Both models' recomputations agree with the author's pre-verified values.
- Route removal: exactly 2 zero-containing cells under both conventions at register precision
  (b25 coarse at L1024/B4, L2048/B3); two borderline cells (b25 coarse L512/B3, L2048/B4) stay
  sign-definite by ≈0.011–0.013 nats at register precision — **provisional until raw per-seed
  regeneration; a flip there would itself trip the gate**.
- All other intervals: bootstrap (AR) untouched; t-based figures already consistent; ± stays
  sample SD; checklist (`neurips_checklist.tex:112–114`) already asserts the post-A5 state.
- The gate trips on the six REJECTs (below), NOT on any unauthorized empirical change.

## What survived review (carried forward into the eventual v3 plan)

- A2 moves M-c (router projections/descriptor, incl. the mandatory pre-stack-key/post-stack-value
  sentence) and M-f (D_set/D_g/W_o-identity) approved outright; M-a, M-b, M-e, M-g approved with
  conditions (identical-or-explicitly-mapped displays; NC-27 zero-route clause kept; M shorthand
  defined; gathered/dense equivalence clause kept).
- A1 inventory: editing-only status approved; L,B,D,K,H symbol-vs-value split approved;
  Π_t^g/\widehat Π_t §3 definition sentence approved; G/𝒢 typeface separation approved (B.1
  option 1, G(n)=E(n−1)−E(n) unchanged); h→u rename drop approved (moot after M-b).
- A3: four theorem environments with verbatim statements and the per-theorem interpretation +
  empirical connections approved (with the named-tensors-not-total-VRAM and no-overstrengthening
  conditions).
- A4 deferral itself approved (its own future map + review + author approval).
- A5: single Student-t convention, helper decision (new local `mean_ci95_t` with
  degree-of-freedom-correct critical values; shared `mean_ci95` byte-untouched; only the two
  writers switched), regeneration-from-raw requirement, and the caption/conventions rewrite list
  all approved with conditions.

## Blocking repairs required before any execution (03c §8, all fifteen)

1. **M-d (the decisive REJECT):** restore a code-faithful effective-temperature in the §3 routing
   display — keep τ_{r,eff} in the display (max formula moved to App A) or explicitly define the
   retained symbol as the already-floored effective temperature. Never bare τ_r.
2. **p_next:** make it unambiguous — distribution-valued with a free outcome slot, or explicitly
   the observed-token softmax component.
3. **n collision:** seed count and Theorem-4 coarse-head count need distinct treatment (words or
   distinct symbol).
4. **Definition sites:** add 𝒫_g, any ungrouped M shorthand, and explicit routed head/group/full
   vector definitions before use; `\mathrm{}` semantic subscripts.
5. **Theorem literals:** keep `anchor_span` and `candidate-gather` **verbatim inside** the theorem
   environments; register mappings live outside them.
6. **Line 3902:** repair the active appendix reference to `sec:results-claim-boundary` NOW (or
   keep a compatible alias until A4); full `\ref` scan before Phase 4.
7. **N-F3 site completeness:** the 3/10–1/10–6-overlap register must additionally land in the
   **Introduction** (04f A5 explicitly lists it) — 02c wrongly said no Intro change was needed.
   Sites: Introduction, §5.2, F2 caption, Limitations, regenerated table captions.
8. Correct the A5 inventory item on `summarize_sd_grid_seeded_partial.py` (current script uses t;
   historical pairwise.tsv remains 1.96) and document that split.
9. New local t helper must use degree-of-freedom-correct critical values (not "2.776 for all
   n≤5").
10. Regenerate both tables from raw per-seed observations (not scaled rounded half-widths);
    record exact old/new values and signs in `05a-regenerated-tables.md`.
11. Settle the two borderline route-removal cells from raw values; any flip → author gate.
12. Drop 02c's false universal bound (b50/b75/b100 half-widths ≤0.099); keep the actual sign
    audit (b50 L2048/B3 t-hw ≈0.204, mean 0.682 — conclusion unchanged).
13. Allocation-premise "within one confidence interval" inherits the explicit Student-t
    convention (mandatory, not optional).
14. Complete interval rescan + complete `\ref` scan before Phase 4.
15. Nothing is generated or edited until the repaired delta is integrated into a re-approved
    manifest.

## Repair cycle (executed 2026-09-16)

The delta repair round ran as specified: k3-max repaired 02c against the six REJECTs and the
fifteen blocking conditions (`.paper-edit/02c-repair-map.md`, verbatim) → the main agent
re-reviewed the repair under the recorded policy amendment
(`.paper-edit/03c-repair-sol-review.md`, verdict APPROVE, no REJECT, independent numeric
verification of the paired and route-removal registers included). The gate is clean and this
manifest is approved; the authorized pipeline resumes at 04f step 4 (table regeneration).

## Verification evidence

- Phase 2c/3c (first round): k3-max `model=k3`, `thinkingEffort=max`; sol-max
  `model=gpt-5.6-sol`, `thinkingEffort=max` (wire logs, 2026-09-15/16).
- Repair round: 02c-repair by k3-max (`model=k3`, `thinkingEffort=max`); 03c-repair by the main
  agent under `.paper-edit/MODEL-POLICY-AMENDMENT.md` (author directive 2026-09-16).
- Source and `.paper-edit/paper_9p.tex` both SHA-256
  `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155` (byte-identical, cmp-verified).
- No prose/figure/table/script/checklist file modified or generated during planning. The three
  `\iffalse` blocks remain untouched.

## Artifacts

- `.paper-edit/02c-delta-map.md` (43,670 bytes, verbatim k3-max — superseded by the repair)
- `.paper-edit/notation-inventory.md` (12,679 bytes, editing-only checklist; current version)
- `.paper-edit/03c-sol-review-delta.md` (25,018 bytes, verbatim sol-max)
- `.paper-edit/02c-repair-map.md` (43,332 bytes, verbatim k3-max — current delta specification)
- `.paper-edit/03c-repair-sol-review.md` (10,849 bytes, main agent under the policy amendment)
- `.paper-edit/MODEL-POLICY-AMENDMENT.md` (author-authorized role substitution record)
- `.paper-edit/04g-approved-manifest-v3.md` (this file; **APPROVED, executable per 04f steps 4–6**)
