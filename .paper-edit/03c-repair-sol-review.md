# 03c-repair — Re-review of the Repaired Delta (02c-repair-map.md)

**Authorship:** main agent, performing the `sol-max` reviewer role under the explicit
author directive of 2026-09-16, recorded in `.paper-edit/MODEL-POLICY-AMENDMENT.md`
(OpenAI credits exhausted; author authorized the main agent to take the sol-max place).
This is not a silent substitution; it is the documented amendment in force.
`02c-repair-map.md` remains a verbatim `k3-max` artifact (`model=k3`,
`thinkingEffort=max`, wire log of the 2026-09-16 run).

## 1. Summary verdict

**Overall verdict: APPROVE — no REJECT.** All six 03c REJECTs are resolved with the
exact minimal-safe alternatives that review specified or with equivalent mechanisms, and
all fifteen 03c §8 blocking conditions are dispositioned. No new semantic, mathematical,
or statistical drift was introduced by the repair. The gate of `04f` step 3 is **clean on
the review side**; the statistical side stays clean subject to the two execution-time
provisos preserved below.

### Independent verification performed by this reviewer (not assumed from the map)

- `scripts/summarize_sd_grid_seeded_partial.py:34` carries
  `T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}`, applied in `summarize()` (:103–108) —
  the repair's item-22 correction is factually right; historical `pairwise.tsv` stays a
  1.96 artifact.
- `scripts/build_mrp1_extra_tables.py`: shared `mean_ci95` (:80–92) is an explicit 1.96
  helper with a docstring naming the convention; the paired b25–token writer calls it at
  :424–425 and the route-removal writer at :577/:586 — the two authorized switch sites.
- Frozen source: the routing sentence `τ_{r,\mathrm{eff}}=\max\{\tau_r,\tau_{\min}\}`
  (411–412) precedes the display whose denominator is `τ_{r,\mathrm{eff}}` (413–418);
  the routed head/group vectors display (421–426) precedes the span/readout display
  (429–442); Theorem 1's statement contains the literal `\texttt{anchor\_span}` (499);
  Theorem 4's statement carries `G(n)=E(n-1)-E(n)` and `n` = coarse-head count (581–584);
  line 3902 actively references
  `Sections~\ref{sec:results-sd-grid-final}--\ref{sec:results-claim-boundary}`.
- `neurips_checklist.tex:112–114` already states sample SD vs 95% Student-t intervals,
  the 10,000-draw sequence-block bootstrap, and labeled single-seed exceptions; its refs
  (`app:compute-resources`, `tab:current-experiment-record`, `app:assets-and-licenses`)
  are appendix labels only.
- Paired b25−token register recomputed from `tab_paired_b25_token.tsv` with the t factor
  2.776/1.96 = 1.41633: b25 excludes zero at L512/B3, L512/B4, L4096/B3 (upper endpoint
  ≈ −0.68 PPL); token at L512/B16; L3584/B3 becomes [−106.76, +3.14] (overlap); the
  remaining six overlap. Register = **3/10 b25, 1/10 token, 6/10 overlap** — exactly the
  author-authorized A5 outcome.
- Route-removal register from `tab_route_removal_nats.tsv`: zero-containing cells are b25
  coarse L1024/B4 (0.009, t hw ≈ 0.028) and L2048/B3 (0.020, t hw ≈ 0.127); borderline
  exclusions b25 coarse L512/B3 (t upper ≈ −0.0125) and L2048/B4 (t lower ≈ +0.0110);
  widest heavy-blur case b50 coarse L2048/B3 (mean 0.682, t hw ≈ 0.204 → [0.478, 0.886]);
  b75 coarse minimum mean is 1.101 at L512/B4 (t hw ≈ 0.062). The repair's sign audit is
  numerically correct.

## 2. Disposition of the six 03c REJECTs

| 03c REJECT | Verdict on repair | Basis |
|---|---|---|
| R1 — M-d changed the routing equation | **RESOLVED** | Repair R1 is exactly the 03c minimal safe alternative: `τ_{r,\mathrm{eff}}` stays in the §3 display byte-identical to source 413–418; only the max-formula sentence moves to App A (which already contains it at 1971–1980 and 2212–2221); one pointer sentence is added. Equivalence is identity, not a conditional `τ_r ≥ τ_min` match. |
| R2 — p_next scalar-looking LHS | **RESOLVED** | Repair R2 uses the distribution-valued form `p_{\mathrm{next}}(\cdot\mid x_{\le t})=\operatorname{softmax}(\ell_t)` with a free outcome slot; the loss is stated in words; no scalar component symbol appears. The three-way distinction p / p_t / p_next is clean and the erroneous "Theorem 4's section" attribution is corrected to Theorem 3 (source 550–556) — verified against the source. |
| R3 — n collision | **RESOLVED** | Seed counts become words; `n` is Theorem 4's coarse-head count only; no `n_{seed}` symbol introduced. Satisfies "words or a distinct symbol". |
| R4 — literals inside theorem environments | **RESOLVED** | The four environments stay 100% verbatim including `\texttt{anchor\_span}` and "candidate-gather"; the register mapping is one sentence outside the environments in the §4 opening. This is precisely what 03c §4 required. |
| R5 — line 3902 deferred | **RESOLVED** | Option (a) decided now: the ref is re-pointed to the new §5.2–§5.4 range in the same edit pass that retires `sec:results-claim-boundary`, so it is never dangling; the pre-Phase-4 complete `\ref` scan plus zero-undefined-references compile are mandatory verification. Acceptable under 03c's "update now, or retain an alias" disjunction. |
| R6 — Introduction omitted from the A5 register | **RESOLVED** | The 3/10–1/10–6 register now lands in all five mandated sites (Introduction, §5.2, F2 caption, Limitations, regenerated table captions). The Introduction sentence keeps the two island sets visibly distinct (four larger headline configurations vs the three individually excluding zero) and marks the difference PPL-only — both required to avoid conflating mean-frontier with significance. |

## 3. Disposition of the fifteen 03c §8 blocking conditions

1. Effective temperature — RESOLVED via R1 (identity equivalence).
2. p_next — RESOLVED via R2 (distribution-valued).
3. n collision — RESOLVED via R3 (words).
4. Definition sites — RESOLVED: 𝒫_g defined at the pooling display; no ungrouped M
   survives (group-indexed `M_g` in §5.5/§6; the gathered `[B,H,L,C,d_φ]` shape is not
   used in main text); routed head/group/full vectors defined in the readout paragraph's
   first display, before the span display; `\mathrm{}` on all semantic subscripts.
   Verified against source 421–442 layout.
5. Theorem literals — RESOLVED via R4.
6. Line 3902 — RESOLVED via R5 with mandatory complete `\ref` scan.
7. N-F3 sites — RESOLVED via R6; five sites enumerated with content.
8. Item-22 correction — RESOLVED and independently verified (script is df-correct t;
   historical pairwise.tsv is 1.96).
9. df-correct helper — RESOLVED: critical values n=2→12.706, n=3→4.303, n=4→3.182,
   n=5→2.776, n=6→2.571 (all correct t_{0.975,n−1}); only the two authorized writers
   switch; shared `mean_ci95` byte-untouched; `build_mrp1_paper_assets.py`'s n≤5 helpers
   need no change now (every active cell they feed has n=5; LCA figure scripts already
   use 4.303 for n=3).
10. Regeneration protocol — RESOLVED: raw per-seed observations via the writers'
    `seed_rows` path; never scaled rounded half-widths; 05a records old/new, formula, n,
    convention, sign and zero-crossing per cell.
11. Borderline cells — RESOLVED as a gate: L512/B3 and L2048/B4 settled from raw nats;
    any flip stops the pipeline.
12. False universal bound — RESOLVED: removed; true sign audit verified numerically by
    this reviewer (see §1).
13. Allocation-premise CI — RESOLVED: names Student-t in caption, gloss, and
    `prop:matrix-regularities`; widening only strengthens "within one interval"; no
    regeneration of that table.
14. Rescans — RESOLVED as mandatory pre-Phase-4 steps with "complete" defined for both
    the interval rescan and the `\ref` scan.
15. Nothing executes pre-approval — RESOLVED: §8 of the repair keeps everything as
    specification until 04g re-approval; this review is the approval step.

## 4. Gate evaluation under 04f step 3

- **Review side:** no REJECT remains. **Clean.**
- **Statistical side:** the A5 interval audit changes no conclusion beyond the
  author-authorized N-F3 weakening (3/10 b25 — L512/B3, L512/B4, L4096/B3; 1/10 token —
  L512/B16; 6 overlap; L3584/B3 no longer excludes zero). The two route-removal
  borderline cells (b25 coarse L512/B3, L2048/B4) remain **provisional until raw
  per-seed regeneration**; the flip→gate rule is preserved as an execution-time stop.
- **Therefore:** under `04f` execution order, the pipeline **continues without stopping**
  to step 4 (table regeneration), subject to the regeneration-time gate.

## 5. Conditions carried into execution (binding, not new objections)

1. Table regeneration uses the df-correct local helper and raw per-seed data only; the
   paired register must come out exactly 3/1/6 with L3584/B3 overlapping; any deviation
   → author gate.
2. The two route-removal borderline cells must be reported with their raw-derived
   endpoints; any zero-crossing flip → author gate.
3. Before Phase 4: the complete interval rescan and the complete `\ref` scan (including
   `neurips_checklist.tex` and the line-3902 re-point) are executed and logged.
4. Theorem environments: byte-level verbatim discipline is checkable at edit time (diff
   against source ranges 497–505, 515–524, 535–562, 581–584 must be empty).
5. The §3 routing display must contain `τ_{r,\mathrm{eff}}` byte-identical to source
   413–418; edit-time diff must be empty.
6. F2's caption carries the amended A5 register ("three of ten favor b25, one of ten
   token, six overlap zero"), not the superseded 4/10/1/10 phrasing.
7. The Introduction register sentence keeps the PPL-only qualification and the
   two-island-set distinction.
8. The Figure/table/appendix edits of A2 remain subject to the M-a/M-b pointer wording
   (algebraic equivalence, not byte-identity claims) and the M-e nonempty-fiber proviso.

## 6. Residual risks (unchanged from 03c, restated for the record)

- L4096/B3's paired interval excludes zero by only ≈0.68 PPL; an incorrect critical
  value or rounding choice could flip it — the regeneration report must show its exact
  endpoints.
- At L512/B3 and L512/B4 the paired PPL interval favors b25 while b25's peak memory is
  slightly higher than token's; "favors b25" must remain PPL-only wherever stated.
- The 8.60-page budget remains tight; repairs that pull implementation detail back into
  the main text must be compile-checked before any further cut.
- Reviewer independence note: this review was performed by the main agent under the
  recorded policy amendment rather than by an independent OpenAI model; the author may
  re-run this re-review with `sol-max` once credits return, before final submission.

*End of Phase-3c repair re-review. Verdict: APPROVE. Gate: clean, continue per 04f
steps 4–6 with the execution-time gates in §5.*
