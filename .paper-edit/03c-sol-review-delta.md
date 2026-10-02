# 03c — Sol Review of the A1–A5 Delta

## 1. Summary verdict

**Overall verdict: REJECT.**

The delta resolves the invalid \(\Gamma(n)=E(n-2)-E(n)\) proposal and correctly recomputes the author-approved N-F3 weakening. Most A2 moves are scientifically safe. However, execution must stop because the delta still contains an unauthorized model-definition change and several binding-directive failures:

1. **M-d changes the routing equation.** Replacing \(\tau_{r,\mathrm{eff}}=\max\{\tau_r,\tau_{\min}\}\) by \(\tau_r\) is not equivalent unless \(\tau_r\) is explicitly redefined as the effective, floored temperature.
2. **The proposed \(p_{\mathrm{next}}\) notation calls a scalar-looking expression the full softmax distribution.**
3. **The main text still assigns \(n\) two meanings:** number of coarse heads in Theorem 4 and seed count in §5.1.
4. **The theorem statements are declared verbatim but two textual substitutions inside them are recommended.**
5. **The active Appendix E reference at source line 3902 is improperly deferred to A4**, although the claim-boundary label is scheduled to disappear during the main-text edit.
6. **A5’s conclusion-change report omits the Introduction**, even though 04f A5 explicitly requires the 3/10–1/10–6-overlap register there.

### Counts

Thirty core determinations in §§2–5:

| Audit section | APPROVE | APPROVE-WITH-CONDITIONS | REJECT |
|---|---:|---:|---:|
| A2 moves M-a…M-g | 2 | 4 | 1 |
| A1 notation / definition order | 5 | 1 | 2 |
| A3 theorem integrity + A4 dependency | 3 | 2 | 2 |
| A5 statistical audit | 2 | 5 | 1 |
| **Total** | **12** | **12** | **6** |

The numerical N-F3 result itself is correct and authorized. No additional empirical conclusion has yet been shown to change, but M-d would change the code-faithful model statement if executed, so the orchestration gate must stop pending repair.

---

## 2. A2 move-equivalence and dependency audit

| Move | Verdict | Equivalence and dependency audit |
|---|---|---|
| **M-a — soft-trimmed Boltzmann details** | APPROVE-WITH-CONDITIONS | The main weighted-average display at source 359–365 remains, which is enough for the didactic chain and theorem dependencies. Appendix A 2056–2116 contains the complete deviation, quantile, gate, temperature, normalization, and pooled-atom definition. It is semantically equivalent and more detailed, but not literally an “identical display”: source 366–372 uses a proportional-weight expression, whereas Appendix A uses the expanded logits and normalized weights at 2087–2104. The pointer must preserve the soft-trimmed Boltzmann name and within-atom support. C-27/C-96 remain supported. |
| **M-b — set–set score parametrization** | APPROVE-WITH-CONDITIONS | Moving source 375–393 is safe for Theorems 1–4 if §3 retains exact-dense per-bank attention and the endpoint-causal mask in words. Theorem 3 needs \(K,H_g,M_g\), not score entries. However, Appendix A’s matrix display at 2142–2145 is not byte-identical to the scalar display at source 377–382, and `SetDense(Q,K,V)=softmax(A)V` has no identical standalone display there. Preserve the algebraic mapping or copy the exact displays; do not simply claim identity. C-27/C-35/C-97. |
| **M-c — router projections and descriptor path** | APPROVE | Appendix A 2180–2193 contains the same query/key/score equation and explicitly states pre-stack keys, post-stack values, and thin-anchor queries. The mandatory plain-language main-text sentence is correct: router keys come from \(z_m^{0,g}\), routed values from \(z_m^{K,g}\). This prevents the dangerous “router keys are contextualized atoms” paraphrase. C-28 and source 395–409 are preserved. |
| **M-d — temperature floor** | REJECT | Source 411–418 defines routing with \(\tau_{r,\mathrm{eff}}=\max\{\tau_r,\tau_{\min}\}\). The proposed main display instead divides by \(\tau_r\). These probabilities agree only when \(\tau_r\ge\tau_{\min}\); the map itself acknowledges that condition. “No main claim depends on the value” does not license changing the executed computation in C-27. **Minimal safe alternative:** retain \(\tau_{r,\mathrm{eff}}\) in the display while moving the max formula to Appendix A, or explicitly define the retained main-text temperature symbol as the already-floored effective temperature. |
| **M-e — empty-fiber convention** | APPROVE-WITH-CONDITIONS | Appendix A 2219–2221 contains the exact zero-route behavior. The proposed main-text half-clause also preserves it, so NC-27 is not actually lost. This is sufficient provided the routing-probability display is not presented as a softmax over an empty set; the zero route is a separate implementation branch. No main theorem statement requires the detailed branch, though early-position semantics and C-27 do. |
| **M-f — \(D_{\rm set},D_g\), and \(W_o\) identity** | APPROVE | Appendix A 1946–1963 and 2253–2266 contain these definitions. Theorem 1 treats \(W_o\) as an arbitrary linear map, and Theorem 3 depends only on \(H_g,M_g,K,B\). Moving the reported-width identity does not alter a theorem or headline claim if \(W_o\) remains defined in main text. |
| **M-g — score-mode tensor shapes** | APPROVE-WITH-CONDITIONS | Keeping the full shapes in Appendix A 2195–2206 is safe while §5.5/§6 retain the dense-score memory explanation. But any main-text \([B,H,L,M]\) occurrence still uses \(M\), which is absent from the A1 inventory; use the already defined group bank size or define the ungrouped shorthand. Also retain that gathered and dense score modes compute the same probabilities on the declared fiber and differ in materialization, C-21/C-98. |

### Dependency conclusion

After repairing M-d and the \(M\) shorthand, no theorem statement requires a moved implementation-only definition:

- Theorem 1 uses \(r_t,W_o,W_{\rm lm},\ell_t\) and the thin-anchor/readout path.
- Theorem 2 uses \(\mathcal G,\mathcal U_g,H_g,\mathcal C_t^g,\Pi_t^g,\widehat\Pi_t\).
- Theorem 3 uses \(L,B,K,H_g,M_g\) and the named score-count interpretation.
- Theorem 4 uses \(H,M_{\rm f},M_{\rm c},A(n),E(n),G(n)\) and the comparison rule.

The §3 plan must also retain an explicit probability-weighted definition of routed head/group vectors. The current budget row says the readout block defines \(r_t\), but does not clearly promise the source sum at 422–425. A verbal or displayed definition is required for C-27 and F1’s routed-combination semantics.

---

## 3. A1 notation inventory / define-before-use audit

| Determination | Verdict | Audit |
|---|---|---|
| Editing-only status | APPROVE | A1 correctly keeps `notation-inventory.md` out of both manuscript and appendix. |
| \(L,B,D,K,H\) order | APPROVE | Defining the generic symbols in §3 before equations, while deferring numerical values to §5.1, fixes the 02b ordering defect. |
| \(\Pi_t^g,\widehat\Pi_t\) | APPROVE | The proposed §3 sentence gives dimensions, entries, and tagged block-diagonal embedding before Theorem 2. This fills a real source-main-text gap; Appendix B 2766–2769 provides the canonical definition. |
| \(G\) versus \(\mathcal G\) | APPROVE | The author explicitly selected typeface separation. Theorem 4’s \(G(n)=E(n-1)-E(n)\) remains unchanged at source 581–584. |
| Dropping the \(h\rightarrow u\) set-score rename | APPROVE | Once the head-indexed score display moves to Appendix A, main text uses \(h_t^{(0)}\) for token state and \(u\) for routing heads; the collision disappears. Appendix A may retain its own \(h\) head index. |
| \(p_{\mathrm{next}}\) | REJECT | The inventory writes \(p_{\mathrm{next}}(x_{t+1}\mid x_{\le t})=\operatorname{softmax}(\ell_t)\) while declaring the left side the **full distribution**. With an observed token argument, the left side conventionally denotes one scalar component; the right side is a vector. This does not resolve the source ambiguity at 440–442. **Minimal safe alternative:** use distribution-valued notation with a free outcome slot, or explicitly select the observed-token component of the softmax. |
| \(n\) collision | REJECT | Theorem 4 uses \(n\) for the number of coarse heads (source 583). The inventory also says §5.1 defines “\(n=5\)” as seed count. “They never co-occur” does not satisfy the one-symbol/one-meaning rule. Express seed counts in words or use a distinct seed-count symbol. |
| Remaining local definitions | APPROVE-WITH-CONDITIONS | Add \(\mathcal P_g\) to the inventory, since it remains in the pooling display; explicitly define \(r_t^{u,g}\), \(r_t^g\), and concatenation before \(r_t\) enters the readout; define any ungrouped \(M\) shorthand. Use `\mathrm{}` for semantic subscripts such as \(\Delta_{\mathrm{all}}\) and \(p_{\mathrm{next}}\). |

Additional observations:

- V-1 ordering is now correct: the exact term “anchor–span readout” begins at §3. Earlier plain-language descriptions must still include the positional component when describing the thin anchor; “added to the token embedding” alone can obscure \(p_t\).
- Theorem statements are verbatim exceptions to the stylistic `\mathrm{}` rule where the frozen source uses \(M_f,M_c\) or `\rm`.
- The inventory incorrectly says plain \(p\) occurs in “Theorem 4’s section”; coarse-head fraction \(p\) is defined in Theorem 3 at source 550–556. This is editorial, not mathematical, but should be corrected in the checklist.

---

## 4. A3 theorem-integrity audit

| Determination | Verdict | Audit |
|---|---|---|
| Four theorem environments and mathematics | APPROVE | The source ranges are correct: 497–505, 515–524, 535–562, and 581–584. \(G(n)=E(n-1)-E(n)\) is restored unchanged. No A5 change touches theorem mathematics. |
| Theorem 1 interpretation | APPROVE | The proposed interpretation preserves the thin-anchor consequence, group-ablation license, whole-span token-and-position predictor, and kernel caveat. C-31/C-32. |
| Theorem 2 interpretation | APPROVE | The 2/4/4/4/2 ceilings, block-diagonal structure, and inability to distinguish b25/b50/b75 match source 526–533 and Appendix B 2789–2808. |
| Theorem 3 interpretation | APPROVE-WITH-CONDITIONS | The within-0.015 fit and 2.4–2.6 bank-step asymmetry are retained. Preserve that the theorem counts named score tensors, not total VRAM; the empirical coefficient agreement must not be phrased as proof that total VRAM follows the formula exactly. C-35/C-36/NC-15. |
| Theorem 4 interpretation | APPROVE-WITH-CONDITIONS | The 8/10 result, L1024/B4 failure, and L2048/B3 within-one-interval violation are all retained. The wider Student-\(t\) convention cannot invalidate a prior “within one interval” statement. Residual source-level risk remains: the formal theorem uses one-head gains while the measured matrix has two-head allocation steps; do not strengthen the empirical connection beyond the source. |
| Mapping text inside theorem statements | REJECT | A3 requires verbatim statements, yet 02c recommends replacing “the active `anchor_span` model” in Theorem 1 and “candidate-gather” in Theorem 3 with V-1/glossary wording. Mathematical equations would remain unchanged, but the formal model/recipe scope would no longer be verbatim. Keep these two literals inside the theorem environments and provide glossary mapping outside them. |
| A4 and the claim-boundary reference | REJECT | Source line 3902 actively references `sec:results-claim-boundary`. Deferring its repair to the later appendix-register phase is incompatible with deleting the label during the main-text edit. Either update line 3902 now or retain a temporary compatible alias until A4. A4’s stylistic appendix pass may be deferred; a cross-reference needed for a clean Phase-4 build may not. |

The claimed 0.55–0.60-page theory estimate remains plausible only if “verbatim” means no shortening inside the theorem environments.

---

## 5. A5 statistical audit

### 5.1 Inventory completeness

**Verdict: APPROVE-WITH-CONDITIONS.**

The 22-item inventory covers the active manuscript’s consequential interval objects:

- paired b25–token seed intervals;
- route-removal seed intervals;
- t-based WikiText figures;
- t-based LCA figures;
- AR sequence-block bootstrap intervals;
- sample-SD-only tables;
- the allocation-premise qualitative CI statement;
- checklist wording.

I found no omitted active 95%-over-seeds result that changes a scientific conclusion. Two inventory claims need correction:

1. `summarize_sd_grid_seeded_partial.py` is classified in item 22 as a 1.96 producer, but its current `summarize` function uses the Student-\(t\) table `T95` (`scripts/summarize_sd_grid_seeded_partial.py:34,103–108`). Existing historical `pairwise.tsv` values may still encode the older 1.96 convention, but the current script does not.
2. `build_mrp1_paper_assets.py` uses 2.776 whenever \(n\le5\) (`:228–231`, `:406–409`, `:836–837`). That is correct for the active \(n=5\) outputs, but it is not the general \(t_{0.975,n-1}\) rule for \(n=2,3,4\). Either assert \(n=5\) at those active call sites or use degree-of-freedom-specific critical values. No present active output changes because the relevant matrix/diagnostic cells have five seeds.

### 5.2 Paired b25–token recomputation

**Verdict: APPROVE.**

Using the existing exact 1.96 half-widths and multiplying by \(2.776/1.96=1.41633\) reproduces the reported t intervals:

- L3584/B3: mean \(-51.8115\), old half-width \(38.7965\) (`pairwise.tsv:50`), new half-width approximately \(54.95\), interval approximately \([-106.76,+3.14]\): no longer excludes zero.
- L4096/B3: mean \(-44.6700\), old half-width \(31.0565\) (`pairwise.tsv:68`), new half-width approximately \(43.99\), upper endpoint approximately \(-0.68\): still excludes zero by only about 0.7 PPL.
- L512/B4 remains b25-favoring: \(-88.6041\pm50.70\) (`pairwise.tsv:5`).
- L512/B16 remains token-favoring: \(+46.0696\pm24.39\) (`pairwise.tsv:14`).
- L2048/B4 remains overlapping: \(-26.4690\pm48.11\) (`pairwise.tsv:41`).

The resulting register is exactly:

- b25: L512/B3, L512/B4, L4096/B3 — **3/10**;
- token: L512/B16 — **1/10**;
- neither: **6/10**.

Of the four large headline configurations, only L4096/B3 excludes zero individually. The headline remains a mean-frontier claim.

Use one documented t-critical precision during regeneration; \(2.776\) versus \(2.776445\) does not alter any classification, including the approximately 0.68-PPL L4096/B3 margin.

### 5.3 Route-removal recomputation

**Verdict: APPROVE-WITH-CONDITIONS.**

From `tab_route_removal_nats.tsv`:

- b25 coarse L1024/B4: \(0.009\pm0.020\) under 1.96 (`:23`), t half-width approximately 0.028, interval approximately \([-0.019,+0.037]\);
- b25 coarse L2048/B3: \(0.020\pm0.090\) (`:28`), t half-width approximately 0.127, interval approximately \([-0.107,+0.147]\).

Those two remain zero-containing.

The borderline exclusions are correctly identified from the rounded register:

- b25 coarse L512/B3: \(-0.089\pm0.054\) (`:3`) gives t upper endpoint approximately \(-0.0125\);
- b25 coarse L2048/B4: \(+0.113\pm0.072\) (`:33`) gives t lower endpoint approximately \(+0.0110\).

Raw per-seed regeneration must decide the final count. Calling it “exactly two” before that regeneration is premature, though a flip is unlikely.

One numeric sentence in 02c is false as written: not all b50/b75/b100 half-widths are \(\le0.099\) after conversion. For example, b50 L2048/B3 has old half-width 0.144 (`tab_route_removal_nats.tsv:29`), hence t half-width about 0.204. Its mean 0.682 remains safely positive, so the conclusion does not change.

### 5.4 Helper decision

**Verdict: APPROVE-WITH-CONDITIONS.**

A new local Student-\(t\) helper switched only into the paired and route-removal writers has a controlled blast radius:

- current shared helper contract is explicitly 1.96 at `build_mrp1_extra_tables.py:80–92`;
- paired call sites are `:424–425`;
- route-removal call sites are `:577` and `:586`.

Leaving the historical helper byte-untouched is acceptable if the two active writers no longer call it. The new helper must implement \(t_{0.975,n-1}\), not merely “2.776 for all \(n\le5\),” even though both current tables have \(n=5\). Regeneration must use raw per-seed values, not multiply rounded TSV half-widths.

### 5.5 Captions and convention statements

**Verdict: APPROVE-WITH-CONDITIONS.**

Required updates are correctly identified:

- `tab:paired-b25-token`: Student-\(t\) caption and 3/1/6 favors column;
- `tab:route-removal-nats`: Student-\(t\) caption and exact post-regeneration zero count;
- `fig:sd-mechanism-allocation`: explicitly name Student-\(t\) and retain the horizontal-offset sentence;
- §5.1: distinguish sample SD, seed-level Student-\(t\), and AR sequence-block bootstrap;
- remove claims that the regenerated tables match the historical 1.96 `ci95` registers.

The allocation-premise phrase “within one confidence interval” should not treat naming the convention as optional. If retained, it inherits the new global Student-\(t\) convention and should be traceable to that definition.

The checklist claim is verified: `neurips_checklist.tex:112–114` already states sample SD versus 95% Student-\(t\), the 10,000-draw sequence-block bootstrap, and labeled single-seed exceptions.

### 5.6 Conclusion-change report

**Verdict: REJECT.**

The numerical conclusion report is correct, but its site inventory conflicts with binding 04f A5. The author explicitly requires the new 3/10–1/10–6-overlap register in:

- the Introduction;
- §5.2;
- F2’s caption;
- Limitations.

02c lines 145–147 instead assert that the Introduction has no occurrence and needs no change. That fails A5 even though the frozen Introduction previously used only qualitative caution.

The §5.2, F2, Limitations, and table-caption changes are correctly identified. No Abstract or Conclusion count change is required.

---

## 6. GATE assessment: any conclusion change beyond the authorized N-F3 weakening?

| Finding | Beyond authorized N-F3? | Gate assessment |
|---|---|---|
| Paired register changes 4/10→3/10; L3584/B3 overlaps; only L4096/B3 significant among the four large configurations | **No** | Explicitly authorized by 04f A5. |
| “Several” route-removal intervals becomes an exact count of two | **No substantive conclusion change** | The same two cells contain zero under the current 1.96 register and the rounded t conversion. FD-6 already authorized re-verification and wording correction. |
| L512/B3 and L2048/B4 route-removal borderline cells | **No, provisionally** | Both remain sign-definite using the rounded register. If either flips after raw regeneration, **YES: stop and report**. |
| Other active t-based figures, sample-SD tables, and AR bootstrap gates | **No** | No sign, gate, or conclusion change identified. |
| Current script `summarize_sd_grid_seeded_partial.py` already uses t despite 02c’s classification | **No** | Inventory error only; no active conclusion changes. |
| M-d removes the effective-temperature floor from the main routing equation | **Yes, if executed** | This changes the described model whenever configured \(\tau_r<\tau_{\min}\). It is outside A5 and outside any authorized claim change. **Gate must stop until repaired.** |
| Theorem text substitutions despite “verbatim” directive | **Potential scope change, not an empirical conclusion** | Still blocks execution because the author required verbatim formal statements. |
| Missing Introduction update | **No new scientific conclusion, but incomplete execution of the authorized weakening** | Blocks 04g/Phase 4 until added. |
| Deferred line-3902 repair | **No scientific conclusion change** | Would create a broken or stale cross-reference; blocks Phase 4. |

**Gate answer: YES as the delta is currently written**, because M-d would alter the code-faithful model equation beyond the authorized N-F3 weakening. No additional empirical result has been shown to change. Repairing M-d and completing raw regeneration would return the statistical gate to “no additional conclusion change.”

---

## 7. Disagreements with 02c

1. M-d is not equivalent to the executed routing equation.
2. M-a and M-b destinations are algebraically equivalent but not literally identical displays as claimed.
3. \(p_{\mathrm{next}}(x_{t+1}\mid x_{\le t})\) is not unambiguously a full distribution.
4. Seed count \(n\) still collides with Theorem 4’s coarse-head count.
5. The notation inventory omits \(\mathcal P_g\), any ungrouped \(M\), and a clearly promised routed-head/group definition.
6. The two theorem phrase substitutions violate the binding “verbatim statements” directive.
7. The line-3902 repair cannot ride the deferred A4 pass unless the old label remains temporarily.
8. The A5 site report wrongly says the Introduction needs no 3/1/6 update.
9. `summarize_sd_grid_seeded_partial.py` currently uses Student-\(t\), not 1.96 as item 22 reports.
10. `build_mrp1_paper_assets.py` uses the \(n=5\) critical value for every \(n\le5\); that is not a general Student-\(t\) implementation.
11. The route-removal count is not exact until raw regeneration settles the two borderline cases.
12. The claim that all b50/b75/b100 converted half-widths are at most 0.099 is false; the zero-exclusion conclusion nevertheless remains true.
13. Naming the t convention for the allocation-premise CI should be mandatory, not optional.
14. The inventory’s statement that \(p\) is in “Theorem 4’s section” is incorrect; it is the coarse-head fraction in Theorem 3.

---

## 8. Blocking conditions before table regeneration / figure production / Phase 4

1. Restore a code-faithful effective-temperature definition in the main routing display; do not replace \(\tau_{r,\mathrm{eff}}\) by raw \(\tau_r\) without an exact redefinition.
2. Resolve \(p_{\mathrm{next}}\) as either a distribution-valued object or a scalar softmax component.
3. Remove the second main-text meaning of \(n\); seed count and coarse-head count require distinct notation or words.
4. Add definition sites for \(\mathcal P_g\), any main-text \(M\) shorthand, and routed head/group/full vectors.
5. Keep all four theorem statements textually verbatim, including `anchor_span` and `candidate-gather`; put reader-register mappings outside the environments.
6. Update Appendix E source line 3902 now, or retain the referenced label until A4.
7. Add the author-mandated 3/10–1/10–6-overlap register to the Introduction, §5.2, F2 caption, and Limitations.
8. Correct the A5 inventory entry for `summarize_sd_grid_seeded_partial.py` and document that current `pairwise.tsv` is a historical 1.96 artifact despite the present script’s t implementation.
9. Implement the new local t helper with degree-of-freedom-correct critical values and switch only the two authorized table writers.
10. Regenerate both tables from raw per-seed observations; record exact old/new half-widths and signs in 05a.
11. Recompute the two route-removal borderline cells from raw values. Any flip triggers the author gate.
12. Replace the unsupported universal half-width bound for b50/b75/b100 with the actual sign audit.
13. Make the allocation-premise CI inherit an explicit Student-\(t\) convention.
14. Re-run a complete active manuscript/table/script interval scan and a complete `\ref` scan before Phase 4.
15. Do not generate F1/F2 or begin prose editing until the above delta defects are integrated into 04g.

---

## 9. Residual risks

- L4096/B3 excludes zero by only about 0.68 PPL under the t conversion; rounding or an incorrect critical-value implementation could change its classification.
- With five seeds, all Student-\(t\) conclusions are sensitive to individual runs and rely on the usual symmetric interval assumptions.
- The three PPL-significance islands are not the four large mean-frontier configurations; reviewers may conflate these sets.
- At L512/B3 and L512/B4, paired PPL favors b25 while memory is slightly higher than token, so “favors b25” must remain explicitly PPL-only.
- Moving implementation equations to Appendix A increases reliance on concise, exact pointers. In particular, router-key and routed-value timing must remain explicit.
- The formal Theorem-4 gains use one-head increments while the empirical matrix samples two-head increments; the delta does not worsen this source-level issue, but compressed prose could.
- Removing the temperature floor from the main equation would make the model description code-infaithful.
- The exact route-removal zero count remains provisional until raw regeneration.
- The A5 universal convention can be undermined by helpers that silently use the \(n=5\) critical value for smaller \(n\).
- Deferring Appendix A4 work while deleting main labels can create broken active appendix references.
- The 8.60-page budget remains tight; moved details must not be pulled back into main text merely to repair definitions without a subsequent compile check.
