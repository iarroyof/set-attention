# 03b — Sol Review of the Revised Map

## 1. Summary verdict

**Overall verdict: APPROVE-WITH-CONDITIONS.**

The revised map is substantially stronger than the original: it corrects the savings arithmetic, honors the author’s structural decisions, resolves N-F1/N-F2/D-9/M-2 from artifacts, supplies a hit-level register, preserves the two principal negative-result families, and establishes a coherent 8.60-page design allocation.

It is **not ready for execution verbatim**. Five components receive a local REJECT and must be amended in the next manifest:

1. the proposed Theorem-4 rename changes \(E(n-1)-E(n)\) to \(E(n-2)-E(n)\), which is not mathematically identical;
2. notation is still used before definition and the claimed “every-symbol” table is incomplete;
3. the S-5 LCA calibration sentence is named but never numerically specified;
4. retirement of `sec:results-claim-boundary` overlooks an active appendix reference at source line 3902;
5. R7 definition discipline is internally inconsistent, especially for V-1 and \(D,K,H\).

### Adjudication counts

These counts cover 58 audit determinations in §§2–8.

| Review section | APPROVE | APPROVE-WITH-CONDITIONS | REJECT |
|---|---:|---:|---:|
| §2 Budget arithmetic | 1 | 5 | 0 |
| §3 Register R1–R7 | 3 | 4 | 1 |
| §4 Notation/renames | 5 | 3 | 2 |
| §5 F1 specification | 2 | 4 | 0 |
| §6 F2 specification | 6 | 3 | 0 |
| §7 Float plan | 4 | 5 | 1 |
| §8 Claim coverage | 1 | 7 | 1 |
| **Total** | **22** | **31** | **5** |

Binding author reversals are accepted: FD-1 may move the trajectory figure; FD-4 permits semantically equivalent positive scope statements; claim-boundary sections and standalone Future Work are removed; the hard limit remains 9.0 pages with no accepted overage. All three `\iffalse` blocks remain inactive.

---

## 2. Budget arithmetic audit (§1 of the map; your own recomputation)

| Determination | Verdict | Audit |
|---|---|---|
| Arithmetic sum | APPROVE | \(0.60+0.90+0.35+1.35+0.65+0.40+1.50+0.50+0.50+1.30+0.55=8.60\). This is 0.10 below the 8.7 safety target and 0.40 below the hard 9.0 limit. |
| Front matter, Introduction, Related Work | APPROVE-WITH-CONDITIONS | The allocations are plausible if the abstract remains below 200 words and the Related Work compression preserves C-16–C-20 rather than becoming a citation list. |
| §3 model plus F1 | APPROVE-WITH-CONDITIONS | 1.35 pages is aggressive. F1 consumes an estimated 0.22–0.28 pages, leaving roughly 1.1 pages for at least seven mathematical displays and their definitions. The allocation is coherent only if the merged displays remain readable and every symbol is defined. |
| §4 four theorem statements | APPROVE-WITH-CONDITIONS | 0.65 pages is plausible at the edge, not comfortably supported. Theorem 3 alone contains two count displays and a coefficient display at source lines 535–562. No theorem assumption, equation, kernel caveat, or named-tensor qualification may be dropped to meet this allocation. |
| §§5.2, 5.4, 5.5 | APPROVE-WITH-CONDITIONS | 5.2 at 1.50 pages is plausible because F2 replaces two large exhibits. The 0.50-page recall register and 1.30-page LCA section are numerically dense but arithmetically possible. Readability, not only page count, must be checked after compilation. |
| §6 Discussion/Limitations/Conclusion | APPROVE-WITH-CONDITIONS | 0.55 pages is the least credible allocation. Map line 164 assigns roughly fifteen distinct limitations, the \(7\times\) slowdown, 2–4 future sentences, and a six-line conclusion to this space. Compression cannot turn this into an unparseable semicolon register or silently omit NC items. |
| Overage protocol | APPROVE-WITH-CONDITIONS | Steps 1 and 4 are evidence-safe. Step 2 must retain the complete C-17/C-20 differentiation. Step 3 may remove derivation detail only if the two-candidate premise and 53/53 check remain intelligible. Step 5 must not conflate the additive-routing and fixed-VRAM directions. If the result remains above 9.0, stopping is correct. |

Thus **8.60 is arithmetically coherent as a design allocation**, but it is not a bottom-up demonstration that the manuscript will fit. The 0.10-page safety slack is too small to absorb ordinary float-placement variance. Compilation remains decisive.

---

## 3. Register (R1–R7) audit — strength preservation and 04c exhaustiveness

| Determination | Verdict | Audit |
|---|---|---|
| Enumeration of all 302 category occurrences | APPROVE | Cross-checking the N, D, M, C, I, and K lists finds every listed 04c occurrence represented in map §3. Multi-category occurrences are repeated consistently. This verifies the 302 detections, not that the regex found every possible register problem. |
| R1 development/process narration | APPROVE | Removing “active,” “corrected,” scanner/smoke narration, internal IDs, and campaign chronology is safe where the underlying protocol remains. Examples include 04c D L618–621 and M L1175. |
| R2 orientation negations | APPROVE-WITH-CONDITIONS | Positive definitions generally preserve meaning: b0 as the all-fine set model, local routing as a bounded endpoint fiber, and the global recipe’s limited task scope. The editor must not infer that all negations should disappear. |
| R3 nonclaims as positive scope statements | APPROVE-WITH-CONDITIONS | FD-4 is scientifically acceptable, but equivalence must be checked locally. The feasibility boundary, proxy limits, no-pooling rule, and recipe-level coupling cannot be weakened merely because a consolidated Limitations paragraph exists. |
| R4 defensive/meta commentary | APPROVE | Deleting 04c M L698, L710, L739, L747–749, L1128, L1254, and the claim-control headings removes no evidence when their factual content remains. |
| R5 code identifiers | APPROVE-WITH-CONDITIONS | Replacing literals with local/global candidate fiber, gathered/dense scoring, routing bandwidth, and anchor–span readout is appropriate only if each prose term is explicitly mapped to the glossary/code appendix. “Routing setting” or similar uncontracted synonyms remain prohibited. |
| R6 abstract/introduction register | APPROVE-WITH-CONDITIONS | The plain-language plan is sound, but C-01/C-02/C-05/C-06/C-08 must remain recognizable: exact dense, constant-factor quadratic family, endpoint-only parity, higher token best checkpoint, both-recipe AR null, and task dependence. |
| R7 definition before use | REJECT | The map violates its own rule. V-1 is formally defined in §3 but map line 341 permits “anchor–span readout” in the Abstract and Introduction. More seriously, \(D,K,H\) are assigned their definitions in §5.1 while retained §3 equations already use \(K,H,D_{\rm set}\), and related dimensions. |

### Strength-preservation findings

1. **Mandatory negations remain necessary.** Map line 169 says the single retained literal negation is the quadratic guard, but later rows correctly require several others: the AR proxy caveat (04c N L937), no local/global pooling (L1023), internal-algorithm caveat (L1059), “consistent with” boundary (L1071), matched-quality-not-Pareto wording (L1149), with-dropout non-parity (L1230), additive routing not being a predicted repair (L1344), and the fiber/score-mode coupling caveat (L1383). The global “single negation” instruction must be removed or explicitly subordinated to these mandatory cases.

2. **The L4096/B4 positive restatement is acceptable only as a missing-comparator statement.** F2’s gray absolute cells and the definition “missing rather than imputed” preserve C-44/NC-04. The compressed paper must still make clear that no token PPL was measured at that island. Merely calling b50 “feasible at 893.2” would invite a false win interpretation.

3. **C-55 is strengthened unsafely.** Map lines 124 and 489 propose “the coarse stream remains a minor predictive carrier through the mixed region.” The source only concludes that the memory gain is not obtained by making the coarse stream dominant (source 844–878). At b75, coarse-removal costs are frequently larger than fine-removal costs (`route_removal_nats.tex`, lines 17–18, 22–23, 27–28, etc.). The positive rewrite must be scoped to the mostly-fine/b25 result or retain the explicit increase toward b75/b100.

4. **D-9 is now anchored, but two quoted maxima are rounded too aggressively.** From `cells.tsv`:
   - token L512/B3 has an early/late frequent difference \(6.258187-6.182914=0.075273\), not literally \(\le0.075\);
   - token L2048/B3 has a rare difference \(19.484923-19.215863=0.269059\), not literally \(\le0.269\).
   
   The rare/frequent minimum of approximately 2.640 is supported, and the 10/10 frequent-bucket b25<b0 result is supported. Use approximate wording or the exact rounded-up maxima 0.0753 and 0.2691. Preserve “cell means; no bucket-level intervals.”

5. **The prespecified AR gate still needs a compact definition.** Moving the formula to the appendix is safe, but C-64 requires the main text to state that both lower paired AR NLL and a favorable AR-minus-non-AR DiD were required. Listing the four outcomes without defining the two-part gate leaves “gate failed” uninterpretable.

---

## 4. Notation/renames audit (AD-3)

| Collision or rule | Verdict | Audit |
|---|---|---|
| \(w_g\) versus AR share \(w\) | APPROVE | Expressing 7.6% in words removes the main-text collision without changing the decomposition. Appendix B may retain its local \(w\). |
| Coarse fraction \(p\), next-token probability, positional \(p_t\) | APPROVE-WITH-CONDITIONS | Renaming the next-token distribution is sensible, but \(p\) is not actually unique while positional embedding \(p_t\) remains. Also ensure the renamed left-hand side denotes the full distribution if equated to `softmax`, rather than a scalar observed-token probability. |
| Token state \(h\), head index \(h\), binary entropy \(h(\cdot)\) | APPROVE | Renaming the set-attention head index to \(u\) is code-faithful because Appendix A lines 1956–1959 identifies set-attention and routing heads within a group. The proposed App A mapping sentence is sufficient. |
| \(G(n)\rightarrow\Gamma(n)\) | REJECT | Map line 376 changes the definition from source \(G(n)=E(n-1)-E(n)\) (source 581–584; Appendix B 3052–3072) to \(\Gamma(n)=E(n-2)-E(n)\). That is an empirical two-head-step difference, not a rename of the theorem’s one-head marginal gain. A mapping sentence cannot repair changed premises \(G(1)>0>G(H)\). |
| Candidate count \(C\) versus \(\mathcal C_t^g\) | APPROVE | Using words for the one-off local candidate count leaves the fiber notation unambiguous. |
| \(T\rightarrow L\) in tensor shapes | APPROVE | Main-text \([B,H,L,M]\) and \([B,H_g,L,M_g]\) are dimensionally identical to the source’s use of \(T\) for sequence positions. |
| Routed vector \(r_t\) versus trimming gate | APPROVE | Moving the gate symbol to Appendix A and naming it in words leaves \(r_t\) unique in main text. |
| Ad hoc objects | APPROVE-WITH-CONDITIONS | \(\bar P_{\rm new}\), \(\Delta_{\rm all}\), and route-removal costs are acceptable if defined at first use. \(\bar P_{\rm new}\) must be identified as a mean over active token–head pairs, not merely an unspecified average. |
| V-1 “anchor–span readout” | APPROVE-WITH-CONDITIONS | The term is faithful to \(f_t=h_t^{(0)}+W_or_t\), but formal use must begin at its §3 definition. The Abstract/Introduction should use ordinary descriptive language if they precede that definition. Add the glossary mapping to code literal `anchor_span`. |
| Completeness of the notation table | REJECT | It is not an inventory of every retained symbol. Retained displays still use, among others, \(D_{\rm set},D_g,d_a,d_{\phi,g}\), set-score variables and biases, router projection matrices, \(\widehat\Pi_t,\Pi_t^g\), and local indices not covered by lines 385–408. Generic \(D,K,H\) are defined after first use. Local inline definitions are acceptable, but the map cannot claim exhaustive notation discipline until their definition sites are specified. |

### Minimal safe repair for Theorem 4

Either:

- keep \(G(n)=E(n-1)-E(n)\) unchanged; or
- rename it exactly to \(\Gamma(n)=E(n-1)-E(n)\), mirror that exact rename in Appendix B, and use a separately named empirical two-head-step difference for \(E(n-2)-E(n)\).

Do not alter the theorem statement to match the five measured allocations without re-proving and re-auditing a genuinely different theorem.

---

## 5. F1 specification audit (AD-4; faithfulness to equations/code/tikz sources)

| Determination | Verdict | Audit |
|---|---|---|
| Derivability from named TikZ sources | APPROVE | `set_dictionary_architecture_figure.tikz.tex` contains separate fine/coarse lanes, exact-dense stacks, merge, span projection, and thin anchor rail (lines 35–113). `benchmark_task_diagrams.tikz.tex` contains amber local rails, violet global rails, and the requested task loss nodes on pages 1, 3, and 4. |
| Panel (a) architecture | APPROVE-WITH-CONDITIONS | Two non-crossing resolution lanes, exact dense within-bank contextualization, group-local routing, probability-weighted readback, concatenation, and the thin residual rail are faithful to C-01/C-27/C-29. Do not depict token attention as attending only to strictly past tokens: the source token path reads the causal prefix through position \(t\) (`benchmark_task_diagrams`, lines 86–101). |
| Thin anchor depiction | APPROVE-WITH-CONDITIONS | “Added to the token’s own embedding” is incomplete. The rail carries current-token **and positional** state \(e(x_t)+p_t\), with no contextual token tower (source 325–332, 437–450). The figure must not resemble a contextual token-attention bypass. |
| Panel (b) fibers | APPROVE-WITH-CONDITIONS | Local eligibility must mean at most two recent endpoint atoms **per resolution group**, not two total across a mixed row. Global must mean every sealed past atom is eligible. Highlighting eligibility must not imply every global candidate survives top-\(k\) or receives nonzero routing mass. |
| Panel (c) and caption | APPROVE | The caption’s “local readback; globally causal set stacks” clause is required and faithful. |
| Panel (c) task framing and footprint | APPROVE-WITH-CONDITIONS | Natural repeated-bigram AR is an evaluation partition of trained LM logits, not a separately supervised training task. A heading equivalent to “what each task supervises” risks conflation even if the card says “NLL split.” The visual must distinguish training supervision from post-hoc evaluation. At 4–5 cm total height, three panels must remain legible at the specified ≥6 pt. |

F1 is faithful as a specification after these clarifications. The generated figure still requires a post-generation visual audit; the plan alone cannot verify arrow topology or final legibility.

---

## 6. F2 specification audit

| Determination | Verdict | Audit |
|---|---|---|
| `cells.tsv` data basis | APPROVE | The file contains 63 populated rows with the required `L`, `B`, `row`, `ppl_mean`, and `vram_mean` fields. The missing L4096/B4 token/b0/b25 rows are absent rather than represented by numeric losses. |
| Grid layout | APPROVE | Five lengths, five blur groups, B3-left/B4-right pairs, no token column, and no B16 row match FD-2. |
| Sign conventions | APPROVE | Current `write_operating_regime_map` uses set−token PPL at script line 665 but token−set memory at line 666. F2 explicitly repairs this to set−token on both panels, so negative is favorable on both. |
| Color and printed values | APPROVE | Separate per-panel diverging scales with declared bins and printed numeric differences prevent b100 saturation from hiding interior differences. Printed values also ensure color is not the sole evidence channel. |
| L4096/B4 boundary | APPROVE-WITH-CONDITIONS | The gray cells must remain visibly outside the difference scale. Panel (a) should show absolute PPL only and panel (b) absolute GiB only; do not place both quantities in each cell in a way that resembles a measured token-relative comparison. The note must identify the missing token control and b0/b25 memory failures. |
| B16 disposition | APPROVE | The appendix table supports token \(815.6\pm34.3\), b25 \(861.6\pm24.2\), and b0 \(881.2\pm33.2\). The required main-text sentence accurately preserves token-best overall and b25-best set. |
| N-F3 and uncertainty | APPROVE-WITH-CONDITIONS | The exact pair \(916.4\pm27.1\), 17.7 GiB versus \(942.8\pm15.6\), 18.2 GiB is correct, with ± denoting sample SD. The main text or F2 caption must also identify the four larger configurations supporting the headline mean-frontier claim, rather than expecting readers to reconstruct that subset solely from 100 heatmap cells. |
| GiB conversions | APPROVE | \(18116.658/1024=17.692\to17.7\); \(18633.282/1024=18.1966\to18.2\); \(41386.706/1024=40.4167\to40.4\). |
| Guardrail 30 / H1–H2 | APPROVE-WITH-CONDITIONS | **F2 plus the specified prose is sufficient without the appendix**: it supplies exact within-island mean differences, b0 and b25 columns, the censored boundary, one uncertain absolute pair, 9/10 and 8/10 counts, and the 4/10–1/10 statistical caveat. This remains true only if the four headline larger islands, missing-not-imputed definition, and no-direct-quality-comparison boundary survive. |

### F2 claim interpretation

- F2 can support H1 because b0 and b25 are both shown relative to the same token row, allowing their quality and memory relations to be compared directly.
- F2 can support H2 because the gray L4096/B4 cells are absolute, the token comparator is explicitly unavailable, and main prose supplies b50 \(893.2\pm39.3\) PPL and 40.4 GiB.
- The figure must never color L4096/B4 as favorable/unfavorable relative to token.
- Mean differences in F2 are not substitutes for the paired uncertainty analysis. The 4/10–1/10 sentence remains mandatory.

---

## 7. Float plan audit

| Determination | Verdict | Audit |
|---|---|---|
| Overall float dispositions | APPROVE | F1, F2, and `tab:lca-frontier` form a defensible three-float main-text set. Moving the detailed architecture, matrix, AR tables, and LCA diagnostic figures is consistent with the author’s binding policy. |
| FD-1 trajectory move | APPROVE-WITH-CONDITIONS | The author’s reversal is acceptable if the main S-2 estimator account retains periodic-validation cadence, three-seed/one-host scope, amplitude/ranges, above-binomial-noise justification, endpoint/best pairs, and the no-with-dropout-parity statement. `tab:lca-frontier` provides the endpoint and best-of-trajectory values. The appendix figure must be cited. |
| FD-6 route-removal regeneration | APPROVE-WITH-CONDITIONS | Implement a dedicated Student-\(t\) calculation in the route-removal writer; do not change the global `mean_ci95` helper, which also supports 1.96-based tables. Regenerate from raw per-seed values, update the caption, and report the exact post-regeneration zero-containing count. |
| FIG repair and caption | APPROVE | `write_mechanism_allocation` orders the dodged series nondecreasingly in \(L\), with B3/B4 ties, and the required caption sentence accurately describes the visual offset. FD-5 correctly prohibits turning that ordering into a new trend claim. |
| App E.1 heading/intro | APPROVE-WITH-CONDITIONS | Update lines 3785–3788, which currently list only MQAR/natural-AR/LCA and state that WikiText-2 remains inline. |
| App C.1 provenance | APPROVE-WITH-CONDITIONS | The subsection grows from eight to eleven tables. The matrix comes from `cells.tsv` via `build_mrp1_paper_assets.py`; the AR tables are supported by `audit/MRP_2_natural_ar_hits.md`; `parse_mrp2_ar_table` currently parses that audit for the decomposition but does not itself generate both displayed AR tables. Do not claim all eleven are generated by `build_mrp1_extra_tables.py`. |
| Claim-boundary label retirement | REJECT | `sec:results-lca-claim-boundary` has only the main-text reference at source line 1869, which is deleted. But `sec:results-claim-boundary` also has an **active appendix reference at source line 3902**, in addition to line 1314. Map lines 9 and 325 incorrectly call line 1314 the sole reference. |
| Checklist Limitations update | APPROVE-WITH-CONDITIONS | `neurips_checklist.tex` lines 25–27 currently name Results claim boundaries and Future Work. Replace that justification with the new §6 Discussion and Limitations location and preserve its references to task scope, quadratic cost, censored runs, host effects, and unsupported mechanisms. |
| No main-text narration of appendix axes | APPROVE | Deleting source 803–812, 862–876, and 1355–1358 while keeping findings and numbers is appropriate. |
| Inactive-source hygiene | APPROVE | Nothing in the float moves requires opening or restoring lines 1398–1766, 3398–3555, or 3704–3761. |

### FD-6 numerical caution

The current exact 1.96-based TSV shows zero-containing coarse-removal intervals only at b25 L1024/B4 and b25 L2048/B3. Multiplying the current half-widths by \(2.776/1.96\approx1.416\) suggests those two remain zero-containing and no b50 interval becomes zero-containing. The raw regeneration is authoritative, but the map must not assume broadly that “b25/b50 cells stay zero-containing.” If the regenerated count is two, use an exact count or “some,” not an ambiguous stronger “several.” If the regenerated count is two, use an exact count or “some,” not an ambiguous stronger “several.”

`tab:paired-b25-token` remains on the 1.96 convention. This is consequential: changing it to \(t_{4}=2.776\) would alter at least part of the N-F3 significance register. FD-6 does not authorize that change. §5.1 must distinguish:

- ± sample SD in primary result tables;
- Student-\(t\) intervals in routing figures and regenerated route-removal table;
- 1.96 normal-approximation paired intervals in `tab:paired-b25-token`;
- sequence-block bootstrap intervals in the AR analyses.

---

## 8. Claim-coverage audit

| Coverage group | Verdict | Audit |
|---|---|---|
| Enumeration C-01–C-145 and NC-01–NC-30 | APPROVE | Every identifier appears in map §6, including duplicate-only deletions C-46/C-51/C-57/C-90 and moved C-91. |
| C-93–C-145 appendix groupings | APPROVE-WITH-CONDITIONS | The ranges are nominally complete, but they are not truly uniform “unchanged” groups: App A receives a figure and notation mappings, App B receives \(\Gamma\) mapping and S-2 material, App C receives three tables and FD-6, and App E receives four figures, N-F2 material, a glossary row, and caption/heading edits. Each exception must be audited individually. |
| H1/H2 WikiText-2 | APPROVE-WITH-CONDITIONS | F2+prose is sufficient under §6 conditions. Preserve four named larger islands, N-F3, exact uncertain pair, B16 sentence, and boundary noncomparison. |
| H3/H4 LCA frontier | APPROVE-WITH-CONDITIONS | `tab:lca-frontier` retains all central endpoint/best and memory values. N-F1 is correctly resolved to Stage-B 24916 only. The dropout-free variance comparator must be corrected as noted below. |
| H5/H6 recall nulls | APPROVE-WITH-CONDITIONS | The proposed prose register is sufficient, but C-64’s two-part gate definition, all four local AR means, both bridge recipes, all DiDs, and proxy/circuit caveats are mandatory. |
| H7 estimator correction | APPROVE-WITH-CONDITIONS | Acceptable after FD-1 if the strengthened S-2 sentence described in §7 remains main text. Without the figure, dropping cadence, seed/host scope, or the above-noise comparison would make the estimator choice look post hoc. |
| H8–H10 | APPROVE-WITH-CONDITIONS | H8 retains monotone/no-plateau, flat memory, matched-budget control, and dense-score scope. H9 retains all reverse-bridge numbers and complete-recipe causality. H10 depends on correcting C-55’s “minor throughout mixed region” overstatement and completing FD-6. |
| H11/C-80(ii) | REJECT | The S-5 calibration sentence is referenced at map lines 32, 150, 509, and 530 but is never specified in the paragraph map. A search of 02b finds none of the required calibration numbers \(0.483\!-\!0.524\), \(0.498\), \(0.827\), \(0.787/0.903\), or the combined multi-seed correction. Coverage is nominal, not substantive. |
| NC registry | APPROVE-WITH-CONDITIONS | All 30 entries have locations. The §6 consolidation must explicitly preserve theory-vs-empirical scope, missing comparator at L4096/B4, N-F3, route-ablation interpretation, AR proxy limits, task/protocol separation, dense-score top-\(k\) scope, endpoint-only parity, measured-not-derived oscillation, host caveats, and \(7\times\) slowdown. |

### Required S-5 content

To support C-80(ii)/C-144 without requiring the appendix, the compact main-text calibration register must retain:

- local set rows at 0.483–0.524 around chance 0.5;
- all-past+dense with top-\(k=16\) at 0.498;
- full-routing probe at 0.827;
- prefix-supervision probe at 0.787 versus token 0.903;
- the combined result with its single-seed status or the three-seed correction \(0.8956\pm0.0407\) versus token \(0.9443\pm0.0317\), with top-\(k=16\) \(0.8171\pm0.0114\).

The individual probes are diagnostic and mostly single-seed; they do not establish a universal causal decomposition.

### Additional claim-strength defects

1. **C-79 variance comparison:** map line 146 writes “±0.003 vs ±0.019 (tenfold lower).” The reduction from set-with-dropout ±0.019 to set-dropout-free ±0.003 is approximately sixfold. The approximately tenfold comparison is dropout-free set ±0.0029 versus dropout-free token ±0.0315 (`tab:lca-frontier`, lines 31–32; source 1245–1255). These comparators must be separated.

2. **C-81 versus C-79:** §6 must distinguish “sufficient for the scoped frontier result” from “budget remains binding and trajectories are still rising.” A generic statement that the budget is sufficient would contradict source lines 1261–1263.

3. **C-55:** as noted, “minor predictive carrier throughout the mixed region” is stronger than the source and inconsistent with b75 route-removal means.

---

## 9. Disagreements with 02b

1. **Theorem-4 rename is not identical.** \(E(n-2)-E(n)\) cannot be introduced as a rename of \(E(n-1)-E(n)\).
2. **The notation inventory is incomplete** and places \(D,K,H\) definitions after their first use.
3. **V-1 violates R7** if “anchor–span readout” is used in the Abstract or Introduction before its §3 definition.
4. **The “single retained literal negation” statement is false and unsafe.** Multiple mandatory negations/caveats are explicitly retained elsewhere in the map.
5. **S-5 is not actually specified.** H11 coverage therefore remains incomplete.
6. **`sec:results-claim-boundary` has an active appendix reference at source line 3902.** It is not referenced only at line 1314.
7. **The C-55 positive rewrite is too strong**, especially at b75.
8. **The C-79 variance sentence conflates a sixfold within-set reduction with the tenfold set-versus-token comparison.**
9. **The D-9 ceilings 0.075 and 0.269 are rounded below the exact maxima.**
10. **FD-6 should not presume b50 zero-containing intervals.** Current data suggest only two b25 cases after widening.
11. **F1’s token path cannot say “past tokens” if that excludes the current causal state**, and its thin rail must include positional state.
12. **F1 panel (b) must say ≤2 per group**, and panel (c) must not portray natural AR as a separately supervised task.
13. **F2 should identify which absolute quantity appears in each boundary panel** and should name the four larger headline configurations in prose or caption.
14. **The 8.60 allocation is arithmetic, not demonstrated compression.** In particular, §3, §4, and §6 have little credible slack.

I otherwise accept the author-resolved N-F1/N-F2 decisions, FD-1 trajectory move, FD-4 positive-restatement amendment, D-9 retention, M-2 provenance source, removal of claim-control headings, and the hard no-overage policy.

---

## 10. Blocking conditions and disputed items for the author

1. **Repair Theorem 4:** preserve the one-head marginal-gain definition or create a separate empirical two-head-step object. Mirror only mathematically identical renames.
2. **Complete notation discipline:** define generic \(D,K,H,D_{\rm set},D_g,d_a,d_{\phi,g}\) and all retained display-local symbols before use. Numerical hyperparameter values may remain in §5.1.
3. **Enforce V-1 order:** reserve “anchor–span readout” for its §3 definition and later uses; use ordinary description earlier.
4. **Specify S-5 numerically** with the baseline, separate control changes, combined result, and single-/multi-seed qualifiers.
5. **Correct C-79 variance comparators:** approximately sixfold within the set row; approximately tenfold versus dropout-free token.
6. **Repair the claim-boundary cross-reference:** update active Appendix E line 3902 or retain a compatible alias label. Re-run a full `\ref` scan before retiring either label.
7. **Constrain C-55:** do not call the coarse route minor across every mixed allocation; retain the rise toward coarse-heavy rows and scope the low direct cost to b25.
8. **Correct D-9 precision:** use approximate language or maxima 0.0753 and 0.2691; preserve that these are means without bucket-level intervals.
9. **Implement FD-6 locally:** do not modify the shared 1.96 helper globally. Regenerate, state the exact zero-containing count, and preserve the paired-frontier 1.96 convention.
10. **Retain a verbal definition of the two-part AR gate** when moving its formula to the appendix.
11. **Amend F1:** causal-prefix token attention, current-token-plus-position anchor, ≤2 local atoms per group, eligibility distinct from bandwidth, and natural AR as evaluation rather than training supervision.
12. **Amend F2:** panel-specific absolute boundary quantities, four named larger configurations, ± as sample SD for the retained exact pair, and explicit missing-comparator semantics.
13. **Repair appendix framing:** App E.1 heading/intro; App C.1 table count and heterogeneous provenance; checklist Limitations justification.
14. **Strengthen the main H7 sentence after FD-1:** validation cadence, three-seed/one-host scope, amplitude/ranges, above-noise comparison, endpoint/best values, and appendix trajectory pointer.
15. **Compile before any further deletion.** Apply overage steps only in order, re-audit affected claims, and stop rather than cross 9.0 pages.

---

## 11. Residual reviewer-facing risks if this map is executed

Even after the blocking repairs, a skeptical reviewer may misread:

- F2’s mean heatmap cells as statistically significant comparisons rather than difference-of-means summaries;
- the four headline WikiText-2 islands as the same four islands favored by paired intervals;
- b50’s L4096/B4 feasibility as a measured victory over a missing token endpoint;
- b0 as token attention if the positive all-fine definition is too remote;
- local readback as a local set stack;
- global fiber eligibility as full routing or as nonzero mass on every atom;
- the reverse bridge as isolating candidate fiber, although fiber and dense score mode remain coupled;
- LCA calibration as a factorial causal decomposition despite mostly single-seed probes;
- dropout-free endpoint parity as general model parity;
- with-dropout L4096 as parity rather than the widest-uncertainty tradeoff;
- the approximately tenfold variance statement as a within-set dropout effect;
- moved trajectory evidence as post-hoc checkpoint selection unless H7 remains explicit;
- the current dense-score top-\(k\) result as a universal sparse-routing failure;
- natural repeated-bigram targets as guaranteed long-range retrieval events;
- MQAR chance performance as architectural incapacity even though token is also near chance;
- whole-group ablations as per-head specialization;
- “minor coarse carrier” as applying to b75;
- Student-\(t\), 1.96 normal, bootstrap, and sample-SD uncertainty conventions as interchangeable;
- memory savings as speed savings despite the approximately \(7\times\) launcher-time slowdown;
- the theory’s score-tensor coefficient as a formula for total VRAM or a subquadratic result;
- the one-tokenizer WikiText-2 result as demonstrated transfer.

The revised map is scientifically viable after the listed amendments. Its main remaining practical risk is that the 8.60-page allocation is too optimistic for the retained mathematics and consolidated limitations; that risk must be resolved by compilation, not by weakening evidence or dropping qualifiers.
