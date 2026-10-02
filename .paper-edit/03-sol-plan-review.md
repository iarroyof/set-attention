# 03 — Sol Adversarial Plan Review

## 1. Summary verdict

**Overall verdict: REVISE.**

The map is directionally careful but is not yet an executable 9-page plan. At the requested section-level granularity, I adjudicated **60 units: 12 APPROVE, 39 APPROVE-WITH-CONDITIONS, and 9 REJECT**. The count includes the H1–H11 coverage assertions; sentence-level cuts inherit their enclosing group’s verdict.

### Principal blockers

1. **The savings arithmetic does not add up.** The section subtotals in map §4 sum to approximately **9.07 pages**, not 9.9–10.6. The non-float entries sum to 7.94 pages including heading savings, not the claimed 8.74; the discrepancy is exactly 0.80 pages. On the map’s own prices, the recommended paper lands near **11.93 pages**, and R-1–R-5 together land near **10.13–10.33 pages**, not 8.6–9.4.
2. **C-80(ii)/H11 remains appendix-dependent.** The claim that aggregation appears only after reachability, supervision density, and routing bandwidth are opened needs a compact numeric calibration record in the main text. Appendix-only support violates guardrail 30.
3. **The old claim-boundary content and its label are split incorrectly.** The map sends C-58 to new §4.5 but sends `sec:results-claim-boundary` with the MQAR text to new §4.3.
4. **The §3.3/§4.1 condensation drops the L2048/B3 allocation-premise near-violation**, making the conditional theorem look cleaner than the evidence permits.
5. **N-F1 cannot knowingly remain as 24910 in prose versus 24916 in the retained main table.**
6. **R-3 is unsafe:** the trajectory figure is central evidence for the estimator correction, not merely illustration.
7. **R-5 is an unspecified blanket authorization rather than a reviewable sentence-level plan.**
8. **The option to drop the rarity/position negative control is not approved.** C-56/NC-22 currently needs an evidence anchor, not silent removal.
9. Moving the global-bridge table into Appendix C.1 requires changing that subsection’s provenance framing: it currently says all eight tables there are script-generated and none is hand-typed.

### Accepted proposals

Unconditionally accepted are the first three DELETEs, all six recommended float KEEPs, the refusal to move `tab:sd-grid-final-matrix` and `tab:lca-frontier`, and appendix-only placement of the detailed MQAR table given the retained main-text gate evidence. Most other moves and condensations are acceptable only under the evidence-preservation conditions below.

All actions must leave the inactive blocks at source lines 1398–1766, 3398–3555, and 3704–3761 untouched.

---

## 2. Verdicts on DELETEs

### 2.1 Introductory organization paragraph, lines 170–175

**Verdict: APPROVE.**

This is a roadmap only. It supports no C-xx claim and no NC-xx boundary. Deleting it does not affect the model or Results cross-references, provided surviving references are mechanically updated after section mergers. No guardrail is implicated.

### 2.2 §3.2 roadmap display, lines 303–313

**Verdict: APPROVE.**

The display carries no unique mathematical content: the active main text still defines the token state, banks, fibers, pooling, set stacks, routing, span, and readout in lines 314–450. This does not authorize removing any of those definitions or relying solely on Appendix A. C-27 remains supported in the main text; guardrails 1, 6–10 remain satisfied.

### 2.3 Figure-role meta-paragraph, lines 710–721

**Verdict: APPROVE.**

C-46 is self-referential justification, not empirical evidence. Once three referenced mechanism figures remain appendix exhibits, the paragraph is more confusing than useful. Delete its obsolete references rather than leaving a misleading claim that four main-text views are intentionally nonredundant.

### 2.4 Duplicate sum-versus-normalized-average passages, lines 1829–1836 and 1876–1883

**Verdict: APPROVE-WITH-CONDITIONS.**

Deletion is safe only if one main-text occurrence retains all of C-83:

- P3 oracle accuracy 0.985;
- counting versus normalized softmax routing as a diagnosis;
- additive routing as a motivated test, not a predicted repair;
- any linear-plus-sparse-retrieval hybrid as a new architecture with separate accounting;
- no post-hoc revision of the set-only claims.

The completed global-recipe AR null from line 1829 must remain represented by C-82/C-87. This preserves NC-07, NC-09, and guardrails 17, 23, 26, and 28.

---

## 3. Verdicts on MOVEs and section mergers

### 3.1 MOVE `fig:benchmark-lm-paths` to Appendix E.1

**Verdict: APPROVE-WITH-CONDITIONS.**

The proposed main-text replacement is sufficient only if it retains:

- the four-task separation, C-24;
- separate fine/coarse banks and routing before concatenation, C-25;
- local candidate fiber as token-to-atom readback, not a local set stack, NC-29;
- endpoint-window, candidate-gather, and nonbinding top-\(k=16\) for the registered matrix, C-41;
- all-past, dense scoring, and separately stated bandwidth for global-recipe experiments;
- the fact that candidate-fiber choice is a routing-recipe control, not a module change, C-26.

Appendix E.1 lines 3785–3788 must also be updated: its heading currently lists only MQAR, natural AR, and LCA and explicitly says the WikiText-2 diagram remains inline. Guardrails 7–10, 15, 18, and 30 apply.

### 3.2 MOVE `tab:mrp2-ar-hits-global-bridge` to Appendix C.1

**Verdict: APPROVE-WITH-CONDITIONS.**

For the central H5 null, the proposed paired AR differences are sufficient when retained together with the existing DiD evidence:

- b0: \(+0.174\,[0.155,0.192]\);
- b25: \(+0.146\,[0.124,0.168]\);
- b75: \(+0.233\,[0.213,0.254]\);
- all three intervals exclude zero;
- DiDs \(+0.0069[-0.0096,0.0241]\), \(-0.0039[-0.0228,0.0152]\), and \(+0.0178[0.0001,0.0356]\);
- three seeds, one host, dropout disabled, all-past+dense+full-routing, and no pooling with the local table;
- “worse on both subsets” must remain a statement about observed means, not a claim of paired non-AR significance;
- the proxy and internal-algorithm caveats from lines 1059–1061 must remain.

The destination condition is incomplete. Appendix C.1 lines 3349–3356 currently say that its **eight** tables are generated by `build_mrp1_extra_tables.py` and that none is hand-typed. The moved bridge table must not be swept under that provenance statement unless generation is verified. A separate subsection or explicitly differentiated provenance is required. Claims C-66–C-68 and NC-09, NC-11, NC-19; guardrails 9, 18, 20, 22, 28, and 30.

### 3.3 MOVE `fig:lca-blur-frontier` to Appendix E

**Verdict: APPROVE-WITH-CONDITIONS.**

The main text must retain the complete selection logic at source lines 1114–1124:

- global candidate fiber, dense scoring, full routing, and prefix supervision;
- three-seed L1024 sweep;
- b75 \(0.9233\pm0.0157\);
- b50 and b25 means \(0.8956\)–\(0.8974\);
- b100 on the degraded side;
- nonmonotonicity;
- the task-dependent b25-to-b75 inversion relative to WikiText-2.

`tab:lca-frontier` remains in the main text and supplies the token comparison and \(-12.5\%\) memory value. Thus C-72 remains independently evaluable without the appendix. Guardrails 18, 23, 24, and 30.

### 3.4 MOVE `fig:lca-topk-bandwidth` to Appendix E

**Verdict: APPROVE-WITH-CONDITIONS.**

Main text must retain:

- three seeds per bandwidth at b75/L1024;
- monotone accuracy with no measured plateau;
- flat 2347–2408 MiB peak VRAM;
- dense \([B,H,T,M]\) score materialization as the reason;
- the matched-budget L2048 \(0.8099\) versus \(0.9353\) control;
- scope to the current dense-score implementation;
- no claim that top-\(k\) is universally useless or that sparse scoring cannot save memory.

Those data are enough to evaluate C-75/NC-13 without the moved figure. Guardrails 7, 9, 23, 24, and 30.

### 3.5 Merge old `sec:results-all-fine-control` into §4.1 and retire its label

**Verdict: APPROVE-WITH-CONDITIONS.**

The label has no references, but the merged content must preserve:

- b0 is the all-fine set control, not token attention;
- b25 beats b0 in mean PPL at most completed islands;
- memory comparisons are only where both rows are observed—never across the censored L4096/B4 b0 cell;
- L512/B16 is a token-versus-set exception, whereas L1024/B4 is the island where b0 is the best set row;
- b0’s Pareto statement must not make the censored b0 boundary look measured;
- the token-versus-set Pareto claim and the set-only allocation-premise test remain distinct;
- the L2048/B3 premise near-violation remains somewhere in main text.

C-47/C-48, NC-02/NC-04/NC-05; guardrails 3, 11–14, 28, and 30.

### 3.6 Merge old `sec:results-blur-capacity` into §4.1 and retire its label

**Verdict: APPROVE-WITH-CONDITIONS.**

Retain exactly:

- quality is nonmonotone in blur;
- b50 is a memory-saving compromise, not the universal optimum;
- measured coefficients \(1.01/0.82/0.64/0.45/0.25\);
- predicted coefficients \(1/0.81/0.63/0.44/0.25\);
- the fit concerns measured peak-VRAM quadratic coefficients, whereas Theorem 3 counts named score tensors;
- the L4096/B4 b50 result is feasibility, not a direct PPL win over a censored token row.

This merger is safe; deletion of the duplicate C-51 paragraph is not permission to shorten the load-bearing C-44 copy. Claims C-49–C-51, NC-01, NC-04, NC-15; guardrails 2 and 11–14.

### 3.7 Merge `sec:results-lca-task` into the LCA frontier section

**Verdict: APPROVE-WITH-CONDITIONS.**

The proposed keep-list omits an important protocol correction from lines 1091–1093: ordinary LM supervises every next-token position, whereas final-token-only supervision belonged to the initial LCA calibration. That distinction must remain to prevent reviewers from attributing the repair to candidate fiber alone or imagining that WikiText-2 used endpoint-only supervision.

Also retain chance 0.5, 20,000 generated examples, deterministic generation, shared within-LCA controls, and “complements rather than replaces WikiText-2/no natural-language conclusions.” Claims C-70/C-71, NC-10/NC-11/NC-25/NC-29; guardrails 10, 18, and 23–25.

### 3.8 Split old `sec:results-claim-boundary` between new §4.3 and §4.5

**Verdict: REJECT.**

The map moves the actual frontier-boundary content C-58 from lines 901–907 into new §4.5 but moves the label `sec:results-claim-boundary` with the MQAR paragraph into new §4.3. The surviving reference at line 1314 would then point to mechanism-probe content rather than the boundary it claims to tighten. This is a semantic cross-reference failure, not merely renumbering.

It also delays the four explicit nonclaims until after the mechanism probes they were intended to frame, weakening NC-01/NC-02/NC-03/NC-07 and guardrails 17, 28, and 30.

**Minimal safe alternative:** keep C-58 and its label together at the start of the merged mechanism-probe section, immediately before MQAR; or retire the old label and remove the “tightens” cross-reference while keeping C-58 in the updated-boundary section. Do not attach the label to unrelated MQAR text.

---

## 4. Verdicts on CONDENSE/MERGE groups

### 4.1 Abstract, lines 82–117

**Verdict: APPROVE-WITH-CONDITIONS.**

Dropping head-split parentheticals is safe. The condensed abstract must still contain:

- corrected five-seed exact-dense WikiText-2 scope;
- **mean** quality–memory frontier relative to both token and b0 at all four named islands;
- censored token/b0/b25 versus feasible b50 at L4096/B4;
- synthetic LCA, global routing recipe, endpoint parity, \(-13.7\%\), and higher token best-of-trajectory;
- local and global AR nulls plus the non-AR localization;
- exact-dense quadratic-family nonclaim;
- task dependence rather than a universal recipe.

C-01–C-08, NC-01, NC-04, NC-09, NC-14, NC-18; guardrails 1–2, 11–14, 18, 22–24, and 28.

### 4.2 Introduction, lines 121–168

**Verdict: APPROVE-WITH-CONDITIONS.**

Preserve b0≠token, the thin noncontextual anchor, separate group paths, CI caution, short-island token-favoring cases, all three theory nonclaims, and both recall nulls. “Interior at larger islands” cannot become universal interior optimality. C-09–C-15; guardrails 2–6, 11–14, 17, 21–22, and 28.

### 4.3 Related Work, lines 186–220

**Verdict: APPROVE-WITH-CONDITIONS.**

The detailed five-work comparison may be stated once, but the condensed section must retain the unique claims that:

- prior sparse/routed methods retain tokens as primary objects;
- this model changes the contextual objects through causal atom pooling;
- the active branch is neither recurrent nor external memory;
- the efficiency change occurs in one exact-dense forward pass;
- sparse and landmark branches are provenance, not active evidence.

C-16–C-20 and guardrail 29. A bare citation list plus pointer to §3.1 would be insufficient.

### 4.4 §3.1 Background, vocabulary, and task definitions, lines 234–277

**Verdict: APPROVE-WITH-CONDITIONS.**

Use only glossary terms. Candidate fiber, routing bandwidth, score mode, routing recipe, blur allocation, model row, island, Pareto-better, matched-quality tradeoff, PPL/NLL, and peak VRAM must not be replaced by loose synonyms such as “routing setting,” “sparsity knob,” or “memory efficiency.”

Natural AR must remain an evaluation slice of LM checkpoints, MQAR an exact binding-transport diagnostic, and LCA distributed count aggregation. The moved figure’s “local readback is not a local set stack” clause is mandatory. C-20–C-25; guardrails 3, 7–10, 18–20, and 23.

### 4.5 §3.2 Executed model, lines 295–469

**Verdict: APPROVE-WITH-CONDITIONS.**

Inlining or merging displays is acceptable only if it leaves every expression mathematically identical. In particular:

- strict-past bank cardinality and endpoints;
- endpoint-window and all-past fibers;
- soft-trimmed Boltzmann pooling;
- exact-dense group stacks with geometry/content/mask terms;
- pre-stack pooled states as router keys and post-stack states as values;
- empty-fiber zero route;
- separate group routes and concatenation;
- \(W_o\) behavior;
- `anchor_span` with no contextual token tower;
- CE-only training;
- global fiber not part of the registered WikiText-2 matrix.

No intuitive paraphrase may say that router keys are contextualized atoms or that the anchor is a token-attention bypass. C-26–C-30, NC-27/NC-28; guardrails 1, 6–10, and 15.

### 4.6 §3.3 Structural theory, lines 476–594

**Verdict: REJECT.**

Keeping all four theorem statements verbatim is correct, but the proposed gloss keep-list omits the L2048/B3 near-violation reported at lines 762–763 and Appendix B lines 3147–3155. Retaining only “8/10, fails L1024/B4” makes the allocation premise appear cleaner and more predictive than it is. This violates C-38/C-48, NC-14, and guardrails 13 and 28.

The condensed contextual-path gloss should also retain the full-span consequence that the ablated model is a token-and-position predictor, not merely the one-group ablation license.

**Minimal safe alternative:** add the L2048/B3 within-one-confidence-interval violation, despite b25 remaining the minimizer, to either the theorem gloss or the merged all-fine-control paragraph. This costs approximately one clause.

### 4.7 Results protocol and primary WikiText-2 matrix, lines 598–708

**Verdict: APPROVE-WITH-CONDITIONS.**

Retain:

- exact dense token and set rows;
- model dimensions, epochs, learning rate, disabled components, readout, and blur definitions once;
- five seeds for every populated matrix cell and seeds 0–2 for AR;
- no LCA/WikiText row pooling;
- strict endpoint scanner and no smoke/limited-data rows;
- endpoint-window, candidate-gather, nonbinding top-\(k=16\);
- native-batch island separation;
- censored means missing, not imputed;
- 9/10 best-set and 8/10 best-overall counts;
- both token-best islands;
- at least one exact PPL/VRAM comparison;
- the four-of-ten/one-of-ten paired-interval caveat.

C-40–C-45, NC-03–NC-05; guardrails 8 and 11–14. N-F3 applies.

### 4.8 All-fine-control content, lines 726–763

**Verdict: APPROVE-WITH-CONDITIONS.**

One representative b25-versus-b0 comparison is enough because the main matrix remains. The compression must distinguish:

- b25 versus b0 behavior;
- token versus set behavior;
- Pareto-front membership;
- the conditional set-only allocation premise.

L512/B16 and L1024/B4 are not interchangeable “exceptions,” and no comparison may be made against censored b0 at L4096/B4. Preserve the L2048/B3 near-violation. C-47/C-48, NC-02/NC-04; guardrails 3 and 11–14.

### 4.9 Blur sweep and capacity content, lines 768–797

**Verdict: APPROVE-WITH-CONDITIONS.**

Keep both coefficient vectors exactly, the measured-versus-predicted distinction, the registered fit scope, and the score-tensor-versus-total-VRAM caveat. Preserve \(893.2\pm39.3\) PPL and the no-direct-token-comparison condition. C-49–C-51, NC-01/NC-04/NC-15; guardrails 2 and 14.

### 4.10 Fine/coarse diagnostics, lines 802–878

**Verdict: APPROVE-WITH-CONDITIONS.**

Because all floats supporting C-52–C-55 are appendix-only, all of the following remain main-text evidence:

- sub-token-to-one-token fine range versus approximately three-token coarse range;
- fine masses 0.63–0.69 in b0 and 0.83–0.88 in mixed rows;
- b25 coarse mass 0.50–0.51, within 0.01 of uniform;
- 53/53 consistency checks;
- b25 fine-removal 2.9–3.2 nats;
- coarse-removal near zero with **several**, not all, intervals containing zero;
- fine-removal trend approximately 4.0 to 1.0–1.3 nats;
- “supports complementarity,” not causation;
- allocation dependence, not a per-head or retrieval-circuit claim;
- coarse range is not “long-range retrieval.”

C-52–C-55, NC-06/NC-23; guardrails 15–17 and 30.

### 4.11 Rarity/position negative-control option, lines 887–891

**Verdict: REJECT.**

The map leaves an author option to drop C-56 because it is uncited. That removes the only explicit negative control against a trivial rare-token or late-context explanation of the frontier. This violates NC-22 and guardrails 28 and 30.

**Minimal safe alternative:** retain the bounded observation and add one representative source-backed number or an appendix evidence table/pointer. An internal audit-file path alone is weaker than a manuscript evidence anchor. Do not retain the stronger “not an artifact” inference without the supporting breakdown.

### 4.12 MQAR condensation, lines 907–927

**Verdict: APPROVE-WITH-CONDITIONS.**

Main text must retain:

- 18 rows;
- all near chance, explicitly including token;
- b25 query accuracy 0.000247;
- prespecified 0.90 gate;
- gate as an interpretation license, not a state-of-the-art threshold;
- L2048/B4 and one-context-length scope;
- registered local recipe;
- no general “architecture cannot recall” conclusion;
- direct all-past selection was not tested by this MQAR matrix.

C-59/C-60, NC-08/NC-26; guardrails 18–19, 21, and 26–28.

### 4.13 Natural repeated-bigram AR condensation, lines 932–1082

**Verdict: APPROVE-WITH-CONDITIONS.**

Preserve the target definition and proxy caveat, three-seed local protocol, 48,546/638,976 and 7.6%, exact decomposition signs, all mechanism-gate intervals, both local ablation pairs, complete global recipe, no-pooling rule, paired bridge differences, all three DiDs, the four-way cross-recipe confound, majority-following ablations, and the recipe-robust but scoped null.

The following wording boundaries are mandatory:

- “consistent with” the WikiText-2 reverse bridge, not shown by the AR comparison;
- no proof that every marked target uses retrieval;
- no proof of circuit absence;
- no per-head interpretation from unequal group sizes.

C-61–C-69, NC-06/NC-09/NC-10/NC-16/NC-19; guardrails 7, 9, 18, 20, 22–23, 26, and 28.

### 4.14 LCA motivation and task, lines 1087–1109

**Verdict: APPROVE-WITH-CONDITIONS.**

Retain the omitted supervision distinction from lines 1091–1093, the whole-context motivation, chance 0.5, lengths, marker-count target, deterministic generation, 20,000 examples, shared within-task controls, and no natural-language conclusion. The initial local-LCA failure must be characterized as a joint transport/training bottleneck, not candidate-fiber impossibility. C-70/C-71, NC-10/NC-11/NC-25/NC-29; guardrails 10, 18, and 23–25.

### 4.15 LCA setup and first three patterns, lines 1114–1172

**Verdict: APPROVE-WITH-CONDITIONS.**

Preserve all recipe components, the task-dependent b75 selection, both quality and variance asymmetries, the L2048 budget correction, matched-quality rather than Pareto language, host mixing, the three memory percentages, the 30-update admission-run caveat, and implementation-scoped top-\(k\) null. C-72–C-75, NC-12/NC-13/NC-15/NC-24. N-F1 must be resolved separately.

### 4.16 L4096 correction and dropout-free frontier, lines 1175–1263

**Verdict: APPROVE-WITH-CONDITIONS.**

The target of approximately 32 retained lines across the two paragraphs is aggressive but semantically possible only if it preserves:

- failed endpoint interpretation and its retraction;
- oscillation magnitude and both family ranges;
- phase-sample conclusion;
- at least one bitwise replication check;
- one-host, three-seed best/endpoint pairs;
- \(\approx0.05\) and \(\approx0.03\) gaps;
- no with-dropout parity;
- dropout-free endpoint parity only;
- token’s higher best-of-trajectory;
- \(-13.7\%\), variance comparison, structural-versus-dropout memory decomposition, and budget binding;
- approximately \(7\times\) slower with launcher-timestamp qualification;
- measured account but no derivation.

C-76–C-79, NC-17/NC-18/NC-21/NC-30. N-F2 must be explicitly scoped.

### 4.17 Updated boundary items (i)–(iv), lines 1313–1348

**Verdict: REJECT.**

The map knowingly leaves C-80(ii)’s numerical evidence entirely in Appendix E.8. A reviewer cannot evaluate the assertion that aggregation appears only after reachability, supervision density, and routing bandwidth are opened without seeing the failed baseline and intervention cascade. This violates C-80/C-144, F9, and guardrails 24, 25, and 30.

**Minimal safe alternative:** retain a compact main-text numeric register containing, at minimum:

- registered set rows 0.483–0.524 around chance 0.5;
- all-past+dense with top-\(k=16\): 0.498;
- full-routing probe: 0.827;
- prefix-supervision probe: 0.787, token 0.903;
- combined result with its single-seed status or the three-seed correction \(0.8956\pm0.0407\) versus token \(0.9443\pm0.0317\), with top-\(k=16\) \(0.8171\pm0.0114\).

The probes must remain diagnostic, not matrix evidence or a universal causal theorem.

### 4.18 Reverse bridge, lines 1350–1396

**Verdict: APPROVE-WITH-CONDITIONS.**

All requested numbers are load-bearing and must remain:

- \(861.6\pm24.2\to1070.9\pm39.2\);
- \(972.4\pm27.7\to1155.5\pm70.7\);
- \(893.5\pm26.8\to1125.7\pm46.0\);
- \(1006.4\pm26.9\to1120.5\pm28.7\);
- token \(990.6\pm15.0\), \(+4.8\%\);
- dropout restoration \(1125.0\pm42.5\) and \(+31\%\) memory;
- top-\(k=16\) all-past \(1209.3\pm86.7\) versus full routing \(1205.4\pm73.4\).

The inference must be limited to:

- dropout and full routing are not the observed cause;
- candidate fiber and dense score mode remain coupled;
- the complete routing recipe changes the frontier;
- only two WikiText-2 islands were re-run;
- “quality-neutral dropout” is scoped to the named set-row control;
- host variance may contribute at L3584/B3.

Do not describe the control as isolating candidate fiber by itself. C-84, NC-12/NC-19/NC-24; guardrails 7, 9, 18, 24–25, and 28.

### 4.19 Conclusion, lines 1769–1796

**Verdict: APPROVE-WITH-CONDITIONS.**

A single paragraph is acceptable if it retains within-island/mean/censored scope, endpoint-versus-best distinction, current-implementation top-\(k\) null, MQAR gate, both AR recipes, no dedicated retrieval circuit, and task-dependent routing. C-85–C-87, NC-01/NC-06/NC-08/NC-09/NC-13/NC-18; guardrail 28.

### 4.20 Future Work, lines 1805–1890

**Verdict: APPROVE-WITH-CONDITIONS.**

Retain the 0.68/0.44/0.54 accounting triple, no sparse-memory claim after dense scoring, no subquadratic claim for chunking/fusion, MRP-5’s “not run/no transfer result,” within-dataset-only comparisons, and the fixed-peak-VRAM comparison. Detailed MRP-5 protocol and literature alignment may be moved or compressed further. C-88–C-92, NC-01/NC-13/NC-20.

---

## 5. Verdicts on float KEEPs and variants R-1–R-5

The map actually has **six**, not five, recommended float KEEPs; their stated retained footprint of 1.81 pages corresponds to six.

| Unit | Verdict | Review |
|---|---|---|
| KEEP `fig:set-dictionary-architecture` | APPROVE | Appropriate main architecture visual for C-01/C-27/C-29 and guardrails 1, 6, and 15. |
| KEEP `fig:sd-blur-path-frontier` | APPROVE | Direct visual register for H1/H2, including absent-not-imputed censoring. |
| KEEP `tab:sd-grid-final-matrix` | APPROVE | Non-negotiable main evidence for H1/H2. |
| KEEP `tab:mrp2-ar-hits` | APPROVE | Appropriate direct exhibit for the central local-recipe negative result. |
| KEEP `tab:lca-frontier` | APPROVE | Non-negotiable main evidence for H3/H4. |
| KEEP `fig:lca-l4096-trajectories` | APPROVE | Direct evidence for H7 and the estimator correction. |
| R-1 MOVE architecture figure | APPROVE-WITH-CONDITIONS | Safe only if §3.2 retains the full code-faithful architecture and adds an explicit appendix pointer. Do not replace equations with an intuitive pooled-attention summary. |
| R-2 MOVE blur-frontier figure | APPROVE-WITH-CONDITIONS | The main matrix, four-island direction, b100 shape, censoring, and b50 boundary must remain. Reviewer-facing presentation weakens, but evidence remains in main. |
| R-3 MOVE trajectory figure | REJECT | The trajectory shape is central evidence that the endpoint is a phase sample throughout training. Ranges and extrema alone do not let a reviewer inspect persistence, phase, or checkpoint behavior without the appendix. This conflicts with H7’s ledger minimum and guardrail 30. **Minimal safe alternative:** keep the figure, condense its caption, and move secondary oscillation-origin controls to Appendix B. |
| R-4 MOVE local AR table | APPROVE-WITH-CONDITIONS | Retain all four AR means and sample SDs, token-best-every-seed, the exact AR/non-AR decomposition, all gate intervals, target share, seed count, and proxy caveat. If the global table also moves, these prose numbers become the sole main-text numeric register for H5. |
| R-5 deeper sentence-level condensation | REJECT | It specifies target line counts but no sentence dispositions. “No claim content lost” is not auditable, especially for F2/F7/F9-heavy sections. **Minimal safe alternative:** provide a sentence-level map for the proposed extra 0.4–0.6 pages and re-review it before execution. |

The map’s risk section also reuses the name **R-4** for the rarity/position-control issue, conflicting with R-4 as the local AR-table move. Rename that issue before author approval.

---

## 6. N-F1/N-F2/N-F3 handling

### 6.1 N-F1: 24910 versus 24916 MiB

**Verdict: REJECT.**

Copying 24910 from source line 1136 while retaining 24916 in `tab:lca-frontier` leaves a direct main-text contradiction about the same L4096 b75 peak. Unlike N-F2, the ledger identifies no distinct experimental object. The \(-26.2\%\) calculation is consistent with the table value.

**Minimal safe alternative:** author-verifies the artifact and makes the prose/table value identical, or removes the duplicate exact b75 MiB value from prose while retaining the main table, 33746-MiB token value, \(-26.2\%\), and admission-run caveat. No silent numerical repair.

C-73, guardrail 30; source lines 1134–1138 and `lca_frontier.tex` lines 25–26.

### 6.2 N-F2: 0.880→0.941 versus 0.936±0.007

**Verdict: APPROVE-WITH-CONDITIONS.**

The values may coexist only if the manuscript explicitly distinguishes the single-control object at source lines 1221–1225 from the three-seed, one-host L2048 result \(0.9358\pm0.0067\) in `tab:lca-frontier` and its rounded appendix restatement \(0.936\pm0.007\) at lines 3990–3992. Length, seed count, estimator, and dropout protocol must be unambiguous. Otherwise reviewers will read this as numerical drift.

A safe compression alternative is to relocate the single-control detail with the secondary oscillation diagnostics rather than retain an unexplained 0.941 in main text. C-77/C-139, NC-21.

### 6.3 N-F3: mean frontier versus per-island significance

**Verdict: APPROVE-WITH-CONDITIONS.**

Kimi correctly preserves the distinction. The four headline mean-frontier islands are not the same as the four islands where the paired interval favors b25:

- headline mean frontier: L2048/B4, L3584/B3, L3584/B4, L4096/B3;
- paired interval favors b25: L512/B3, L512/B4, L3584/B3, L4096/B3;
- token favored: L512/B16;
- five others overlap zero.

The compressed paper must retain “mean quality–memory frontier,” five-seed scope, and the four-of-ten/one-of-ten caveat. It must never say that b25 significantly wins at the four headline islands. C-03/C-11/C-42, NC-05; guardrails 11–13.

---

## 7. Gap statement and evidence floor

### 7.1 Qualitative admission that the recommended map is insufficient

**Verdict: APPROVE.**

Kimi appropriately refuses to conceal a shortfall with unsafe evidence cuts.

### 7.2 Quantitative savings and claimed landing range

**Verdict: REJECT.**

The arithmetic in map §4 is internally inconsistent:

- listed section subtotals, including heading savings, sum to approximately **9.07 pages**;
- listed non-float savings sum to **7.94**, not 8.74;
- adding the stated 1.13 float savings gives **9.07**, not approximately 10.0;
- the unexplained discrepancy is exactly 0.80 pages.

Using the stated prices:

- recommended map: \(21-9.07\approx11.93\) pages;
- plus R-1–R-5: savings \(10.67\)–\(10.87\), leaving approximately **10.13**–**10.33** pages;
- remaining gap: approximately 1.13–1.33 pages to the hard 9-page limit, and 1.43–1.63 pages to the 8.7 safety target.

Float placement is nonlinear, so compilation remains authoritative, but the current plan cannot claim a plausible 8.6–9.4 landing from its own unit prices.

**Minimal safe alternative:** correct the subtotal arithmetic, remove any double count, state the larger residual gap, and require a compile before author approval of further cuts.

### 7.3 Refusal to move `tab:sd-grid-final-matrix` and `tab:lca-frontier`

**Verdict: APPROVE.**

These are the correct evidence floor. Moving either would force reviewers into the appendix for the central WikiText-2 or LCA evidence and violate H1–H4 and guardrail 30.

### H1–H11 coverage audit

| Headline | Verdict | Audit |
|---|---|---|
| H1 WikiText-2 mean frontier | APPROVE-WITH-CONDITIONS | Matrix, protocol, counts, one exact example, and N-F3 caveat remain. R-2 is acceptable only under those conditions. |
| H2 L4096/B4 feasibility | APPROVE-WITH-CONDITIONS | Self-contained if censored means missing/not imputed and “not a direct token win” remain beside the matrix. |
| H3 LCA memory edge with length | APPROVE-WITH-CONDITIONS | `tab:lca-frontier`, percentages, theorem scope, and admission-run caveat remain; N-F1 must be resolved. |
| H4 dropout-free endpoint parity | APPROVE-WITH-CONDITIONS | Table and qualifier stack suffice only with endpoint/best separation, \(-13.7\%\), variance, and budget caveat. |
| H5 no set-specific AR advantage | APPROVE-WITH-CONDITIONS | The proposed bridge differences are sufficient together with DiDs, exact local decomposition, protocols, and proxy/circuit caveats. |
| H6 MQAR null | APPROVE | Main prose with 18 rows, including token, 0.000247, and 0.90 gate is sufficient; detailed table may remain appendix-only. |
| H7 trajectory correction | APPROVE-WITH-CONDITIONS | Covered under the recommended KEEP; not covered under R-3. |
| H8 top-\(k\) dominated in dense mode | APPROVE-WITH-CONDITIONS | Main prose has monotone quality, flat VRAM, and matched-budget loss; retain current-implementation scope. |
| H9 reverse bridge | APPROVE-WITH-CONDITIONS | Numeric coverage is adequate, but the causal conclusion must remain at recipe level because fiber and score mode are coupled. |
| H10 group diagnostics | APPROVE-WITH-CONDITIONS | Covered only if every F2 number and the co-occurrence/noncausation boundary remain in main text. |
| H11 task-separation synthesis | REJECT | C-80(ii)’s calibration evidence remains appendix-only, and the C-58 label/content split is semantically defective. **Minimal safe alternative:** repair both issues as specified in §§3.8 and 4.17. |

### Safe additional savings Kimi missed

These are additive only after sentence-level review:

1. **Move secondary oscillation-origin controls** from lines 1209–1228 to the existing Appendix B limitations discussion, while retaining amplitude, phase-sample conclusion, bitwise replication, best/endpoint comparisons, and no-parity boundary: approximately **0.10–0.15 pages**.
2. **Move most unexecuted MRP-5 protocol detail** from lines 1849–1863 to the appendix, retaining one-tokenizer/one-budget scope and “not run/no transfer result”: approximately **0.05–0.10 pages** beyond the current target.
3. **Remove main-text narration of axes for appendix-only mechanism figures**, retaining the numeric diagnostics and “coarse is not the dominant carrier” conclusion: approximately **0.03–0.06 pages**.
4. **A compact main-text numeric register for the reverse bridge** could replace some prose enumeration while retaining all caveats: perhaps **0.10–0.20 pages**, but this requires separate layout and semantic review.

These total only about **0.28–0.51 pages** and do not close the corrected residual gap. Reaching nine pages therefore requires an author-level scope decision, not moving either evidence-floor table or deleting negative results.

---

## 8. Disputed edits

The following require an explicit author checkpoint:

1. Resolve N-F1 rather than publishing 24910 and 24916 for one measurement.
2. Verify and label the distinct objects behind N-F2.
3. Keep C-58 and `sec:results-claim-boundary` together.
4. Restore the L2048/B3 allocation-premise near-violation to a main-text keep-list.
5. Add main-text numeric support for C-80(ii)/H11.
6. Keep `fig:lca-l4096-trajectories`; reject R-3.
7. Replace generic R-5 with a sentence-level map.
8. Do not drop C-56/NC-22 without adding an evidence anchor.
9. If the global AR table moves, repair Appendix C.1’s “eight generated tables/no hand-typed table” provenance statement.
10. Preserve the ordinary-LM-versus-initial-LCA supervision distinction from lines 1091–1093.
11. Keep reverse-bridge causality at the complete-routing-recipe level.
12. Correct the savings arithmetic and float-KEEP count before approving a rewrite.
13. Rename the duplicate “R-4” risk identifier.

---

## 9. Reviewer-facing risks of executing the approved map

A skeptical NeurIPS reviewer could otherwise misread the compressed paper as claiming:

- statistically significant b25 superiority at the four headline WikiText-2 islands;
- a measured b50 victory over censored token attention at L4096/B4;
- b0 as token attention or an exact token limit;
- a local set stack rather than local token-to-atom readback;
- that the global candidate fiber alone causes the WikiText-2 degradation;
- that LCA rows are comparable to or pooled with WikiText-2 rows;
- with-dropout parity at L4096;
- general model parity from dropout-free endpoint parity despite token’s higher best-of-trajectory;
- a universal failure of top-\(k\), rather than failure after dense score materialization in this implementation;
- absence of any retrieval circuit from the MQAR/repeated-bigram nulls;
- that every repeated-bigram target requires long-range retrieval;
- per-head specialization from whole-group ablations with unequal head counts;
- that the approximately three-token coarse routing range is long-range recall;
- total-VRAM or subquadratic scaling from the named score-tensor coefficient;
- that the calibration cascade causally isolated one repair despite single-seed probes and joint controls;
- that additive routing is predicted to solve retrieval;
- that MRP-5 transfer has been run;
- memory efficiency as speed efficiency despite the approximately \(7\times\) launcher-time slowdown;
- robust LCA variance estimates without noticing the host-mixing caveat;
- numerical sloppiness from N-F1/N-F2;
- unsupported robustness from the rarity/position statement.

The proposed compression is also extremely prose-dense. If every listed number is compressed into the stated line targets, readability itself may become a review liability even when semantic content technically survives.

---

## 10. Disagreements with Kimi's map

1. The recommended savings are not approximately 10 pages by the map’s own subtotals; they are approximately 9.07.
2. Consequently, R-1–R-5 do not plausibly reach 8.6–9.4 pages on the stated prices.
3. R-3 is not evidence-safe because the trajectory figure is central to H7.
4. R-5 is too underspecified to approve.
5. Appendix-only calibration evidence is not acceptable for C-80(ii)/H11.
6. The §3.3/§4.1 keep-list is incomplete without the L2048/B3 near-violation.
7. The claim-boundary label should not travel separately from C-58.
8. N-F1 should be resolved or deduplicated, not deliberately preserved as a visible contradiction.
9. The global-bridge MOVE condition also needs destination-provenance repair.
10. The rarity/position control cannot simply be dropped because it is currently uncited.
11. The LCA-task condensation must retain the standard-LM versus initial-LCA supervision distinction.
12. Reverse-bridge language must not imply candidate-fiber isolation.
13. The map has six float KEEPs, not five, and reuses the identifier R-4 for two different issues.
