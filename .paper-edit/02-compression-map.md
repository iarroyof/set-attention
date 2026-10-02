All verification checks complete: (1) zero `\ref` sites for the three subsection labels I propose merging away (`sec:results-all-fine-control`, `sec:results-blur-capacity`, `sec:results-lca-task`); (2) `fig:set-dictionary-architecture` has no `\ref` anywhere; (3) the moving floats' ref sites are enumerated (273/622/1356 for `fig:benchmark-lm-paths`; 1051 for `tab:mrp2-ar-hits-global-bridge`; 1120 for `fig:lca-blur-frontier`; 1166 for `fig:lca-topk-bandwidth`); (4) none of the §3.2 equation labels I propose inlining/merging is `\eqref`'d anywhere (`eq:main-router-score`/`eq:main-routed-head` are referenced at 407–408 and keep their displays); (5) the NeurIPS checklist references only appendix labels — main-text section renumbering is checklist-safe. The `.paper-edit/` ledger and baseline are confirmed in place. Here is the deliverable.

---

# 02 — Compression Map

**Scope:** active main text only, source lines 61–1891 of the frozen source (SHA-256 `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`). The three `\iffalse` blocks (1398–1766, 3398–3555, 3704–3761) are untouched by every action below; no action reactivates inactive provenance. Claim/nonclaim IDs refer to `01-claim-ledger.md`. Vocabulary follows `tab:results-glossary` only. Savings use the baseline calibration (~87 source lines/page for prose; figure* ≈ 0.30–0.40 pp; single-column figure ≈ 0.20–0.30 pp; compact table ≈ 0.15–0.35 pp). All condensation actions are prose-only: no claim, number, qualifier, or math content changes; per-sentence tightening inside retained units is for the editor phase, verified by the compile loop.

**Two global merge decisions used throughout:** (a) section mergers — old §4.2 and §4.3 become paragraphs of §4.1; old §4.5 splits between new §4.3 (MQAR content) and new §4.5 (claim-boundary sentence); old §4.7 becomes the opening paragraph of new §4.4; §6.1–6.3 collapse to one block. The retired labels `sec:results-all-fine-control`, `sec:results-blur-capacity`, `sec:results-lca-task` have **zero** `\ref` sites (verified); `sec:results-claim-boundary` (ref'd at line 1314) travels with its moved paragraph; `sec:results-lca-frontier` (ref'd at 1396, 1888–1889) stays on the merged LCA section. (b) The checklist (`neurips_checklist.tex`) references only appendix labels, so main-text renumbering is safe.

## 1. Proposed main-text structure (skeleton)

- **Abstract** (condensed, ~18 lines)
- **1 Introduction** (4 paragraphs; organization paragraph deleted; ~26 lines)
- **2 Related Work** (one compact paragraph block, ~14 lines; differentiation stated once, cross-referencing §3.1 per the PROOFREAD comment at 178–185)
- **3 Model Overview**
  - 3.1 Background and Evaluation Tasks (~20 lines; vocabulary terms kept inline: candidate fiber, routing bandwidth, score mode, blur allocation b$q$, Pareto-better/matched-quality tradeoff; pointer to `tab:results-glossary`)
  - 3.2 Executed Causal Set-Dictionary Model (all model equations kept except the deleted roadmap display; prose gutted to definitional minimum; `fig:set-dictionary-architecture` retained)
  - 3.3 Structural Theory (four theorem statements kept verbatim; in-words glosses cut to their claim-carrying sentences)
- **4 Results**
  - 4.1 Registered WikiText-2 Matrix and the Blur Frontier (`sec:results-sd-grid-final`; absorbs the protocol paragraph, old 4.2 all-fine control, old 4.3 blur sweep; keeps `fig:sd-blur-path-frontier` + `tab:sd-grid-final-matrix`)
  - 4.2 Fine and Coarse Group Diagnostics (old 4.4, `sec:results-group-diagnostics`; prose carries all diagnostic numbers since its anchors are appendix floats)
  - 4.3 Mechanism Probes: MQAR and Natural Repeated-Bigram AR (old 4.5's MQAR paragraphs + old 4.6, `sec:results-natural-ar` + relocated `sec:results-claim-boundary` label; keeps `tab:mrp2-ar-hits`; bridge table moves to appendix with its numbers retained in prose)
  - 4.4 The LCA Diagnostic: Task, Memory Frontier, and the L=4096 Measurement Correction (old 4.7+4.8, `sec:results-lca-frontier`; keeps `tab:lca-frontier` + `fig:lca-l4096-trajectories`)
  - 4.5 Updated Claim Boundary and the WikiText-2 Reverse Bridge (old 4.9, `sec:results-lca-claim-boundary`, plus the one-sentence frontier claim boundary from old 4.5 as its preamble)
- **5 Conclusion** (single paragraph)
- **6 Future Work** (single block, three items: routing memory; MRP-5 registered transfer protocol; aggregation operator + fixed-VRAM protocol — with the duplicated sum-vs-normalized-average sentences deleted, pointing back to §4.5)

## 2. Unit-level map

### Abstract (lines 82–117)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Abstract block 1 (82–90): model + quadratic-family scope | CONDENSE | — | C-01, C-02, NC-01 | 0.05 (36→~30 across all three units; subtotal split for readability) |
| Abstract block 2 (92–105): WikiText-2 frontier, censoring, LCA parity | CONDENSE (drop head-split parentheticals — they live in §3.2/§4; keep four islands, censored-vs-feasible wording, "endpoint parity … token retains the higher best-of-trajectory") | — | C-03, C-04, C-05, NC-04, NC-18; **N-F3 applies** | incl. above |
| Abstract block 3 (106–116): AR null, theory, task separation | CONDENSE | — | C-06, C-07, C-08, NC-09, NC-14 | incl. above |
| **Abstract subtotal** | | 36→~18 lines | | **≈ 0.21** |

### 1 Introduction (lines 119–175)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| ¶1 (121–130): question framing, quadratic nonclaim | CONDENSE | — | C-09, NC-01 | 0.05 |
| ¶2 (132–141): two resolutions, thin anchor, b0≠token, b100, interior rows | CONDENSE (keep b0-not-token-attention and thin-`anchor_span` clauses verbatim-strength) | — | C-10, NC-02, NC-28 | 0.06 |
| ¶3 (143–154): main empirical result + censoring + not-dominance | CONDENSE (keep four islands, CI caution, L4096/B4 censoring, short-island caveat) | — | C-11, C-12, NC-03, NC-04, NC-05; **N-F3 applies** | 0.05 |
| ¶4 (156–168): theory + three theory nonclaims + MQAR null + AR null | CONDENSE (all three nonclaims and both nulls survive at full strength) | — | C-13, C-14, C-15, NC-14, NC-08, NC-09 | 0.07 |
| ¶5 (170–175): organization | DELETE | — | none (roadmap only; refs to `sec:model-overview`/`sec:results` exist elsewhere) | 0.07 |
| **§1 subtotal** | | 57→~26 lines | | **≈ 0.30** |

### 2 Related Work (lines 177–221)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| PROOFREAD comment (178–185) | KEEP (comment; no render) | — | — | 0 |
| ¶1 (186–191): token-pair sparsity/routing | CONDENSE → 2 sentences | merges differentiation with ¶2 | C-16 | 0.05 |
| ¶2 (193–204): five set/latent works + differences | CONDENSE → 3 sentences; state differentiation once and point to §3.1 for the detailed contrast (implements PROOFREAD 178–185) | §3.1 ¶1 | C-17 | 0.10 |
| ¶3 (206–211): recurrence/external memory | CONDENSE → 2 sentences (keep "not a recurrent or external-memory model" and "inside one exact-dense forward pass") | — | C-18 | 0.05 |
| ¶4 (213–220): dense-branch focus, legacy provenance | CONDENSE → 2 sentences (keep "historical provenance, not active evidence") | — | C-19 | 0.06 |
| **§2 subtotal** | | 37 active→~14 lines | | **≈ 0.26** |

### 3.1 Background and Evaluation Tasks (lines 231–291)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| ¶1 (234–262): inherited concepts, specialization, three-term vocabulary, blur b$q$, metrics, Pareto rule | CONDENSE → ~13 lines. Must keep inline: candidate fiber / routing bandwidth / score mode as three distinct controls (guardrail 7); b0/b100 are set-model endpoints (NC-02); PPL/peak-VRAM definitions; Pareto-better vs matched-quality tradeoff rule | pointer to `tab:results-glossary` (appendix, unchanged) | C-20, C-21, C-22, C-23, NC-02 | 0.18 |
| ¶2 (264–277): four tasks, MQAR-vs-LCA contrast, figure pointer | CONDENSE → ~7 lines; **absorbs the moved figure caption's load-bearing clause** "local refers to token-to-atom readback, not to the globally causal set stacks" (NC-29) | receives NC-29 clause from `fig:benchmark-lm-paths` caption | C-24, C-25, NC-10, NC-29 | 0.08 |
| `fig:benchmark-lm-paths` (279–290) | **MOVE** | App E.1 ("Full Benchmark Task Diagrams", `app:conference-additional-results`, lines 3785–3837), joining its three sibling task diagrams. Ref sites 273/622/1356 become prose pointers; the "local = readback" clause is retained in main text per row above | C-24, C-25, NC-29 | 0.28 (float footprint) |
| **§3.1 subtotal** | | prose 53→~20 lines + float out | | **≈ 0.54** |

### 3.2 Executed Causal Set-Dictionary Model (lines 292–471)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Config ¶ (295–302): code path, registered fiber, LCA `all_past` | CONDENSE → ~5 lines (keep "candidate-fiber choice is a routing-recipe control, not a change to the modules") | — | C-26, NC-11 | 0.04 |
| Roadmap display (303–313) | DELETE (unreferenced; the pipeline is restated exactly by `eq:full-pipeline` in App A and by the section's own equation sequence) | — | none (C-27 unaffected — every element is defined by the kept equations) | 0.13 |
| Group set/topology ¶ (314–323) | CONDENSE → ~4 lines | — | C-27 | 0.06 |
| Token-state ¶ + `eq:main-token-state` (325–332) | CONDENSE → inline the equation into one sentence ("h_t^(0)=e(x_t)+p_t"; token-MLP-disabled fact kept). Label unreferenced — safe | — | C-27, C-94(echo) | 0.05 |
| Bank ¶ + `eq:main-bank`,`eq:main-bank-set` (333–348) | CONDENSE: merge the two displays into one; prose → 3 lines. Labels unreferenced — safe | — | C-27 | 0.07 |
| Fiber ¶ + `eq:main-strict-past-candidates` (349–357) | CONDENSE → ~5 lines (keep the display; `all_past` inline; keep "not part of the registered WikiText-2 matrix") | — | C-27, NC-11 | 0.03 |
| Pooling ¶ + `eq:main-pooling` (359–374) | CONDENSE → ~6 lines (keep display; soft-trimmed Boltzmann named in one clause; pointer to App A `sec:pooling-operator` for the gate/quantile detail) | detail → App A (already there; C-96) | C-27 | 0.10 |
| Set-stack ¶ + `eq:main-set-score`,`eq:main-set-dense` (375–393) | CONDENSE → ~7 lines (keep score display; inline `SetDense=softmax(A)V`; keep provenance clause "sparse, landmark … archived provenance, not active evidence") | — | C-27, C-19 | 0.12 |
| Router ¶ + `eq:main-router-score`,`eq:main-routing-probs` (395–419) | CONDENSE → ~10 lines. Keep both displays (referenced at 407–408); keep the pre-stack-key/post-stack-value fact (C-28, load-bearing for Thm 1) and empty-fiber-zero-route clause (NC-27) | — | C-27, C-28, NC-27 | 0.10 |
| Routed/span ¶ + `eq:main-routed-head`,`eq:set-dictionary-span` (420–435) | CONDENSE: merge into one display; keep W_o identity-when-D_set=D clause | — | C-27 | 0.07 |
| Readout ¶ + `eq:main-anchor-span` (437–450) | CONDENSE → ~7 lines. Keep display; keep no-contextual-token-tower sentence (C-29, Thm-1 precondition), CE-only loss, span-ablation hook | — | C-29 | 0.05 |
| `fig:set-dictionary-architecture` (452–464) | KEEP (sole architecture visual; zero `\ref` sites — no ref maintenance). **Uncertain KEEP vs MOVE — see §6 R-1; MOVE variant (→ App A `sec:model-objects`) priced at +0.38 pp** | — | C-01, C-27, C-29 | 0 |
| Blur-fraction ¶ (466–469) | CONDENSE → ~3 lines (blur = coarse-head fraction; 0/2/4/6/8 of H=8; pointer to `sec:mrp6-code-correspondence`) | — | C-30 | 0.02 |
| **§3.2 subtotal** | | ~172→~95 lines | | **≈ 0.84** |

### 3.3 Structural Theory (lines 473–594)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Scope ¶ (476–495) | CONDENSE → ~8 lines: four results + proofs in App B + the four-way nonclaim ("no PPL win, token-attention equivalence, subquadratic complexity, or intrinsic out-of-memory theorem") verbatim-strength | supporting-statement walkthrough → App B (already there) | C-39, NC-14 | 0.14 |
| `thm:main-contextual-path-factorization` (497–505) | KEEP (statement + kernel caveat) | proof stays App B (`thm:contextual-path-factorization`) | C-31 | 0 |
| Gloss (507–513): in-words + ablation license | CONDENSE → ~2 lines (keep "zeroing one group's route removes exactly that group's share of the contextual path and nothing else") | — | C-32, NC-06 | 0.06 |
| `thm:main-multigroup-routing-capacity` (515–524) | KEEP | proof stays App B | C-33 | 0 |
| Gloss (526–533): block-diagonal + 2/4 ceilings + cannot distinguish b25/b50/b75 | CONDENSE → ~3 lines (ceiling numbers kept) | — | C-34 | 0.05 |
| `thm:main-exact-dense-memory-coefficient` (535–562) | KEEP (both count equations + both coefficient equations + "counts named score tensors, not total peak VRAM" + local-gather linear clause) | proof stays App B | C-35, NC-15, NC-01 | 0 |
| Gloss (564–579): slope intuition + 0.015 fit + bank-step asymmetry 2.4–2.6 | CONDENSE → ~4 lines (keep "within 0.015 for every row" and the 2.4–2.6 ratio with its L≥1024 scope; tables stay appendix, refs retained) | — | C-36, C-50(echo), NC-15 | 0.12 |
| `thm:main-conditional-interior-allocation` (581–584) | KEEP (incl. "premises are conditional and must be established empirically") | proof stays App B | C-37 | 0 |
| Gloss (586–594): premise status 8/10, b25 minimizer, fails L1024/B4, theorem does not pick the winner | CONDENSE → ~3 lines (all four facts kept) | — | C-38 | 0.06 |
| **§3.3 subtotal** | | 122→~70 lines (4 theorem envs dominate the residual) | | **≈ 0.43–0.55** (call it 0.49) |

### 4 Results — protocol paragraph (598–613)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Protocol ¶ (598–613) | CONDENSE → ~8 lines and MERGE into §4.1's opening. Keep once: D=384, d_ff=1536, six layers, eight heads, ten epochs, lr 1e-4, token MLP/trained anchor disabled, local candidate fiber, `anchor_span`; head splits b0–b100; seeds 0–4 / AR seeds 0,1,2; "no LCA row is pooled with a WikiText-2 matrix row" verbatim-strength (NC-11) | new §4.1 | C-40, C-41(part), NC-11 | 0.09 |

### 4.1 Exact-Dense Multiresolution Set-Dictionary Frontier (615–722)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Registration/censoring ¶ (618–633) | CONDENSE → ~10 lines. Keep: seeds 0–4 + strict endpoint scanner + no limited-data/smoke rows; local panel (endpoint-window fiber ≤2 candidates, candidate gathering, nonbinding top-k=16) and "tests blur allocation under local token-to-atom readback, not sparse selection from a large all-past candidate pool"; native-batch islands separated (batch changes optimization + feasibility boundary); **the censored-cell definition** ("censored feasibility observations rather than assigned bad perplexities") — contract-required | — | C-41, NC-04, NC-29 | 0.07 |
| `fig:sd-blur-path-frontier` (635–649) | KEEP; caption CONDENSE 13→~6 lines (keep: gray path order, token control line, five-seed 95% t-intervals, "censored rows are absent rather than imputed"). **MOVE variant priced in §6 R-2 (+0.35 pp)** | — | C-42, C-43, C-44 | 0.08 |
| `tab:sd-grid-final-matrix` (652, `\input`) | KEEP — the registered matrix, primary evidence; **not moved** (per requirement: no main-text number relocation needed). Caption inside the table file already carries the guards and the censoring note | — | C-03, C-04, C-42, C-44, C-47, C-50 | 0 |
| Pattern 1 ¶ (654–675) | CONDENSE → ~12 lines. Keep: 9-of-10 + L1024/B4 exception; 8-of-10 with the two token-best islands named (L512/B16, L1024/B4); one numeric example pair (L2048/B4 or L4096/B3, PPL+MiB); **the paired-test caveat verbatim-strength** ("excludes zero in favor of b25 on only four of the ten token-comparable islands and in favor of token on one"); "mean quality–memory frontier result, not a theorem or a settled universal superiority claim" | ref to `tab:paired-b25-token` (appendix) retained | C-42, NC-03, NC-05; **N-F3 applies — do not upgrade to significance** | 0.11 |
| Pattern 2 ¶ (677–686) | CONDENSE → ~5 lines (memory↓/PPL↑ with blur; b100 hundreds of PPL worse in every island; dense-backend coefficient story, no new asymptotic class) | — | C-43, NC-01 | 0.06 |
| Pattern 3 ¶ (688–696) | CONDENSE → ~6 lines (token/b0/b25 no endpoint-valid rows; b50 893.2±39.3, 41387 MiB; **"not a direct token-vs-b50 PPL win"**; feasibility-boundary reading) — this is the load-bearing copy; old 4.3's restatement merges here | absorbs C-51 | C-44, NC-04 | 0.03 |
| Pattern 4 ¶ (698–708) | MERGE → Pattern 1 ¶ as 2–3 lines (b25 also wins L512/B3, L1024/B3, L512/B4; batch and context are not interchangeable memory controls; the scoped claim sentence) | Pattern 1 ¶ | C-45, NC-03 | 0.09 |
| Figure-roles ¶ (710–721) | DELETE (12 lines). Meta-justification of figure overlap; three of its four referent figures are appendix floats and the fourth's role is self-evident from its caption. Removes only self-referential commentary | — | C-46 (meta-nonclaim; no experimental content). **Author approval required** | 0.14 |
| **§4.1 subtotal** | | 107→~55 lines | | **≈ 0.58** |

### 4.2 All-Fine Control Is Not the Optimum (723–764) — merges into §4.1

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| ¶1 (726–745): b0 control, b25<b0 pattern, island numbers, two exceptions | MERGE → §4.1 after Pattern 1, ~6 lines. Keep: b0 is the high-resolution control, not token attention (NC-02); b25 better than b0 in PPL at most completed islands and cheaper from L=2048 upward (one example pair; the seven-island enumeration condenses); both exceptions named (L512/B16, L1024/B4); "not … becoming token-like … multiresolution allocation" conclusion | new §4.1 | C-47, NC-02 | 0.22 |
| ¶2 (747–763): reviewer-interpretation + Pareto fronts + premise distinction | MERGE → same paragraph, ~4 lines. Keep: b0 Pareto-dominated in every island; token on the front only at L512/B16 and L1024/B4 (F8); the token-vs-set vs set-only-allocation-premise distinction (premise holds at L512/B16, fails at L1024/B4) | new §4.1; refs to `tab:pareto-fronts`/`tab:allocation-premise` (appendix) retained | C-48, C-38(echo) | 0.15 |
| **§4.2 subtotal** | | 42→~10 lines | | **≈ 0.37** |

### 4.3 Blur Sweep and Capacity Boundary (765–798) — merges into §4.1

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| ¶1 (768–787): sweep + coefficient fit | MERGE → §4.1 after Pattern 2, ~6 lines. Keep: quality not monotone in blur; b50 the memory-saving compromise; **the measured-vs-predicted quadratic coefficients 1.01/0.82/0.64/0.45/0.25 vs 1/0.81/0.63/0.44/0.25 and "the whole blur path differs from token attention in the quadratic term alone"** (F4 — table `tab:vram-quadratic-law` stays appendix) | new §4.1 | C-49, C-50 | 0.17 |
| ¶2 (789–797): L4096/B4 restatement | MERGE → deleted as duplicate; one cross-reference clause in Pattern 3 (F-vi; C-51's content is identical to C-44) | Pattern 3 ¶ | C-51 (fully represented by C-44) | 0.11 |
| **§4.3 subtotal** | | 33→~6 lines | | **≈ 0.28** |

### 4.4 Fine and Coarse Group Diagnostics (799–897) — becomes new §4.2

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Routing-diagnostics ¶ (802–841) | CONDENSE → ~18 lines. Keep every number (F2, all anchors appendix): three diagnostic definitions (one line); fine sharper/more local (sub-token-to-one-token range) vs coarse broader (≈3 tokens, higher entropy, lower top-1); two-candidate reduction; **mass ranges 0.63–0.69 (b0) vs 0.83–0.88 (mixed) fine, 0.50–0.51 within 0.01 of uniform (b25 coarse), 53/53 cells**; refs to `fig:sd-group-routing-diagnostics`, `prop:two-candidate-identities`, `tab:two-candidate-routing` retained | — | C-52, C-53, NC-23 | 0.26 |
| Route-removal ¶ (844–860) | CONDENSE → ~11 lines. Keep: ΔNLL definition; **b25 fine-removal 2.9–3.2 nats vs coarse ≈0 with CIs containing zero; monotone fall ≈4.0 (b0) → 1.0–1.3 (b75); coarse rising**; complementarity interpretation + "not replacing the fine path"; ref to `tab:route-removal-nats` | — | C-54, NC-06, NC-23 | 0.06 |
| Mechanism-allocation ¶ (861–878) | CONDENSE → ~5 lines (token-relative axes; fixed-batch split rationale one clause; fine curves fall / coarse curves small then rise near b100; **"the memory gain is therefore not obtained by making the coarse stream the dominant predictive carrier"**) | ref to `fig:sd-mechanism-allocation` (appendix) retained | C-55, NC-06 | 0.15 |
| Rarity/position ¶ + PROOFREAD comment (881–896) | CONDENSE → ~4 lines; keep the negative-control claim (rare-token losses much larger than frequent-token losses in every row; early/late halves close within a bucket; b25 frontier not a trivial slice artifact). **PROOFREAD 881–886 unresolved by this map: claim currently uncited — needs an audit/table pointer or author decision to drop (see §6 R-4)**. The MQAR/AR forward-pointer sentence (891–896) is dropped here because the merged §4.3 immediately follows (F-9/F-10) | pointer content merges into new §4.3 opening | C-56, NC-22, C-57 (pointer only) | 0.12 |
| **§4.4 subtotal** | | 99→~38 lines | | **≈ 0.59** |

### 4.5 Claim Boundary and Next Mechanism Tests (898–928) — split-merge

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Frontier claim boundary (901–907, first two sentences) | MERGE → new §4.5 preamble, ~3 lines (frontier claim + the four-stronger-claims sentence; the five-member list itself lives in §4.5(iv), kept there) | new §4.5 (old 4.9) | C-58, NC-01, NC-02, NC-03, NC-07 | 0.05 |
| MQAR paragraphs (907–919, 921–927) | MERGE → opening of new §4.3 (mechanism probes), ~10 lines. Keep all gate numbers (F3): **18 primary rows, every row near chance including token, b25 mean query accuracy 0.000247 vs prespecified 0.90 gate; gate's role (license for recall-specialization interpretation of group ablations), not a SOTA bar; one synthetic context length (L=2048, batch 4) so no context-length ordering claim; b25 best set row by loss, less peak VRAM than token and b0**; ref to `tab:mqar-prototype-comparison` (appendix) retained; `sec:results-claim-boundary` label travels with this paragraph | new §4.3 | C-59, C-60, NC-08, NC-26 | 0.16 |
| **§4.5 subtotal** | | 30→~13 lines | | **≈ 0.21** |

### 4.6 Natural Repeated-Bigram Associative Recall (929–1083) — becomes new §4.3 (with MQAR above)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| AR-target definition ¶ (932–938) | CONDENSE → ~3 lines (keep the proxy caveat: "not a claim that every marked target requires long-range retrieval") | — | C-61, NC-09 | 0.05 |
| Protocol ¶ (940–953) | CONDENSE → ~3 lines (full WikiText-2, L=2048, B=4, seeds 0,1,2, local-candidate-fiber recipe, final checkpoints of token/b0/b25/b100; 48,546/638,976 = 7.6% AR targets; inferential vs descriptive bins one clause; evaluator partitions NLL after logits) | checkpoint-path figure stays appendix (`fig:benchmark-natural-ar-paths`) | C-62 | 0.10 |
| `tab:mrp2-ar-hits` (955–973) | KEEP (0.20–0.22 pp) — the sole main-text AR exhibit; caption already carries recipe/seeds/statistics convention | — | C-63 | 0 |
| Local-recipe result ¶ (975–985) | CONDENSE → ~6 lines. Keep: token lowest AR NLL on every seed; b25≈b0 on AR, b100 clearly worse; b25 lowest non-AR/all-target; **the exact decomposition w=0.076, Δ_all=−0.0155 = +0.0104 (AR) − 0.0259 (non-AR)**; refs to `rem:ar-decomposition`/`tab:ar-decomposition` (appendix) retained | — | C-63, NC-16 | 0.06 |
| Mechanism-gate ¶ (987–1005) | CONDENSE → ~8 lines. Keep the gate definition and **all three bootstrap outcomes: b25−b0 AR −0.0054 [−0.0219, 0.0101] crosses zero; DiD +0.0230 [0.0077, 0.0375]; vs b100 AR −0.2937 [−0.3127, −0.2749] but DiD +0.0944 [0.0766, 0.1118]; "the registered mechanism gate fails … null for b25 associative-recall specialization"** | — | C-64 | 0.11 |
| Group-ablation ¶ (1007–1015) | CONDENSE → ~3 lines (+3.53 vs +0.33 AR; +2.91 vs +0.17 non-AR; dependence not AR-specific) | — | C-65, NC-06 | 0.07 |
| Bridge protocol ¶ (1019–1027) | CONDENSE → ~3 lines (same island, ten epochs, seeds 0,1,2, dropout disabled; set rows `all_past` + dense scoring + full routing; 12 rows one host; **not pooled** with `tab:mrp2-ar-hits`) | — | C-66, NC-11 | 0.07 |
| `tab:mrp2-ar-hits-global-bridge` (1028–1049) | **MOVE** → App C.1 (`app:current-model-evidence-tables`). **Retained-numbers condition (must land in the bridge-result prose): the three paired AR differences vs token, b0 +0.174 [0.155, 0.192], b25 +0.146 [0.124, 0.168], b75 +0.233 [0.213, 0.254], all intervals excluding zero** — currently only in the table's last column | App C.1 | C-67 | 0.25 (float footprint) |
| Bridge-result ¶ (1051–1061) | CONDENSE → ~6 lines, absorbing the retained paired differences (above). Keep the DiD values (+0.0069 [−0.0096, 0.0241] b0; −0.0039 [−0.0228, 0.0152] b25; +0.0178 [0.0001, 0.0356] b75), "uniformly worse across the partition" (b0/b25), "at most a small additional AR-target penalty" (b75), and both caveats (rules out hidden set-specific AR advantage; does not prove targets required retrieval or identify the internal algorithm) | — | C-67, NC-09 | 0.06 |
| Cross-recipe ¶ (1063–1072) | CONDENSE → ~5 lines (+0.0718 [0.0457, 0.0977] / +0.0495 [0.0203, 0.0775]; **the four-way confound → the causal object is the complete routing recipe, not the candidate fiber alone**; DiD −0.1708 [−0.1949, −0.1477]; consistent-with, not shown-by, the WikiText-2 reverse bridge; not evidence global readback improves AR targets) | — | C-68, NC-19 | 0.06 |
| Whole-group ablation + verdict ¶ (1074–1082) | CONDENSE → ~5 lines (b25: +3.85 fine vs +0.38 coarse; b75: +3.42 coarse vs +0.60 fine; allocation dependence not a per-head effect or dedicated retrieval circuit; **recipe-robust null** verdict; LCA-success-plus-null ⇒ global aggregation ≠ associative-recall specialization) | — | C-69, NC-06, NC-10 | 0.06 |
| **§4.6 subtotal** | | prose 120→~50 lines + one table out | | **≈ 0.99** |

### 4.7 From Perplexity to Global Aggregation (1084–1110) — merges into new §4.4

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Motivation (1087–1100) | MERGE → new §4.4 opening, ~4 lines (every matrix set row ran the same local-candidate-fiber recipe; perplexity is dominated by local context so a global-aggregation failure would be invisible; MQAR null; natural-AR local — hence no whole-context retention evidence) | new §4.4 | C-70 | 0.10 |
| LCA task definition (1100–1109) | MERGE → same opening paragraph, ~5 lines (L∈{1024,2048,4096}; marker tokens; bucketed count, binary bucket, chance 0.5; deterministic from seed; shared data/supervision/architecture/update budget; 20,000 examples; complements WikiText-2, no natural-language conclusions) | new §4.4 | C-71, NC-25, NC-11 | 0.11 |
| **§4.7 subtotal** | | 27→~9 lines | | **≈ 0.21** |

### 4.8 The Memory Frontier on Long-Context Aggregation (1111–1309) — core of new §4.4

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| b75-selection ¶ (1114–1124) | CONDENSE → ~8 lines (global-candidate-fiber recipe + prefix supervision; b75 choice is itself a result: L=1024 sweep, non-monotone, **b75 0.9233±0.0157 above b50≈b25 0.8956–0.8974 above b100**; coarse atoms shrink the O(L²) score tensor and pool wider spans; **the b25→b75 inversion vs the WikiText-2 matrix — resolution and compression trade differently across task classes**) | figure ref becomes appendix ref | C-72, NC-12 | 0.03 |
| `tab:lca-frontier` (1126, `\input`) | KEEP — headline LCA evidence (H3/H4); caption already carries recipe, seeds, budgets, host note | — | C-73, C-74, C-77, C-79 | 0 |
| Pattern 1 ¶ (1128–1140) | CONDENSE → ~8 lines. Keep: **−12.5%/−21.1%/−26.2% growth**; coefficient-made-concrete sentence; 33746 MiB exceeds 24 GB vs b75 nearly fitting (keep the prose number **24910** as printed — **N-F1: table carries 24916; do not silently reconcile; flag to author**); admission-run measurement clause (30-update peak-memory run); 48 GB host; matches the censored L4096/B4 boundary | — | C-73, C-78(part); **N-F1** | 0.06 |
| Pattern 2 ¶ (1142–1160) | CONDENSE → ~10 lines. Keep: L=1024 pair (0.9233±0.0157 vs 0.9443±0.0317, within seed variation); L=2048 budget confound (0.8158→0.9353 at 4000 updates; 0.9078±0.0368 vs 0.9438 saturated); **matched-quality tradeoff, not an axis-wise Pareto win** (glossary rule); seed sd 0.037 vs 0.007; host-variance caveat (two hosts, cross-host ≈0.06, same-host bitwise); token L-insensitivity (0.9443/0.9438/0.9407) | — | C-74, NC-24 | 0.10 |
| Pattern 3 ¶ (1162–1172) | CONDENSE → ~6 lines. Keep: bandwidth sweep monotone in quality, no plateau; **peak VRAM flat 2347–2408 MiB because dense score mode materializes [B,H,T,M] regardless of k — top-k sparsity is not a memory lever**; 0.8099 vs 0.9353 genuine bandwidth loss; "sparsity would have to move into scoring itself … we do not claim it does"; refs to appendix `tab:lca-topk-bandwidth` + moved figure | — | C-75, NC-13 | 0.06 |
| L=4096 correction ¶ (1175–1236) | CONDENSE → ~18 lines. Keep all load-bearing numbers: endpoint-only artifact (0.8382 vs 0.9407; 0.7570 extension, val loss 0.348→0.896 with train loss falling); **oscillation amplitude ≈0.15 (b75 0.61–0.93; token 0.825–0.971), above binomial noise of the 2048-example validation set → any single endpoint is a phase sample, not a trend**; bitwise check 0.838196 + loader re-shuffle divergence; three-seed one-host pairs (**b75 0.9222±0.0085 best / 0.9077±0.0191 endpoint vs token 0.9702±0.0010 / 0.9344±0.0276; gap ≈0.05 best-of-trajectory, ≈0.03 endpoint, at −26.2%**; best losses in the 6000–8000 region, no monotone degradation); token best near-seed-deterministic vs set 0.916–0.932; caveats compressed to one sentence each (wider gap under the reliable estimator; oscillation measured but not derived — +0.74 class-conditional tracking, −0.6 to −0.9 train-loss correlation, cosine-lr control negative, seed-swap control, **dropout amplifies: 0.735→0.819 minimum, 0.880→0.941 best — N-F2: keep these numbers as printed, do not substitute the 0.936±0.007 three-seed value**; ≈25% dropout memory cost; second-epoch data-order sensitivity); **"we do not claim quality parity for those dropout rows — a quality–memory tradeoff with the widest uncertainty of the three islands"**; wall-clock cost as one clause (~7×, launcher timestamps, not framework timers; detail lives in App C.6) | wall-clock detail already duplicated in App C.6 (C-133); NC-21/NC-30 carried in one clause | C-76, C-77, C-78, NC-17, NC-21, NC-24, NC-30; **N-F2** | 0.50 |
| Dropout-free ¶ (1238–1263) | CONDENSE → ~14 lines. Keep **every** qualifier (ledger C-79): **0.9448±0.0029 vs 0.9461±0.0315 endpoint parity at −13.7% (17925 vs 20766 MiB)**; endpoint-variance collapse ±0.003 vs ±0.019, every set seed ends at its own best; token still oscillates (0.9114 trough of 0.9636); **token retains higher best-of-trajectory 0.9680±0.0046 vs 0.9448, requiring checkpoint selection**; the honest-summary sentence; dropout-buffer decomposition (−38.5% token vs −28.1% set; structural edge −7.5% at L=2048 → −13.7% at L=4096); budget-not-model binding constraint | — | C-79, NC-18 | 0.14 |
| `fig:lca-l4096-trajectories` (1265–1279) | KEEP (0.25 pp); caption CONDENSE 12→~6 lines (keep amplitude, endpoint-variance ±0.003/±0.032 pair, best-of-trajectory retention). **MOVE variant priced in §6 R-3 (+0.25 pp)** | — | C-76, C-77, C-79 | 0.07 |
| `fig:lca-blur-frontier` (1281–1293) | **MOVE** → App E (LCA region, beside `sec:results-lca-calibration`). All of its numbers already live in the b75-selection prose (C-72). Ref site 1120 becomes an appendix pointer; appendix ref 3645 unaffected | App E | C-72 | 0.30 (float footprint) |
| `fig:lca-topk-bandwidth` (1295–1308) | **MOVE** → App E beside `tab:lca-topk-bandwidth` (line 4153). Its two-panel content (monotone quality, flat 2347–2408 MiB) is fully in the Pattern-3 prose (C-75). Ref site 1166 becomes an appendix pointer; appendix ref 3646 unaffected | App E | C-75 | 0.30 (float footprint) |
| **§4.8 subtotal** | | prose 137→~64 lines + 2 floats out | | **≈ 1.26** |

### 4.9 Updated Claim Boundary (1310–1397) — becomes new §4.5

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| Items (i)–(iv) ¶ (1313–1335) | CONDENSE → ~16 lines. (i) keep both growth series (−12.5→−21.1→−26.2 with dropout; −7.5→−13.7 dropout-free) and "exactly where dense token attention becomes hardware-excluded"; (ii) keep the three-controls sentence verbatim-strength (reachability, supervision density, routing bandwidth are distinct controls; the set path aggregates only after they are opened) — **its numeric support stays in App E.8 (`sec:results-lca-calibration`); see §6 R-5 (F9)**; (iii) keep endpoint-parity + tenfold-variance + −13.7% + token best-of-trajectory higher, citing §4.4 for the full qualifier stack (F-iii: numbers quoted once there); (iv) keep all five nonclaim members verbatim-strength | absorbs old 4.5's preamble sentence | C-80, C-58, NC-01, NC-03, NC-13 | 0.10 |
| Sufficiency + counting ¶ (1337–1348) | CONDENSE → ~8 lines. Keep: sufficiency sentence (C-81); the AR-bridge-survives sentence with its circuit-absence caveat (C-82); **the sum-vs-normalized-average diagnosis + P3 oracle 0.985 + "a motivated aggregation-operator test, not a predicted repair" + hybrid-branch-new-architecture-separate-accounting (C-83) — this is now the unique main-text copy (F-ii)** | duplicate sentences in §6 deleted | C-81, C-82, C-83 | 0.08 |
| Reverse-bridge ¶ (1350–1396) | CONDENSE → ~26 lines. Keep **all** evidence numbers (F7, no float exists): L512/B16 b25 861.6±24.2→1070.9±39.2 (+24%), b75 972.4±27.7→1155.5±70.7 (+19%); L3584/B3 b25 893.5±26.8→1125.7±46.0 (+26%), b75 1006.4±26.9→1120.5±28.7 (+11%); token ≈ unchanged (990.6±15.0, +4.8%); train-PPL co-degradation (not overfitting); dropout-restoration control (1125.0±42.5, +31% peak memory → dropout quality-neutral for the set row on WikiText-2); fiber-isolation control (top-k=16 with `all_past`: 1209.3±86.7 vs full-routing 1205.4±73.4, statistically indistinguishable → full routing not the cause; global candidate exposure degrades quality regardless of bandwidth — the exact opposite of LCA); coupling caveat (`all_past`+`candidate_gather` infeasible ⇒ fiber and dense scoring not isolated from each other); blur-ordering inversion (b25 optimum local; b25≈b75 global); **the boundary sentence (both measurements stand: two routing recipes of the same architecture on two task classes)**; host-variance clause (one clause) | — | C-84, NC-12, NC-19, NC-24 | 0.24 |
| **§4.9 subtotal** | | 88→~50 lines (incl. absorbed preamble) | | **≈ 0.42** |

### 5 Conclusion (1768–1798)

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| ¶1 (1769–1775): WikiText-2 summary | MERGE → single conclusion paragraph (~4 lines) | new §5 ¶ | C-85, NC-01 | 0.05 |
| ¶2 (1777–1785): LCA summary | MERGE → same (~4 lines; keep endpoint parity, −13.7%, token best-of-trajectory higher, top-k sentence) | new §5 ¶ | C-86, NC-13, NC-18 | 0.06 |
| ¶3 (1787–1796): probes + contribution statement | MERGE → same (~4 lines; keep MQAR gate, both AR nulls, no dedicated retrieval circuit, "measured separation … not one universal routing recipe") | new §5 ¶ | C-87, NC-06, NC-08, NC-09 | 0.07 |
| **§5 subtotal** | | 28→~12 lines | | **≈ 0.18** |

### 6 Future Work (1800–1891) — collapses to one block

| unit (lines) | action | target/merge partner | claim IDs touched | est. pages saved |
|---|---|---|---|---|
| §6.1 VRAM-audit ¶ (1805–1818) | CONDENSE → ~6 lines (dense score mode O(LM) despite top-k; candidate-gather [B,H,L,C,d_φ] blowup under `all_past`; **0.68 measured vs 0.44 set-scores-only vs 0.54 with dense-router tensors** (`tab:lca-quadratic-share`, appendix); top-k after dense scoring cannot provide a sparse-memory claim) | new §6 block | C-88, NC-13 | 0.10 |
| §6.1 kernel-direction ¶ (1820–1827) | CONDENSE → ~3 lines (chunked dense scoring / fused kernel, IO-aware lesson; would not change the quadratic exact-dense arithmetic; a subquadratic branch needs a different operator + separate accounting) | new §6 block | C-89, NC-01 | 0.08 |
| §6.1 additive-routing ¶ (1829–1844) | DELETE the duplicated diagnosis sentences (1829–1836) — content fully represented by retained C-83 in new §4.5 (F-ii; including the 0.985 oracle and the new-architecture/separate-accounting clause); KEEP one pointer clause. The literature-alignment sentences (1836–1844) condense to one sentence or move with the pointer | content → new §4.5 (C-83) | C-90 (fully represented by C-83). **Author approval required** | 0.14 |
| §6.2 MRP-5 (1846–1863) | CONDENSE → ~3 lines (registered follow-up; one byte-level tokenizer, exactly four rows per dataset, matched ten-pass budget, bits per byte alongside PPL, within-dataset comparisons only; **"approval-gated and has not been run; no transfer result is reported in this paper"** verbatim-strength) | new §6 block | C-91, NC-20 | 0.17 |
| §6.3 (1865–1890) | DELETE the repeated counting-diagnosis sentences (1876–1883, PROOFREAD 1870–1875 — implemented); KEEP the fixed-peak-VRAM protocol item as ~4 lines (compressed-memory and sliding-window token baselines matched to the same peak memory at longer contexts; extends the LCA frontier, no new task) | diagnosis content → new §4.5 (C-83) | C-92 item 1 (duplicate of C-83); C-92 item 2 kept. **Author approval required for the deletion half** | 0.25 |
| Heading collapse (6.1/6.2/6.3 → one block) | MERGE | — | — | 0.06 |
| **§6 subtotal** | | 87→~17 lines | | **≈ 0.80** |

## 3. Float decisions

| float (line) | action | destination / retained-evidence condition | est. footprint (saved) |
|---|---|---|---|
| `fig:benchmark-lm-paths` (279) | MOVE | → App E.1 with the other three task diagrams. Condition: §3.1 prose retains the four-task contrast (C-24) and the clause "local refers to token-to-atom readback, not the globally causal set stacks" (NC-29); §4.1 keeps its verbal description of the local panel (endpoint-window fiber, ≤2 candidates, candidate gathering, nonbinding top-k=16); §4.9's ref becomes prose ("the global recipe changes candidate eligibility, score materialization, and post-score bandwidth before the same routed-span readout") | 0.28 |
| `fig:set-dictionary-architecture` (452) | KEEP (0.38 footprint) | Sole architecture visual; anchor for C-01/C-27/C-29 presentation. Zero `\ref` sites, so a MOVE is mechanically clean — priced as variant R-1 (+0.38 pp → App A `sec:model-objects`) if the compile loop misses target | 0 (KEEP) |
| `fig:sd-blur-path-frontier` (635) | KEEP (0.35); caption condensed | Visual register of H1/H2 (per-island blur paths, token control line, censored rows absent). MOVE variant R-2 (+0.35 pp → App E beside `fig:sd-operating-regime-map`) is safe only because Patterns 1–4 prose states the shape verbally (interior optimum, b100 low-memory/high-PPL endpoint, b50 first feasible moderate-blur row at L4096/B4, censored rows absent-not-imputed) | 0 (KEEP) |
| `tab:sd-grid-final-matrix` (652) | KEEP (0.35) | **Registered matrix; not moved.** No number relocation needed. Primary evidence for H1/H2 | 0 |
| `tab:mrp2-ar-hits` (955) | KEEP (0.20) | Sole main-text AR exhibit; direct evidence for C-63/C-64. MOVE variant R-4 (+0.20 pp → App C.1) only with a retained prose sentence listing the four rows' AR NLL means (token 5.4940±0.0079, b0 5.6366±0.0582, b25 5.6311±0.0375, b100 5.9248±0.1028) | 0 (KEEP) |
| `tab:mrp2-ar-hits-global-bridge` (1028) | MOVE | → App C.1 (`app:current-model-evidence-tables`). Condition: bridge-result prose absorbs the three paired AR differences vs token (+0.174 [0.155, 0.192] b0; +0.146 [0.124, 0.168] b25; +0.233 [0.213, 0.254] b75; all intervals exclude zero). DiD values and both caveats already in prose | 0.25 |
| `tab:lca-frontier` (1126) | KEEP (0.28) | Headline LCA evidence (H3/H4), incl. the dropout-free rows; not moved | 0 |
| `fig:lca-l4096-trajectories` (1265) | KEEP (0.25); caption condensed | Direct evidence for the endpoint→best-of-trajectory estimator switch (C-76/C-77/C-79). MOVE variant R-3 (+0.25 pp → App E) only with the oscillation amplitude ranges, bitwise check, and endpoint-variance pair retained in prose (they are, in the condensed ¶) | 0 (KEEP) |
| `fig:lca-blur-frontier` (1281) | MOVE | → App E (LCA region beside `sec:results-lca-calibration`). All numbers (0.9233±0.0157; 0.8956–0.8974; non-monotone ordering; −12.5%) already in prose | 0.30 |
| `fig:lca-topk-bandwidth` (1295) | MOVE | → App E beside `tab:lca-topk-bandwidth` (4153). Monotone-no-plateau + flat 2347–2408 MiB + 0.8099-vs-0.9353 all retained in prose | 0.30 |
| **Float savings total** | | | **≈ 1.13 pp** (KEEP column holds 1.81 pp of floats) |

## 4. Savings summary by section + grand total vs required 12.3

| section | prose/lines saved (pp) | floats saved (pp) | subtotal (pp) |
|---|---|---|---|
| Abstract | 0.21 | — | 0.21 |
| 1 Introduction | 0.30 | — | 0.30 |
| 2 Related Work | 0.26 | — | 0.26 |
| 3.1 | 0.26 | 0.28 | 0.54 |
| 3.2 | 0.84 | 0 | 0.84 |
| 3.3 | 0.49 | — | 0.49 |
| 4 protocol ¶ | 0.09 | — | 0.09 |
| 4.1 | 0.58 (incl. caption) | 0 | 0.58 |
| 4.2 (merged) | 0.37 | — | 0.37 |
| 4.3 (merged) | 0.28 | — | 0.28 |
| 4.4 | 0.59 | — | 0.59 |
| 4.5 (split-merged) | 0.21 | — | 0.21 |
| 4.6 | 0.74 | 0.25 | 0.99 |
| 4.7 (merged) | 0.21 | — | 0.21 |
| 4.8 | 0.96 | 0.60 | 1.56 |
| 4.9 | 0.42 | — | 0.42 |
| 5 Conclusion | 0.18 | — | 0.18 |
| 6 Future Work | 0.80 | — | 0.80 |
| Subsection-heading removals (≈5 headings) | — | — | 0.15 |
| **Grand total (recommended map)** | **8.74** | **1.13** | **≈ 9.9–10.6 pp** (point estimate 10.0; ±0.5 calibration slack) |

**Honest gap statement (per task requirement 2):** the recommended map — every KEEP/CONDENSE/MERGE/MOVE/DELETE above — saves **≈ 10.0 ± 0.5 pages**, landing the main text at **≈ 10.4–11.0 pages against the ≤ 8.7 safety target (shortfall ≈ 1.7–2.6 pages vs the required 12.3)**. I do not close this gap with unsafe cuts. The remaining, priced, author-approval options are:

- **R-1** MOVE `fig:set-dictionary-architecture` → App A: +0.38 pp (zero `\ref` sites; equations carry the model; costs the only architecture visual).
- **R-2** MOVE `fig:sd-blur-path-frontier` → App E: +0.35 pp (safe under its retained-prose condition, §3 above; costs the headline frontier visual).
- **R-3** MOVE `fig:lca-l4096-trajectories` → App E: +0.25 pp (safe under its retained-prose condition; costs the estimator-correction visual).
- **R-4** MOVE `tab:mrp2-ar-hits` → App C.1: +0.20 pp (requires the retained four-row AR-NLL sentence; costs the sole AR table).
- **R-5** deeper sentence-level condensation inside retained units (§4.4/new-4.2 → 34 lines, new-4.3 → 47, new-4.4 → 58, new-4.5 → 40, §3.3 glosses to bare minimum, §2 folded into §1 as a closing paragraph): +0.4–0.6 pp, no claim content lost, but beyond paragraph-granularity honesty — to be verified by the compile loop.

R-1 + R-2 + R-3 + R-4 + R-5 ≈ **+1.6–1.8 pp**, bringing the full map to **≈ 11.6–12.4 pages saved (post ≈ 8.6–9.4)** — i.e., the 12.3 target is reached only at the top of this range, with all four evidence-float relocations accepted. **The evidence floor beyond which this map refuses to cut:** `tab:sd-grid-final-matrix`, `tab:lca-frontier`, and the retained-prose sentences enumerated in §2 and §5 (every load-bearing number of the ledger's section D). If the compile shows the paper still above 9 pages after R-1–R-5, the only remaining structural lever is moving one of those two tables, which would break guardrail 30 and my ledger's H1/H3/H4 minimums — I recommend against it; at that point the correct move is to report a 9.x-page main text to the author rather than degrade the evidence base.

## 5. Claim-coverage check (headline claims → retained main-text anchors)

Per ledger §D, the minimum main-text evidence for each headline claim after this map:

- **H1 (WikiText-2 b25 mean interior frontier; C-03/C-11/C-42/C-85):** RETAINED — `tab:sd-grid-final-matrix` (KEEP), `fig:sd-blur-path-frontier` (KEEP; R-2 variant relocatable with conditions), protocol sentence (merged §4.1 opening), Pattern-1 prose with the 9-of-10/8-of-10 counts, named token-best islands, one numeric example pair, and the "four of ten / one of ten overlapping zero" paired-test caveat (N-F3 preserved). Sufficient without appendix. ✓
- **H2 (L4096/B4 feasibility boundary; C-04/C-12/C-44/C-51):** RETAINED — censored cells and b50's 893.2±39.3 / 41387 MiB in the kept matrix + Pattern-3 prose ("not a direct token-vs-b50 PPL win … feasibility result") + the censored-cell definition in the §4.1 opening. ✓
- **H3 (LCA memory edge grows with L; C-73/C-80(i)):** RETAINED — `tab:lca-frontier` (KEEP) + Pattern-1 prose (−12.5/−21.1/−26.2%, 33746-vs-24 GB boundary, admission-run clause). ✓
- **H4 (dropout-free L4096 endpoint parity; C-05/C-79/C-80(iii)/C-86):** RETAINED — `tab:lca-frontier` dropout-free rows + `fig:lca-l4096-trajectories` (KEEP) + the dropout-free paragraph with every qualifier (endpoint parity, tenfold variance, token best-of-trajectory 0.9680±0.0046 higher, −38.5%/−28.1% decomposition, budget-binding). ✓
- **H5 (no set-specific AR advantage under either recipe; C-06/C-15/C-63/C-64/C-65/C-67/C-68/C-69):** RETAINED — `tab:mrp2-ar-hits` (KEEP) + exact decomposition numbers + all bootstrap intervals + group-ablation numbers in prose; the moved bridge table's paired differences (+0.174/+0.146/+0.233, intervals excluding zero) are absorbed into prose as the MOVE condition; DiD intervals and both caveats retained. ✓
- **H6 (MQAR null; C-14/C-59/C-60):** RETAINED in prose (merged §4.3 opening): 18 rows, all near chance including token, 0.000247 vs prespecified 0.90 gate, gate's interpretation-licensing role, one-context-length scope. Table appendix-only — acceptable per ledger (F3). ✓
- **H7 (oscillation correction / estimator choice; C-76/C-77):** RETAINED — `fig:lca-l4096-trajectories` (KEEP) + prose with amplitude ≈0.15, both family ranges, bitwise 0.838196 check, best-vs-endpoint pairs, "phase sample, not a trend". ✓
- **H8 (top-k dominated by full routing; C-75/C-80(iv)):** RETAINED in prose: monotone-no-plateau, flat 2347–2408 MiB with the dense-tensor reason, 0.8099 vs 0.9353, "sparsity would have to move into scoring itself … not claimed"; pointers to appendix table+figure. ✓
- **H9 (reverse bridge; C-84):** RETAINED — prose-only claim, all island deltas, token stability (+4.8%), train-PPL co-degradation, both attribution controls with numbers, coupling caveat, blur-ordering inversion, boundary sentence, host-variance clause. No float existed; none needed. ✓
- **H10 (group diagnostics / mechanism allocation; C-52/C-53/C-54/C-55):** RETAINED — new §4.2 prose keeps every load-bearing number (mass ranges 0.63–0.69/0.83–0.88/0.50–0.51±0.01, 53/53 cells, 2.9–3.2 vs ≈0 nats, monotone 4.0→1.0–1.3, "not the dominant predictive carrier"). Anchors remain appendix floats (ledger F2) — prose carries the claims; appendix-only floats acceptable. ✓
- **H11 (task-separation synthesis; C-08/C-58/C-80/C-87):** RETAINED — new §4.5 items (i)–(iv) with the five-member nonclaim list verbatim-strength + conclusion sentence. ✓

Theorem coverage: all four `thm:main-*` statements KEEP in §3.3 with condensed glosses retaining their interpretive numbers (2/4 ceilings; 0.015 fit; 2.4–2.6 ratio; 8-of-10 premise status + L1024/B4 failure + "does not identify the optimum"); proofs remain in App B (appendix-only proofs acceptable). ✓

## 6. Risks and flags for the reviewer

- **N-F1 (24910 vs 24916 MiB):** touched by the §4.8 Pattern-1 condensation (lines 1128–1140). Map rule: the condensed sentence copies the prose value **24910** verbatim and does not import the table's 24916; reconciliation requires an explicit author decision (the −26.2% figure is consistent with 24916). Editor must not "fix" either side silently.
- **N-F2 (0.941 vs 0.936±0.007):** touched by the §4.8 L=4096-paragraph condensation (lines 1222–1224). Map rule: keep the printed 0.880→0.941 control numbers (a different object — the single dropout-free control — than the appendix's three-seed L=2048 value 0.936±0.007 = table's 0.9358±0.0067); do not substitute. Flag to author for scoping words only.
- **N-F3 (mean frontier vs per-island significance):** touched by the Abstract, Intro ¶3, §4.1 Pattern 1, §4.9(i), and Conclusion condensations. Map rule: "mean quality–memory frontier" and the "four of the ten … one … rest overlapping zero" caveat survive verbatim-strength everywhere the four-island claim appears; no unit may paraphrase the frontier claim as per-island statistical superiority.
- **R-1 (uncertain KEEP vs MOVE):** `fig:set-dictionary-architecture`. I map it KEEP (sole model visual; venue norm), but it has zero `\ref` sites and §3.2's equations fully define the model — it is the cleanest 0.38 pp available if the compile loop misses the target. Author decision.
- **R-2/R-3 (KEEP with priced MOVE variants):** `fig:sd-blur-path-frontier`, `fig:lca-l4096-trajectories`. Both are visual registers of claims whose numbers are fully retained in prose; moving them is evidence-safe under the stated conditions but weakens reviewer-facing presentation of the two headline results. Author decision.
- **R-4 (PROOFREAD 881–886, uncited claim):** the rarity/position negative control (C-56) is condensed but kept, per its role bounding C-42; it currently has no number or pointer. The map does not resolve this: the editor should either add the audit pointer (audit trail: cells.tsv per the PROOFREAD comment) or the author approves dropping the sentence. Do not strengthen it.
- **R-5 (F9 dependency):** new §4.5 item (ii) ("the set path aggregates only after reachability, supervision density, and routing bandwidth are opened") keeps **no** main-text numbers — its evidence is the App E.8 calibration cascade (`sec:results-lca-calibration`, `tab:lca-calibration-probes`: 0.483–0.524 chance, P1 0.827, P2 0.787 vs 0.903, P3 0.985, combined 0.936 + three-seed follow-up). That appendix subsection must survive intact; if the author wants item (ii) self-contained, one sentence with (0.827 / 0.787 / 0.936) must be added — flagged, not assumed.
- **Deletion approvals (per `paper-edit.toml` author-approval rules):** four deletions, each redundancy-only: (1) Intro organization ¶ (170–175) — no claims; (2) §3.2 roadmap display (303–313) — pipeline restated by kept equations and App A `eq:full-pipeline`; (3) §4.1 figure-roles ¶ (710–721, C-46) — meta-commentary only; (4) §6 duplicated sum-vs-normalized-average sentences (1829–1836, 1876–1883) — content retained at new §4.5 (C-83 with the 0.985 oracle), implementing PROOFREAD 1870–1875 and F-ii.
- **Merge mechanics:** retired labels `sec:results-all-fine-control`, `sec:results-blur-capacity`, `sec:results-lca-task` have zero `\ref` sites (verified) — safe to retire; `sec:results-claim-boundary` travels with the MQAR paragraph into new §4.3 (its single ref at line 1314 must be re-worded to the new section title); `sec:results-lca-frontier` stays on the merged LCA section (refs at 1396, 1888–1889 unaffected); `sec:future-pg19-transfer` may be dropped only after confirming no external ref — the NeurIPS checklist references only appendix labels (verified), so main-text renumbering is checklist-safe.
- **`\iffalse` hygiene:** the section merges renumber Results subsections around the inactive block at 1398–1766 without touching it; the two appendix `\iffalse` blocks (3398–3555, 3704–3761) are out of scope. No action above opens, moves, or reactivates inactive provenance.
- **Calibration honesty:** per-unit savings are line-count estimates at 87 lines/page; display-math-heavy units (§3.2, §3.3) and float captions carry ±15–20% uncertainty. The compile loop (`scripts/compile_and_count_main.py` via Docker) is the arbiter; the map's recommended total (≈10.0 pp) deliberately excludes the R-1–R-5 variants so that no unsafe cut is baked in.

*End of Phase 2 deliverable. Recommended map: 4 DELETEs, 6 float/section MOVEs, 5 MERGEs, ~40 CONDENSEs, 5 float KEEPs; estimated savings ≈ 10.0 ± 0.5 pp (recommended) rising to ≈ 11.6–12.4 pp with the four priced author-approval variants; residual gap to 12.3 stated explicitly in §4. No file was modified.*

