# 08 — Editorial reconstruction plan (PASS 1–4 deliverables A–E)

Date: 2026-10-02. Author directive: senior-editor brief (full reconstruction prompt) +
43 PDF annotations (`out/paper_9p_comments.pdf`, registered in `07-author-pdf-comments.md`,
IDs AC-01..AC-43). Input manuscript: `.paper-edit/paper_9p.tex` @ tag
`paper-9p-phase4-repaired` (11 pp main text, audit-clean per 05/06b).
This plan precedes any prose rewriting (brief §XIV, PASS 4 checkpoint).

## A. Induced rules (comment → general rule)

| Rule | AC IDs | Generalized pattern | Scope |
|---|---|---|---|
| E1 = R04/R14 | 02,04,05,09,10,11–14,42 | No experiment identifiers (b0..b100, (L,B) pairs, B16) or granular CI registers in Abstract/Intro; conceptual terms only ("mostly-fine allocation", "sequence length", "batch size" in words) | Abstract, Intro |
| E2 = R05 | 01,19,26,36,38,39 | Architecture is general: arbitrary resolution groups set by (w,s); experiments instantiate two groups. Mark experimental values as instantiation everywhere, incl. theorem glosses | §3, §4 glosses |
| E3 (new term) | 03 | Define "blur" generally in one sentence at first use (coarse-atom share of heads); Intro may say coarse blur ratios 0/25/50/75/100% complemented with fine granularity | §1, §3 |
| E4 (structure) | 06 | Intro contract: motivation → problem/gap → solution → scientific+social impact → section synthesis | §1 |
| E5 (title) | 07 | Author proposes title "Multi-Resolution Set Routed Attention" | title (HIGH-RISK, item E-1) |
| E6 = R27 | 08 | Do not meta-narrate statistics ("a mean-frontier result with cautious statistics"); state the statistics directly | global |
| E7 = R14 | 09–14 | Strike granular register detail from Intro; keep counts in words (three of ten / one / six); named islands stay in §5.2/F2 caption/§6 | §1 |
| E8 (figure) | 15 | F2 must visualize the paired-interval exclusion statistic (excludes/overlaps zero, direction), not only mean deltas | F2 regeneration (HIGH-RISK, item E-4) |
| E9 = R15 | 16 | Related Work: synthesize by families; contrasts in one closing positioning paragraph, not per-work ping-pong | §2 |
| E10 = R10 | 17 | Remove development-provenance language from reader-facing prose ("historical provenance", "earlier development") | §2, global |
| E11 (author Q) | 18 | Answer in Discussion: the thin anchor removes the token residual's contextual path — a deliberate restriction enabling exact factorization, whose cost is total dependence on routing | §6 |
| E12 (citation) | 20 | Add AdaMRA (zhang2021adamra) to Related Work after verification — done, see §F | §2 + .bib |
| E13 = R12/R29 | 21 | Dedup F1 caption vs prose; caption describes, prose interprets | F1 caption |
| E14 (grammar/wording) | 22,23,24,27 | Fix "contains [eq] atoms" sentence; "the set of token positions"; "pooled set state" | §3 |
| E15 (terminology) | 25,28 | Replace experiment-schema "row" with "configuration"/"model variant" | global |
| E16 = R01 | 29,33,34 | Define before first use: "query", "scores" antecedents, "score mode" | §3 |
| E17 (math) | 30,32 | Show relations mathematically where flagged (page 4: score-mode equivalence / empty-fiber branch — locate precisely at execution); every object in Eq. (main-routing-probs) referenced in prose | §3 |
| E18 (style) | 31 | Ban LLM-typical markers, explicitly "---" (em-dash) constructions | global, mechanical |
| E19 = R26 | 35 | Prefer already-defined terms over code literals in/around theorem statements | §4 preamble (HIGH-RISK, item E-2) |
| E20 = R03 | 38 | Rename coarse-head fraction $p$ (collides with probability); write Theorem 3 for general (w,s) | §4 (HIGH-RISK, item E-2) |
| E21 = R06/R08 | 40,43 | Move empirical content out of §4 glosses to §5: the 0.015 coefficient match, 2.4–2.6 bank-step ratios, 8/10 premise satisfaction, L1024/B4 failure, L2048/B3 interval violation | §4→§5.2 |
| E22 = R01/R17 | 37,41 | Define/anchor: tagged-union sum notation before Theorem 2; name A(n) (score-memory count) and E(n) roles in Theorem 4 | §3, §4 |

## B. Unannotated instances found (main text; appendix scan = `08a-appendix-scan-kimi.md`)

| Rule | Location (E: lines) | Instance | Action |
|---|---|---|---|
| R04 | 123–125 | b0/b100/b25/b50/b75 defined inline in Intro | replace with conceptual description; labels defined in §5.1 |
| R04 | 131–132, 136–138 | (2048,4), (3584,3), (3584,4), (4096,3), L512/B3, L512/B4, L4096/B3, L512/B16 | words ("larger configurations"); islands named only in §5.2/F2/§6 |
| R14/R27 | 133–140 | whole granular register incl. M-3 clause and "mean-frontier result with cautious statistics" | compress to counts-in-words + direct statement of the paired result |
| R27 | 529–533 | "The statistical reading follows Figure's register: a mean quality–memory frontier result, not a theorem…" | state directly, keep the nonclaim content |
| R27 | 562–567 | "This is a feasibility result: …" | keep content, drop meta framing where possible (keep the feasibility/nonclaim fact) |
| R18-em | ~60 sites | " --- " em-dash constructions | rewrite as clauses/colons/parentheses (mechanical, no semantic change) |
| E15 | §5 passim, F2 caption | "row" (~40 uses), "set row", "token row" | "configuration" / "variant" |
| R01 | 286–288, 307 | "the thin anchor" used before its anchor–span paragraph; "query" (AC-29) | define at first use |
| R06 residual | 441–445 | Thm-4 gloss with island names + table ref | move to §5.2 (merge with 543–548) |
| R06 residual | 426–431 | Thm-3 gloss 0.015 / 2.4–2.6 / table refs | move to §5.2 (merge with 554–560) |
| R05 | 388–392 | Thm-2 gloss rank ceilings 2/4 + b25/b50/b75 | keep structural statement; mark instantiation, drop b-labels |
| R10 | 188–190 | "sparse and landmark variants from earlier development are historical provenance" | delete (AC-17) |
| R10/R27 | 812 | "(A small part of the L3584/B3 seed spread may be host variance.)" | keep (NC-24 load-bearing) but reword without parentheses-aside feel; stays in §5.5 |
| R12 | F1 caption 210–224 | repeats §3 panel (c) protocol text | shorten caption to description + reading rule |
| R22 guard | passim | local/global recipe scoping | verify unchanged after reconstruction (audit gate) |

## B2. Appendix instances (from `08a-appendix-scan-kimi.md`, k3-max, lines 1694–3698
+ partial 1254–1693)

- **R03 symbol collisions (appendix-wide):** κ (memory factor 2272 vs coupling map
  2327 — worst case, 55 lines apart, both load-bearing); ℓ (logits vs fiber endpoint
  vs layer index); p, q, H, n, M, B, k, δ, r, a collisions (see 08a). A global
  notation-disambiguation pass is required, coordinated with item E-2.
- **R10 provenance:** ~15 line-level instances + 3 blocks (Legacy Label Disposition
  2694–2728; LR-Normalized Provenance 2991–2994; Research History 3329–3452) + 2
  leftover PROOFREAD comments in source (3289, 3429).
- **R26:** 53 lines with code literals outside the authorized code-correspondence
  subsection (which lives in Appendix B, not F); glossary sentence at 3323
  self-contradicts ("code literal appears only in the code correspondence") —
  fix the sentence or the literals.
- **R11 duplicates:** glossary restates §3.1 (3289–3293, already marked PROOFREAD in
  source); L=4096 numbers duplicated in §4.12 item iii (3429–3433, also
  PROOFREAD-marked); dropout-free L=2048 numbers at both 2685–2688 and 3440–3443.
- **R12/R29:** 9 interpretive captions, concentrated in App E
  (worst: `fig:sd-operating-regime-map` 3489, a results paragraph embedded in a
  caption; `tab:mqar-prototype-comparison` caption 3540 draws conclusions).
- **R28:** no exact boilerplate repetitions; 5 near-variant seed/CI caption
  boilerplates (3506, 3531, 3641, 3652, 3695).
- **E15 targets:** "row" 94 occurrences, "island" 28 in the appendix range.
- **R01:** "row"/"island" used from 1726/2169 but defined at 3311–3344; "control
  tuple" (2423, 2571, 2581) never defined.
- `\iffalse` blocks confirmed at 2832–2989 and 3138–3195 (inactive; not flagged).
- Main-text + appendix "row"/"island" rename must be globally consistent.

## C. Proposed new outline (main text)

1. **Introduction** — 6 paragraphs per E4: motivation; gap (token attention couples capacity to pairwise scores); concept (multiresolution set-dictionary attention, blur defined per E3, generality per E2); high-level empirical finding (no IDs, counts in words); theory + mechanism probes at high level; contributions + scope.
2. **Related Work** — families: token-sparse/routed attention; set/latent-mediated; multiresolution/grouped memory (adds AdaMRA); compressed/long-context memory. One closing positioning paragraph.
3. **The Model** — general construction order (banks/atoms → pooling → set stacks → fibers → routing → readout), general (w,s,G) first; final paragraph: "Reported instantiation" pointer to §5.1. Comparison rules paragraph stays.
4. **Structural Properties** — 4 theorems with motivation→statement→interpretation→scope each; abstract testable-implication sentences with pointers to §5; no numbers, no islands, no b-labels (subject to E-2 decision).
5. **Experiments** — 5.1 Setup (defines b0..b100 as coarse blur percentages, islands, recipes, seeds, conventions); 5.2 WikiText-2 frontier (absorbs relocated theory-check material: 0.015/2.4–2.6/premise satisfaction — single merged location, dedup current 543–548 vs 441–445); 5.3 group diagnostics; 5.4 AR probes; 5.5 LCA + reverse bridge (question-first).
6. **Discussion and Limitations** — adds thin-anchor answer (E11); integrates; unchanged claim scope.
Appendices A–F: structure unchanged; targeted fixes only (08a scan).

## D. Theory → Results relocation table

| Theoretical statement (stays) | Empirical attachment (moves) | From | To | Results wording direction |
|---|---|---|---|---|
| Thm 3: score coefficient linear in coarse-head fraction | measured VRAM within 0.015 of prediction; 2.4–2.6 bank-step ratios; refs to vram-quadratic-law / vram-bank-steps | E:426–431 | §5.2, merge with E:554–560 | "Measured quadratic coefficients track the ratios predicted by Theorem 3…" |
| Thm 4: interior minimizer if monotone gains with G(1)>0, G(H)<0 | premise holds on 8/10 islands, fails L1024/B4, violated within one Student-t interval L2048/B3, b25 minimizer; ref allocation-premise | E:441–445 | §5.2, merge with E:543–548 (dedup; currently stated twice) | "Eight of ten configurations satisfy the premise of Theorem 4; these exhibit interior minima…" |
| Thm 2: direct-sum rank law | two-atom fibers → rank ceilings 2/4 for the reported instantiation; b-labels | E:388–392 | instantiation remark stays but ID-free; ceilings example marked as such (E2) | — |
| Thm 1: factorization | pointer to route-removal diagnostics | E:370–375 | stays (interpretation + pointer only, no numbers) | — |

## E. High-risk semantic items (author decisions required)

1. **Title change** (AC-07): adopt "Multi-Resolution Set Routed Attention"? Ripple: abstract/intro wording. Confirm.
2. **Verbatim-theorem mandate vs new comments**: 04f-A3 required byte-verbatim theorem environments; AC-35 (code literals), AC-38 (rename $p$, general (w,s)), AC-41 require editing Theorem 3/4 statements. Options: (a) author relaxes A3 → edit statements + re-verify by diff; (b) keep statements verbatim, fix only glosses/preamble. The comments postdate A3, suggesting (a), but explicit confirmation is required.
3. **N-F3 register in Intro**: 04f-A5 mandated named islands in the Intro register; AC-09/10 strike island codes and B16 from Intro (newer instruction). Plan follows the newer signal: counts in words in Intro; named-island register remains in §5.2/F2 caption/§6. Confirm this reading.
4. **F2 regeneration with CI-exclusion encoding** (AC-15): changes a 05b-audited figure; requires design (e.g., cell border/hatch for interval-excludes-zero, direction by color), regeneration from `paired_b25_token` register, and a fresh visual audit.
5. **Thin-anchor answer** (AC-18): proposed Discussion sentence above (E11) — must not strengthen claims.
6. **New citation** zhang2021adamra (AC-20): the only external addition; verified summary in §F.
7. **Em-dash ban** (AC-31): ~60 sites; mechanical but touches theorem glosses; executed as pure style rewrite.
8. **Page budget**: current 11 pp vs 9.0 hard target. Reconstruction cuts (E6/E7/R12/R27/R28, Intro register compression, caption dedup, Thm-gloss dedup) are expected to absorb much of the 2.0 pp overage; the compile gate decides and any residual overage returns to the author (04e §A.1 protocol remains unapplied).
9. **$b_{\mathrm{lm}}$ three-way inconsistency** (08a finding 1): the main-text readout equation omits the LM-head bias, Appendix A's `eq:readout-appendix` includes $+b_{\mathrm{lm}}$, and the glossary (3323) gives a third variant. This is a mathematical-content discrepancy, not editorial: I will NOT resolve it unilaterally. Author must state which form the executed model implements; then all three sites are aligned.
10. **Appendix notation disambiguation**: the κ and ℓ collisions (plus p/q/H/n/M/B/k) require a rename map. Renaming inside theorem statements is gated by item E-2; appendix-only symbols can be renamed once the map is approved.
11. **Glossary code-literal contradiction** (3323): fix sentence or literals — needs one consistent policy tied to E19.

## F. AdaMRA verification (AC-20)

arXiv:2108.04962 = "Adaptive Multi-Resolution Attention with Linear Complexity"
(Zhang, Ma, Seidl, Tresp 2021). Problem: quadratic cost + single-resolution heads.
Method: per-head segment-mean compression of K/V at different compression rates;
query-conditioned router sends each query to one head (hard top-1); kernel (linear)
attention. Tasks: LRA benchmark (ListOps, byte-level IMDb, byte-level AAN retrieval,
CIFAR-10 image, Pathfinder), 2-layer models, d=64. Results: avg LRA 63.09, +4.32 over
vanilla Transformer, +3.66 over BigBird; ~10.4× speed and ~20% memory at 4K; ablations
show multi-resolution > single-resolution and learned > random routing. Statistics:
single-run LRA numbers, no seed intervals; "significant" is used colloquially.
Relation to us: closest multiresolution-attention prior. Key differences: (i) their
heads attend over compressed token K/V inside one token-attention layer; ours pools
tokens into causal atoms processed by separate exact-dense set stacks and routed back
to tokens; (ii) theirs is linear/kernel; ours stays exact-dense quadratic and studies
the coefficient change inside that class; (iii) their routing is per-query hard
assignment to a head; ours is a probability combination over atoms of every group;
(iv) they report benchmark tradeoffs without seed statistics; our contribution is a
controlled multi-seed comparison with matched controls, including null mechanism
probes. Proposed placement: multiresolution family paragraph of §2, 3–4 sentences.
This is the only new citation; bib entry `zhang2021adamra` to be added.

## Execution order after approval

1. Author decisions on E-1..E-11 (especially: title; theorem-editing relaxation; N-F3-in-Intro reading; F2 regeneration; $b_{\mathrm{lm}}$ truth; notation rename map).
2. Reconstruct §1, §2 (me; Sol role per MODEL-POLICY-AMENDMENT).
3. Reconstruct §3, §4 (incl. theorem-statement decisions), §5.2 merge, §6 addition.
4. Mechanical passes: E15 (row→configuration, global incl. appendix), E18 (em-dashes), E13 (F1 caption).
5. Appendix targeted fixes (08a): PROOFREAD comment removal, glossary contradiction, R11 dedup, interpretive captions → descriptive, R10 provenance blocks to be shortened/removed per approval, notation rename map applied.
6. F2 redesign + regeneration + Sol visual audit (E8).
7. Compile + page count (Docker); report against 9.0 gate.
8. Kimi semantic audit (PASS 7 equivalent) against frozen source + claim ledger.
9. Pattern rescan R01–R30 (PASS 6).
10. Stop for author final review. A4 (appendix register pass) remains gated separately.
