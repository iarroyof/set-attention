# Appendix editorial-pattern scan — part 08a (lines 1694–3698)

This report covers **lines 1694–3698 only** of `.paper-edit/paper_9p.tex` (the file is
3698 lines total, so this range runs to `\input{neurips_checklist}` / `\end{document}`).
The earlier partial scan (lines 1254–1693) is appended verbatim at the end of this file.

Line numbers refer to the current file. Reading method: `sed`/`grep` chunk reads
(Read-tool `line_offset` workaround was not needed; Bash reads succeeded).

## 0. Appendix section structure in range (headings + line numbers)

Actual `\appendix` is at line 1254, so in the current build the sections letter as
A = 1256, B = 1705, C = 2729, D = 3197, E = 3212. Note two discrepancies against the
task's expected map: the authorized code-correspondence block
(`sec:mrp6-code-correspondence`, line 2616) is a **subsection of Appendix B**, not a
standalone "Appendix F"; the results glossary (`sec:results-glossary`, 3294) sits inside
Appendix E, not D.

- 1688–1703 — tail of Appendix A (`sec:model-objects`): `\paragraph{Head agreement and head diversity.}` (1688), `\paragraph{Route-removal ablations.}` (1696)
- **1705 — `\section{Theory for the Executed Multiresolution Model: Statements, Intuition, and Proofs}` `sec:theory` (Appendix B)**
  - 1718 `\paragraph{Scope and tiers.}`
  - 1738 `\subsection{Notation and Dimensions}` `sec:mrp6-notation`
  - 1757 `\subsection{Bank Arithmetic}` `sec:mrp6-bank`
  - 1852 `\subsection{Group-Local Pooling, Set Stacks, and Routing}` `sec:mrp6-group-local`
  - 1871 `\subsection{Concatenated \texttt{anchor\_span} Readout}` `sec:mrp6-anchor-span`
  - 1887 `\subsection{Tier A: Exact Structural Results}` `sec:mrp6-tier-a`
    - 1890 ¶ Causality and the contextual path; 1956 ¶ Routing laws inside a group; 2063 ¶ Two-candidate identities; 2123 ¶ Routing capacity across groups; 2178 ¶ Score memory
  - 2313 `\subsection{Tier B: Conditional Results}` `sec:mrp6-tier-b`
  - 2447 `\subsection{Tier C: Empirical Propositions}` `sec:mrp6-tier-c`
  - 2616 `\subsection{Code and Diagnostic Correspondence}` `sec:mrp6-code-correspondence` (authorized R26 exception)
  - 2642 `\subsection{Limitations and Nonclaims}` `sec:mrp6-limitations`
  - 2694 `\subsection{Legacy Label Disposition}` `sec:mrp6-legacy-disposition`
- **2729 — `\section{Extended Experimental Tables}` `app:extended-experimental-tables` (Appendix C)**
  - 2732 `\subsection{Current-Model Evidence Tables}` `app:current-model-evidence-tables`
  - 2810 `\subsection{Legacy Evidence Exclusion}` `app:legacy-evidence-exclusion`
  - **`\iffalse` block 1: lines 2832–2989** (INACTIVE; contains 2838 `\subsection{Detailed Tier C Tables}` `app:tier-c-tables` and 2928 `\subsection{Cross-Family Complement Sweeps}` `app:family-complements`). Actual extent 2832–2989 — slightly wider than the task's approximate 2825–2982.
  - 2991 `\subsection{LR-Normalized Matched-Grid Provenance}` `app:partial-lrnorm-slice`
  - 2996 `\subsection{Historical Experiment Record (Pre-Multiresolution)}` `app:complete-experiment-record`
  - 3041 `\subsection{Current Set-Dictionary Experiment Record}` `app:current-experiment-record`
  - 3098 `\subsection{Compute Resources}` `app:compute-resources`
  - 3119 `\subsection{Assets and Licenses}` `app:assets-and-licenses`
  - **`\iffalse` block 2: lines 3138–3195** (INACTIVE; contains 3143 `\subsection{Additional Dense-Only Mechanism Views}` `app:dense-only-mechanism-figures`). Actual extent 3138–3195 — slightly wider than the task's approximate 3131–3188.
- **3197 — `\section{Implementation Notes and Supporting Comparisons}` `app:implementation-notes` (Appendix D)**
  - 3200 `\subsection{Pre-Pooling Token MLP}` `app:token-mlp`
- **3212 — `\section{Additional Results (Conference-Length Appendix)}` `app:conference-additional-results` (Appendix E)**
  - 3219 `\subsection{Full Benchmark Task Diagrams (WikiText-2, MQAR, Natural-AR, LCA)}`
  - 3294 `\subsection{Results Glossary and Comparison Rules}` `sec:results-glossary`
  - 3329 `\subsection{Research History: How the Experiment Line Led Here}` `sec:results-research-history` (¶s: Phase 1 3339, Phase 2 3357, Phase 3 3377, Phase 4 3387, Phase 5 3404, Phase 6 3414, Where the line stands 3434, Tokenizer-matched transfer 3454)
  - 3469 `\subsection{Operating-Regime Map}`
  - 3501 `\subsection{Fine/Coarse Routing Diagnostics and Mechanism Allocation}`
  - 3537 `\subsection{Full MQAR Prototype Comparison}`
  - 3573 `\subsection{Why the First Set Rows Stayed at Chance}` `sec:results-lca-calibration`
  - 3662 `\subsection{LCA Routing-Bandwidth Table}`
- 3696–3698: `\input{neurips_checklist}`, `\end{document}`

## 1. R01/R02 — terms used before definition (appendix reading order)

- 1726 / 2169 / passim — "row" (model row) used from the Scope paragraph ("in every active
  row", 1726) and Tier A ("a mixed row", 2126; "in every island", 2169) onward; the schema
  senses are defined only later, in the glossary `tab:results-glossary` (3311) and the
  Phase-1 paragraph (3342–3344). Main text may define them, but within appendix reading
  order they are used ~1600 lines before definition.
- 2423 / 2571 / 2581 — "control tuple" used ("under a fixed control tuple",
  `thm:conditional-interior-allocation` 2423; `def:feasible-operating-region` 2571;
  `cor:joint-experimental-design` 2581) with no definition anywhere in the appendix range
  (not in the glossary either).

## 2. R03 — symbol collisions (NEW inventory items; p, q, H, n, M, B, k, δ, r, a already reported in the partial scan and not repeated)

- **κ** — memory-correction factor `κ = 1/(K n_t B)` (2272, `prop:refined-memory-law`)
  vs coupling map `κ_t^g` (2327, `thm:mechanistic-decomposition`). Two unrelated meanings
  55 lines apart in the same appendix; both are load-bearing in their theorems.
- **ℓ** — logits `\ell_t` (1879 and throughout, e.g. 1905, 1939) vs fiber lower endpoint
  `\ell_t^g` (1779, `eq:fiber-interval`) vs layer superscript `h_t^\ell`, `q_t^\ell` in
  the task-diagram captions (3229, 3275). Three-way collision.
- **w** — bank window `w_g` (throughout Appendix B) vs AR-partition weight
  `w = N_AR/N` (2564, `rem:ar-decomposition`).
- **h** — binary entropy function `h(P)` (1752) vs thin anchor `h_t^{(0)}` (passim) vs
  generic input `h` of `TokenMLP(h)` (3204) vs loss argument `h` in `Q_θ(h,σ)` (2375).
- **n** — number of coarse heads `n ∈ {0,…,H}` (2422, `thm:conditional-interior-allocation`;
  reused in `prop:matrix-regularities` item 3, 2515) vs kept-alive tensor count `n_t`
  (2272). Extends the already-reported n collisions (438, 1631).
- **B_g** — reference-atom norm bound `\|a_i^{u,g}\| ≤ B_g` (2327) vs batch size `B`
  (known collision; the subscripted `B_g` is a new, easily misread extension).
- **A** — head-weighted score count `A(n)` (2422) vs score-element counts
  `A_set`, `A_route^dense` (2190–2196, `thm:exact-dense-score-memory`).
- **T / C** — tensor-shape symbols in prose: `[B,H_g,T,M_g]` (3319), `[B,H,T,C,d_φ]`
  (3598), `[B,H,T,M]` (3601, 3668). `T` is never defined (sequence length is `L`
  everywhere else); `C` (3598) is undefined and collides with the fiber `\mathcal C_t^g`.
- Family crowding (note, not discrete collisions): the b-family — `b_lm` bias (1879),
  `b_row/b_token` memory ratio (2271), quadratic-fit coefficient `b` in `c+aL+bL²` (2501),
  blur rows b0–b100; and the d-family — `d_new/d_old` center distances (1833),
  `d_ff` (1720), `d_φ` (3027, 3598).
- **L_model** — Lipschitz constant `L_model` (2376) vs sequence length `L`; subscripted
  but visually colliding.

## 3. R10 — development-history / provenance language

Line-level instances:
- 1711 — "the current set-dictionary **branch**" (branch talk in the theory-abstract paragraph).
- 1724–1725 — "the **repaired** LCA and **reverse-bridge** diagnostics" (campaign repair language in Scope-and-tiers).
- 1881 — "in the **active branch**" (readout subsection).
- 2491, 2498 — "the **corrected** matrix", "the **corrected** five-seed WikiText-2 matrix" (correction provenance inside `prop:matrix-regularities`).
- 2636 — "Inactive backends … **not used by any reported row**" (code-correspondence table; provenance-flavored but scope-delimiting, same character as the partial scan's 1266–1273/1532–1537 findings).
- 2699 — caption "Disposition of **deprecated legacy** theory labels".
- 2811–2823 — "**post-A1** causal LM protocol", "legacy artifact roots" (Legacy Evidence Exclusion; scope-delimiting in intent but provenance-dense).
- 2826–2828 — "The matched-quality comparison previously reported in this appendix is now **deprecated as active evidence**" — pure revision history.
- 2919–2923 — "The historical matched-quality comparison is **retained as provenance only** … generated TSV files retain those exact run identifiers".
- 3023 — "Matched **v2.7** controls supersede backend-family claims" (internal version name in `tab:complete-causal-experiment-record`); the whole table is indexed by internal campaign phases (A2, A2.4, A3.1, A3.1-control, A3.2, A3.3, A4.1–A4.3, A6.1–A6.4, A7, A8-hybrid, 3017–3035).
- 3073–3082 — host names **blue-demon / Lizmark** in the record table; dated audit filenames (`SD_dense_paper5_final_20260708` — contains internal iteration name "paper5"; `SD_short_b3_bridge_20260713`; `LCA_calibration_20260718`; `WT2_recipe_regression_20260806`); run-family labels MRP-2 / MRP-3.
- 3105–3113 — Compute Resources: host nicknames, the "**host-preference rule** throughout was to use blue-demon's faster 4090s for anything that fits", and "Measured wall-clock **launcher times** (not framework-internal timers)" — launcher talk. (GPU models themselves are legitimate reproducibility content; the nicknames, preference rule, and launcher framing are not.)
- 2664–2692 — replication-check paragraph in Limitations: "reproduces the **earlier endpoint-only** 4000-update value **bitwise**", "**bitwise-identical to the earlier extension run** through update 5000" — borderline: the controls are scientific, the phrasing is provenance.
- 3426 — "we **retracted the corresponding internal report**" (Phase 6).
- 3466 — "This protocol is **approval-gated and has not been run**" (process language).

Whole-block R10 (structural):
- 2694–2728 — entire **Legacy Label Disposition** subsection: an editorial disposition table (Repaired/Retained/Removed/Replaced/Rewritten) of the paper's own label history; no scientific content.
- 2991–2994 — **LR-Normalized Matched-Grid Provenance** subsection: points at audit handoff files.
- 3329–3452 — **Research History** subsection: campaign narrative by design ("The campaign began", 3339). Some of it motivates vocabulary, but Phases 1–6 plus "Where the line stands" are largely development history; the L=4096 paragraph also duplicates main text (see R11).

Editorial TODO markers left in source:
- 3289–3293 — `% PROOFREAD[APPENDIX]:` comment (glossary duplicates §3.1).
- 3429–3433 — `% PROOFREAD[QUALITY]:` comment (L=4096 numbers duplicated in §4.12).

`\iffalse` confirmation (content NOT flagged, per instructions): block 1 = lines
**2832–2989** (Detailed Tier C tables, Cross-Family Complement Sweeps, historical
matched-quality provenance note); block 2 = lines **3138–3195** (Dense-Only Mechanism
Views). Both are inactive provenance as designed.

## 4. R26 — code literals in reader-facing prose

Authorized exception honored: lines 2616–2641 (`sec:mrp6-code-correspondence` subsection,
incl. `\path{...}` rows at 2628–2637) are noted but not flagged.

Flagged instances outside the exception (line → literal):
- 1723 — `anchor_span` (Scope-and-tiers prose)
- 1871 — `anchor_span` **in a subsection heading**
- 2050 — `anchor_span` (proof prose, `thm:degenerate-topology`)
- 2725 — `direct`/`empty_only`/`none`, `anchor_span` (legacy-disposition table; provenance table, borderline)
- 2739–2746 — `scripts/build_mrp1_paper_assets.py`, `cells.tsv`, `scripts/build_mrp1_extra_tables.py`, `pairwise.tsv`, `out/paper_mechanisms/sd_grid_seeded_v1/`, `audit/MRP_2_natural_ar_hits.md` (table-generation prose paragraph)
- 2820–2823 — `out/paper_integrated_evidence/checks/`, `out/paper_bundle/`, `out/paper_complements_bundle/`, `out/paper_complements/`, `out/metrics/paper_action*` (Legacy Evidence Exclusion prose)
- 2994 — `audit/A5_4_handoff.md`, `out/paper_integrated_evidence/checks/final_artifact_index.tsv`
- 3003–3004 — `audit/causal_experiment_report.md`, `…/causal_experiment_report_index.tsv`
- 3034 — `empty_only` (experiment-record table row)
- 3049–3051 — `audit/phase_sd_status.md`, `audit/LCA_calibration_20260718.md`
- 3073–3082 — six audit `.md` filenames + run names `prefixblur`, `topksweep` (record table)
- 3090–3094 — `scripts/build_paper_manifest.py`, `docs/paper_manifest_20260909.tsv`, `configs/`
- 3126–3135 — `datasets`, `requirements.txt`, `src/data/mqar.py`, `src/data/lca_cmp.py` (Assets and Licenses prose)
- 3260 — `anchor_span` in figure **caption** `fig:benchmark-natural-ar-paths`
- 3317–3323 — glossary table: `endpoint_window`, `candidate_gather`, `all_past`, `dense`, `anchor_span`, `output_residual_mode=anchor_span`. The glossary declares code literals in monospace by design (3305–3306), so semi-authorized — **but** 3323 then asserts "the code literal appears only in the appendix code correspondence", which is contradicted by 1723, 1871, 2050, 3260, and the glossary's own 3317–3319. Self-contradictory sentence; fix either the sentence or the literals.
- 3391, 3400 — `endpoint_window`, `router_topk=16` (Research History prose)
- 3582, 3596–3607 — `endpoint_window`, `all_past`, `candidate_gather`, `router.score_mode=dense`, `candidate_count_max=1023`, `router_topk=1023` (LCA calibration prose)
- 3669 — `candidate_count_max` (table caption `tab:lca-topk-bandwidth`)

Total: 53 lines carrying `\texttt`/`\path` outside the authorized subsection.

## 5. R27 — meta-discourse

- 1707–1715 — theory-appendix opening is a reading-instructions paragraph ("We have written
  it to be read on its own … A reader who only wants the logical dependencies can follow the
  cross-references; a reader who wants the intuition can read the prose between the statements.").
- 2185–2188 — "The reader should keep in mind that these are counts of named tensors…"
- 2392–2398 — "We emphasize what the proposition does and does not claim." (borderline;
  doubles as scope-delimiting)
- 3005–3007 — "This separation keeps the manuscript readable while making the complete
  experiment record explicit and recoverable."
- 3214–3217 — "This appendix holds material identical in content to the long-form
  manuscript's main text, **relocated here only to meet the conference page limit**"
  (production meta; also R10-flavored).
- 3329–3337 — "We record that sequence here for two reasons: …" (meta-justification of the
  Research History subsection itself).

## 6. R28 — caption boilerplate

- Exact earlier phrase ("Lines show three-seed means, shaded regions show 95% confidence
  intervals, and faint markers show individual seeds"): **0 occurrences** in 1694–3698.
- Near-variant seed/CI boilerplate ("…-seed means … 95% (Student-t) (confidence) intervals")
  appears in 5 captions: 3506 (`fig:sd-group-routing-diagnostics`), 3530–3531
  (`fig:sd-mechanism-allocation`), 3641 (`fig:lca-l4096-trajectories`), 3652
  (`fig:lca-blur-frontier`), 3695 (`fig:lca-topk-bandwidth`). Same fact re-stated five ways;
  a single convention sentence would cover all.

## 7. R12/R29 — captions that argue or interpret

- 3473 `fig:sd-blur-path-frontier` — "This view **shows that the useful point is usually
  interior**, that b100 is consistently the low-memory/high-PPL all-coarse endpoint, and that
  b50 is the first feasible moderate-blur row at the L4096/B4 boundary."
- 3489 `fig:sd-operating-regime-map` — "The completed short and bridge rows **show that
  behavior is batch-sensitive: b25 beats token at L512/B3 …** token remains the best-quality
  row at L512/B16 and L1024/B4 … b75/b100 mostly represent memory-for-quality degradation."
  A results paragraph embedded in a caption.
- 3505 `fig:sd-group-routing-diagnostics` — "The persistent vertical gap **shows two distinct
  learned routing distributions**: a local, concentrated fine path and a broader,
  higher-entropy coarse path."
- 3540 `tab:mqar-prototype-comparison` — "The relative pattern is still informative: **token
  has the best loss, while b25 is the best set row by loss and uses less peak VRAM than token
  and b0**."
- 3650 `fig:lca-blur-frontier` — "**b75 is the interior selected row**: its mean accuracy is
  close to the matched token control while using 12.5% less peak VRAM … **establishing the
  non-monotone blur tradeoff used to choose b75**."
- 3665 `tab:lca-topk-bandwidth` — "Full routing (k=1023) **is therefore the dominant measured
  bandwidth** in this router mode."
- 3690 `fig:lca-topk-bandwidth` — "The two panels **jointly show that post-score top-k pruning
  loses aggregation quality** without removing the dense router score allocation."
- 3270 `fig:benchmark-lca-paths` — "**The figure therefore separates** candidate reachability,
  routing bandwidth, and supervision density …" (meta-interpretive).
- Borderline: 3240 `fig:benchmark-mqar-paths` ("Because |C_t^g|≤2, top-k=16 performs no
  additional pruning" — fact about protocol, mild); 3519 `fig:sd-mechanism-allocation` ("so
  the favorable quadrant is lower/right" — reading aid, mild).

## 8. R11 — duplicates of main-text statements (prose)

- 3434–3452 — "Where the line stands" repeats the L=4096 dropout-free frontier numbers
  (0.9448±0.0029 vs 0.9461±0.0315, −13.7% peak VRAM, tenfold lower endpoint variance, token
  best-of-trajectory 0.9680±0.0046) **almost word-for-word from §4.12 item (iii)** — the
  in-source PROOFREAD comment at 3429–3433 already documents this duplication.
- 3303–3327 — the results-glossary table restates definitions given inline in §3.1
  ("Paper-specific structural terminology": candidate fiber, routing bandwidth, score mode,
  blur allocation) and in the metrics paragraph (PPL/NLL/peak VRAM) — documented by the
  in-source PROOFREAD comment at 3289–3293.
- Intra-appendix duplicate: the dropout-free L=2048 numbers (best-of-trajectory 0.880 →
  0.936±0.007, ~25% peak-memory reduction) are stated both in Limitations (2685–2688) and in
  Research History / "Where the line stands" (3440–3443).
- 3212–3217 — Appendix E declares itself "material identical in content to the long-form
  manuscript's main text, relocated here" — intended relocation, but it means every claim in
  it is a main-text duplicate by construction (relevant for page-budget accounting).
- 2560–2567 — `rem:ar-decomposition` restates the arithmetic behind the §sec:results-natural-ar
  claim; cross-referenced and explicitly supportive, so acceptable, noted for completeness.

## 9. "row" / "island" schema-language counts (1694–3698)

Raw word counts (case-insensitive, word-boundaried): **row 56, rows 38 → 94 total**;
**island 17, islands 11 → 28 total**. The large majority are the experiment-schema senses
targeted by the planned rename to "configuration" ("set row(s)" 25, "token row(s)" 5,
"model row(s)" ~4, "best/interior/feasible … row" ~8, "row" alone in matrix prose the rest);
a small residue is the table sense ("Model row" table headers at 2774/2795, "Row count"
3029/3085, "Rows" caption column 3012). The rename will need sense-disambiguation, not a
blanket replace.

## 10. Other mathematical/notation inconsistencies

- **b_lm recurrence (known discrepancy extends):** the appendix readout keeps `+b_lm` at 1879
  (`sec:mrp6-anchor-span`), in the factorization proof at 1943, and in
  `cor:loss-sensitivity-pooling` at 2375, while the main-text equation (line 336, per the
  partial scan) omits it. Additionally the glossary's readout row (3323) gives
  `f_t = h_t^{(0)} + W_o r_t` "then decoded by W_lm" — a **third variant** that drops the
  bias silently. Three non-identical statements of the same readout now exist.
- **Cross-ref type mismatch continues:** `Lemma~\ref{prop:empty-strict-past-fibers}` at 1817,
  2059, 2065, 2167 (adding to the partial scan's 1346, 1418). Root cause is visible in range:
  `\label{prop:empty-strict-past-fibers}` sits on a `lemma` environment (1768–1769). The
  label-prefix/environment mismatch will also defeat cleveref-style tooling.
- **Q_θ (2375):** the parameter subscript θ is never introduced anywhere in the appendix.
- **Undefined tensor-shape symbols:** see T/C under R03 above.

## 11. Counts summary (this range only)

- R01/R02 used-before-defined: 2 terms ("row"/"island" pair counted once, "control tuple")
- R03 new collision clusters: 8 (κ, ℓ, w, h, n/n_t, B_g, A, T/C) + 2 crowding notes (b-, d-) + L_model
- R10: ~15 line-level instances + 3 whole blocks (2694–2728, 2991–2994, 3329–3452) + 2 PROOFREAD comments
- R26: 53 lines with code literals outside the authorized subsection (which itself is honored)
- R27: 6 instances
- R28: 0 exact boilerplate repetitions; 5 near-variant CI-boilerplate captions
- R12/R29: 9 interpretive captions (7 clear + 2 borderline)
- R11: 4 prose duplicates (2 already self-documented by PROOFREAD comments) + 1 declared relocation + 1 noted cross-reference
- "row(s)": 94 word occurrences; "island(s)": 28

---

## Appended: earlier partial scan (lines 1254–1693), verbatim

---BEGIN PARTIAL SCAN (lines 1254–1693)---
- R03: p = coarse-head fraction (main 413) vs p(x_{t+1}|x≤t) next-token distribution (1627) vs p_t positional embedding (208); q = trimming quantile (1340) vs blur index b$q$ (1327) vs router query q_t^{u,g} (1551); H = head count (1309) vs H(π) entropy (1665); n = coarse heads Thm 4 (438) vs loss batch index (1631); M_g(L) (1378) vs causal mask M^g (1512); B batch vs content bias B^{(h,g)}; k top-k (1577) vs key k_m^{u,g} (1551); δ_a point mass (1299) vs δ^g_{j,m} deviation (1436); r_t^{u,g} routed vs r^trim gate (1447); a_m^g atom start vs a_t^g head agreement (1689).
- R26: anchor\_span (1262,1268,1281,1621), masked_fill (1521), DenseExactBackend (1524), candidate\_gather/dense (1564,1568), _update_effective_range_probe (1686, weakest load-bearing case).
- R11: bank/candidate/pooling/routing/readout equations duplicate main-text equations; readout equation has +b_lm bias the main text omits (336 vs 1626) — substantive discrepancy.
- R10: "active branch"/"Inactive code paths" (1266–1273), "Inactive backends" (1532–1537) — provenance-flavored but scope-delimiting.
- R27: 1263–1266 meta-discourse; R29: fig:set-dictionary-architecture caption carries claim.
- Cross-ref type mismatch: Lemma~\ref{prop:empty-strict-past-fibers} (1346,1418) vs prop: label.
- "row" uses: 1294,1311,1322,1344,1363,1555.
---END PARTIAL SCAN---
