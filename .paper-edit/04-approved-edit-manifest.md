# 04 — Approved Edit Manifest (post-review, pre-rewrite)

Date: 2026-09-11. Orchestrator integration of Kimi's compression map (`.paper-edit/02-compression-map.md`)
through Sol's adversarial review (`.paper-edit/03-sol-plan-review.md`, verdict REVISE:
12 APPROVE / 39 APPROVE-WITH-CONDITIONS / 9 REJECT over 60 adjudicated units).

**Integration rule:** only proposals that survived review appear below, with Sol's conditions
folded in as mandatory execution requirements. REJECTED items appear in §F only as exclusions
or deferred author decisions — they are not part of the executable plan. Claim IDs (C-xx/NC-xx)
refer to `.paper-edit/01-claim-ledger.md`; line numbers refer to the frozen source
`out/final_paper_bundle/overleaf_ready/example_paper_conference_flat.tex`
(SHA-256 `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`).

**Global invariants for every edit below:** (i) the three `\iffalse` blocks (1398–1766,
3398–3555, 3704–3761) stay untouched and inactive; (ii) vocabulary comes only from
`tab:results-glossary` — no synonyms; (iii) N-F3 verbatim-strength everywhere the four-island
frontier claim appears ("mean quality–memory frontier" + "four of ten / one of ten / rest
overlapping zero" caveat); (iv) censored cells are always "missing/not imputed", never measured
results; (v) no claim strengthening/weakening; (vi) no citation-key or `.bib` changes.

## A. Approved main-text structure (post-compression skeleton)

- **Abstract** — condensed 36→~18 lines.
- **1 Introduction** — 4 paragraphs; organization paragraph deleted.
- **2 Related Work** — one compact block; differentiation stated once, cross-ref to §3.1.
- **3 Model Overview** — 3.1 Background/Tasks (vocabulary inline + pointer to
  `tab:results-glossary`); 3.2 Executed model (equations kept, prose at definitional minimum,
  `fig:set-dictionary-architecture` kept); 3.3 Structural theory (four theorem statements
  verbatim, glosses condensed per §D below).
- **4 Results**
  - 4.1 Registered WikiText-2 Matrix and the Blur Frontier (`sec:results-sd-grid-final`;
    absorbs protocol ¶ + old 4.2 + old 4.3; keeps `fig:sd-blur-path-frontier` +
    `tab:sd-grid-final-matrix`).
  - 4.2 Fine and Coarse Group Diagnostics (old 4.4, `sec:results-group-diagnostics`).
  - 4.3 Claim Boundary and Mechanism Probes (MQAR + natural AR): **opens with the frontier
    claim-boundary preamble C-58 carrying the label `sec:results-claim-boundary`, immediately
    before the MQAR paragraphs** (Sol 3.8 minimal-safe-alternative, first option), then old
    4.6 content (`sec:results-natural-ar`).
  - 4.4 The LCA Diagnostic (`sec:results-lca-frontier`; old 4.7 + 4.8 merged; keeps
    `tab:lca-frontier` + `fig:lca-l4096-trajectories`).
  - 4.5 Updated Claim Boundary and the WikiText-2 Reverse Bridge (old 4.9,
    `sec:results-lca-claim-boundary`; its "tightens" ref at source line 1314 now correctly
    points to new §4.3's preamble).
- **5 Conclusion** — single paragraph.
- **6 Future Work** — single block (subsection headings 6.1/6.2/6.3 removed; no external refs
  exist to `sec:future-*` labels — verified zero-ref status must be re-confirmed by the editor
  before dropping them).

Retired labels with zero `\ref` sites (Kimi-verified, Sol accepted): `sec:results-all-fine-control`,
`sec:results-blur-capacity`, `sec:results-lca-task`. Checklist (`neurips_checklist.tex`) references
only appendix labels — main-text renumbering is checklist-safe.

## B. Approved DELETEs

| # | Unit (source lines) | Claim IDs | Verdict basis | Conditions |
|---|---|---|---|---|
| D-1 | Intro organization ¶ (170–175) | none | Sol 2.1 APPROVE | mechanical ref updates after mergers |
| D-2 | §3.2 roadmap display (303–313) | none (C-27 unaffected) | Sol 2.2 APPROVE | does NOT authorize removing any kept definition in 314–450 |
| D-3 | §4.1 figure-roles meta-¶ (710–721) | C-46 | Sol 2.3 APPROVE | delete its obsolete figure refs, not the figures' captions |
| D-4 | §6 duplicate sum-vs-normalized-average sentences (1829–1836, 1876–1883) | C-90, C-92 item 1 → fully represented by retained C-83 copy in new §4.5 | Sol 2.4 APPROVE-WITH-CONDITIONS | the retained copy MUST keep: P3 oracle 0.985; counting-as-sum vs normalized-softmax diagnosis; additive routing as motivated test, not predicted repair; hybrid = new architecture with separate accounting; no post-hoc revision of set-only claims; and C-82/C-87 (completed global-recipe AR null) stays represented |

## C. Approved MOVEs (floats and content relocations)

| # | Unit (source lines) | Destination | Claim IDs | Mandatory retained-evidence conditions (Kimi + Sol merged) |
|---|---|---|---|---|
| M-1 | `fig:benchmark-lm-paths` (279–290) | App E.1, joining the three sibling task diagrams | C-24, C-25, C-26, C-41, NC-29 | §3.1 prose keeps the four-task separation (C-24), separate fine/coarse banks merging only after group routing (C-25), "local refers to token-to-atom readback, not the globally causal set stacks" (NC-29); §4.1 keeps endpoint-window fiber + ≤2 candidates + candidate gathering + nonbinding top-k=16 (C-41); global recipe = all-past + dense scoring + separately stated bandwidth; candidate-fiber choice is a routing-recipe control, not a module change (C-26). **App E.1 heading/intro at 3785–3788 must be updated** (currently says the WikiText-2 diagram stays inline). Ref sites 273/622/1356 become prose pointers. |
| M-2 | `tab:mrp2-ar-hits-global-bridge` (1028–1049) | App C — **separate subsection or explicitly differentiated provenance** | C-66, C-67, C-68, NC-09, NC-11, NC-19 | Bridge-result prose absorbs the paired AR differences b0 +0.174 [0.155,0.192], b25 +0.146 [0.124,0.168], b75 +0.233 [0.213,0.254] (all intervals exclude zero) + DiDs +0.0069 [−0.0096,0.0241] / −0.0039 [−0.0228,0.0152] / +0.0178 [0.0001,0.0356]; protocol kept (3 seeds, one host, dropout disabled, all_past+dense+full routing, not pooled with `tab:mrp2-ar-hits`); "worse on both subsets" = observed means, not paired non-AR significance; proxy + internal-algorithm caveats (1059–1061) kept. **App C.1's provenance sentence (3349–3356: "eight tables … generated … none hand-typed") must be repaired** so the moved table is not swept under it. Ref site 1051 becomes appendix pointer. |
| M-3 | `fig:lca-blur-frontier` (1281–1293) | App E beside `sec:results-lca-calibration` | C-72, NC-12 | Main text keeps full selection logic: global fiber + dense scoring + full routing + prefix supervision; 3-seed L1024 sweep; b75 0.9233±0.0157; b50≈b25 0.8956–0.8974; b100 degraded; nonmonotonicity; the b25→b75 task-dependent inversion vs WikiText-2. Ref site 1120 becomes appendix pointer (appendix ref 3645 unaffected). |
| M-4 | `fig:lca-topk-bandwidth` (1295–1308) | App E beside `tab:lca-topk-bandwidth` (4153) | C-75, NC-13 | Main text keeps: 3 seeds per k at b75/L1024; monotone accuracy, no plateau; flat 2347–2408 MiB; dense [B,H,T,M] materialization as the reason; matched-budget 0.8099 vs 0.9353 control; current-implementation scope; no universal top-k-uselessness claim. Ref site 1166 becomes appendix pointer (appendix ref 3646 unaffected). |
| M-5 | Old §4.2 all-fine-control content (726–763) | merges into new §4.1 (label retired) | C-47, C-48, NC-02, NC-04, NC-05 | Keep: b0 = all-fine set control, not token attention; b25 beats b0 in mean PPL at most completed islands; memory comparisons only where both rows observed — never against the censored L4096/B4 b0 cell; L512/B16 (token-vs-set exception) and L1024/B4 (b0 best set row) are distinct, non-interchangeable exceptions; b0 Pareto statement must not make the censored boundary look measured; token-vs-set Pareto claim ≠ set-only allocation-premise test; **the L2048/B3 premise near-violation stays in main text** (Sol 3.5/4.6/4.8). |
| M-6 | Old §4.3 blur-sweep content (768–797) | merges into new §4.1 (label retired); duplicate C-51 ¶ deleted, load-bearing C-44 copy untouched | C-49, C-50, C-51, NC-01, NC-04, NC-15 | Keep: quality nonmonotone in blur; b50 = memory-saving compromise, not universal optimum; measured coefficients 1.01/0.82/0.64/0.45/0.25 vs predicted 1/0.81/0.63/0.44/0.25 exactly; measured-fit vs named-score-tensor-count distinction; L4096/B4 b50 = feasibility, not a direct PPL win. |
| M-7 | Old §4.7 LCA motivation/task (1087–1109) | merges into new §4.4 opening (label retired) | C-70, C-71, NC-10, NC-11, NC-25, NC-29 | Keep: whole-context motivation; **the supervision distinction (1091–1093): standard LM supervises every next-token position; final-token-only supervision belonged to the initial LCA calibration** (Sol 3.7/4.14); chance 0.5; L∈{1024,2048,4096}; bucketed marker count; deterministic from seed; 20,000 examples; shared within-LCA controls; "complements WikiText-2, no natural-language conclusions"; initial local failure = joint transport/training bottleneck, not candidate-fiber impossibility. |
| M-8 | Old §4.5 split (898–928) | C-58 preamble + label → new §4.3 opening; MQAR ¶s → new §4.3 | C-58, C-59, C-60, NC-01, NC-02, NC-03, NC-07, NC-08, NC-26 | **Sol 3.8 repair: C-58 content and `sec:results-claim-boundary` travel together**, immediately before MQAR; the "tightens" ref at 1314 is re-pointed accordingly. MQAR keep-list (Sol 4.12): 18 rows; all near chance incl. token; b25 0.000247; prespecified 0.90 gate; gate = interpretation license, not SOTA bar; L2048/B4 one-context-length scope; registered local recipe; no general "cannot recall" conclusion; direct all-past selection not tested. |

## D. Approved CONDENSE/MERGE groups (keep-lists as amended by Sol)

Section-level verdicts are all APPROVE-WITH-CONDITIONS; the map's §2 keep-lists stand as written
in `02-compression-map.md`, PLUS these amendments which override where they differ:

1. **Abstract (82–117)** — C-01–C-08, NC-01/04/09/14/18. Must still contain: corrected five-seed
   exact-dense scope; **mean** frontier vs both token and b0 at all four named islands; censored
   token/b0/b25 vs feasible b50 at L4096/B4; LCA global-recipe endpoint parity, −13.7%, higher
   token best-of-trajectory; both AR nulls + non-AR localization; quadratic-family nonclaim;
   task-dependent-not-universal recipe. Head-split parentheticals may drop.
2. **Introduction (121–168)** — C-09–C-15. Keep b0≠token, thin noncontextual anchor, separate
   group paths, CI caution, short-island token-favoring cases, three theory nonclaims, both recall
   nulls. "Interior at larger islands" must not become universal interior optimality.
3. **Related Work (186–220)** — C-16–C-20, guardrail 29. Five-work comparison stated once; must
   retain the five unique differentiation claims (Sol 4.3 list). No bare citation list + pointer.
4. **§3.1 (234–277)** — C-20–C-25, NC-02, NC-29. Glossary terms only; no loose synonyms ("routing
   setting", "sparsity knob", "memory efficiency" banned). Natural AR = evaluation slice; MQAR =
   binding-transport diagnostic; LCA = distributed count aggregation.
5. **§3.2 (295–469)** — C-26–C-30, NC-27, NC-28. Inlining/merging displays allowed only with
   mathematically identical expressions (Sol 4.5's 11-item list mandatory). No paraphrase may make
   router keys contextualized atoms or the anchor a token-attention bypass.
6. **§3.3 (476–594)** — C-31–C-39, NC-14. Four theorem statements verbatim. **Amendment (Sol 4.6):
   gloss keep-list MUST add the L2048/B3 within-one-CI premise violation with b25 still minimizer**
   (~one clause), and the contextual-path gloss keeps the full-span consequence (token-and-position
   predictor), not only the group-ablation license.
7. **Protocol ¶ + §4.1 (598–708)** — C-40–C-45, NC-03/04/05. Sol 4.7's 13-item retain list
   mandatory (dims/epochs/lr/disabled/readout/blur once; seeds 0–4, AR seeds 0–2; no LCA/WT2
   pooling; endpoint scanner; no smoke rows; endpoint-window/candidate-gather/nonbinding top-k=16;
   native-batch islands; censored=missing; 9/10 and 8/10 counts; both token-best islands; ≥1 exact
   PPL/VRAM pair; four-of-ten/one-of-ten caveat). N-F3 applies.
8. **§4.4 diagnostics (802–878)** — C-52–C-55, NC-06, NC-23. Sol 4.10's 11-item list mandatory
   (incl. coarse-removal "several, not all" CIs containing zero; complementarity not causation;
   coarse range ≠ long-range retrieval).
9. **Rarity/position negative control (887–896)** — C-56, NC-22. **REJECTED as a drop (Sol 4.11);
   retained.** Execution requires an evidence anchor (representative source-backed number or
   appendix table/pointer). **Author decision required**: supply anchor (audit trail: `cells.tsv`
   early/late × freq/rare columns) or approve rewording to a weaker bounded statement. The stronger
   "not an artifact" inference may not stand without the breakdown. MQAR/AR forward-pointer
   sentence (891–896) drops as planned (merged §4.3 immediately follows).
10. **§4.6 natural AR (932–1082)** — C-61–C-69, NC-06/09/10/16/19. Sol 4.13 mandatory: proxy
    caveat; 3-seed local protocol; 48,546/638,976 (7.6%); exact decomposition signs
    (Δ_all=−0.0155 = +0.0104 − 0.0259, w=0.076); all gate intervals; both ablation pairs; complete
    global recipe; no-pooling rule; paired bridge differences + all three DiDs; four-way
    cross-recipe confound → causal object is the complete routing recipe; majority-following
    ablations; recipe-robust scoped null. Wording boundaries: "consistent with" (not "shown by")
    the reverse bridge; no proof every marked target needs retrieval; no circuit-absence proof; no
    per-head interpretation.
11. **§4.8 LCA frontier (1114–1263)** — C-72–C-79, NC-12/13/15/17/18/21/24/30. Sol 4.15/4.16
    mandatory lists. **N-F1 (24910 vs 24916): NOT auto-resolved — author decision required**
    (options: verify artifact and unify, or drop the duplicate prose MiB value keeping table +
    33746 + −26.2% + admission-run caveat; no silent repair). **N-F2 (0.880→0.941 vs
    0.936±0.007):** values may coexist only with explicit object scoping (single dropout-free
    control vs three-seed L2048 one-host 0.9358±0.0067); alternative: relocate the single-control
    detail with the secondary oscillation diagnostics. Wall-clock ~7× keeps launcher-timestamp
    qualification.
12. **§4.9 updated boundary (1313–1348)** — C-80–C-84, NC-01/03/12/13/19/24. **Amendment (Sol
    4.17, REJECT→repair): item (ii) MUST carry a compact main-text numeric register:** set rows
    0.483–0.524 ≈ chance 0.5; all-past+dense top-k=16 → 0.498; full routing → 0.827; prefix
    supervision → 0.787 vs token 0.903; combined 0.936 single-seed with the 3-seed correction
    0.8956±0.0407 vs token 0.9443±0.0317 and top-k=16 0.8171±0.0114. Probes stay diagnostic, not
    matrix evidence. Reverse bridge (Sol 4.18): all eight number groups mandatory; causality at the
    complete-routing-recipe level only (fiber and score mode coupled; dropout/full-routing excluded
    as causes; two islands only; dropout-quality-neutral scoped to the named control; host-variance
    clause).
13. **Conclusion (1769–1796)** — C-85–C-87 + nonclaims per Sol 4.19.
14. **Future Work (1805–1890)** — C-88–C-92, NC-01/13/20. Keep 0.68/0.44/0.54 triple; no
    sparse-memory claim after dense scoring; no subquadratic claim for chunking/fusion; MRP-5
    "approval-gated and has not been run; no transfer result"; within-dataset-only comparisons;
    fixed-peak-VRAM protocol item.

## E. Float KEEPs (six — count corrected per Sol §5)

KEEP in main text: `fig:set-dictionary-architecture` (0.38 pp), `fig:sd-blur-path-frontier`
(0.35), `tab:sd-grid-final-matrix` (0.35, evidence floor), `tab:mrp2-ar-hits` (0.20),
`tab:lca-frontier` (0.28, evidence floor), `fig:lca-l4096-trajectories` (0.25, **R-3 rejected —
stays**). Captions of the two kept figures may be condensed per map.

## F. Excluded / deferred items (NOT in the executable plan)

- **R-3 (MOVE `fig:lca-l4096-trajectories`): REJECTED** (Sol §5) — central H7 evidence.
- **R-5 (blanket deeper sentence-level condensation): REJECTED as specified** — requires a
  sentence-level sub-map and re-review before any execution (Phase 8 material).
- **Rarity/position drop option: REJECTED** — see D-9.
- **N-F1 deliberate preservation: REJECTED** — author decision required (see D-11).
- **Variants R-1, R-2, R-4 (author-approval only, with Sol's conditions):**
  R-1 MOVE `fig:set-dictionary-architecture` → App A (+0.38 pp) — only with full code-faithful
  §3.2 retained + explicit appendix pointer;
  R-2 MOVE `fig:sd-blur-path-frontier` → App E (+0.35 pp) — matrix + direction + censoring + b50
  boundary stay;
  R-4 MOVE `tab:mrp2-ar-hits` → App C (+0.20 pp) — only with the four-row AR-NLL sentence
  (token 5.4940±0.0079; b0 5.6366±0.0582; b25 5.6311±0.0375; b100 5.9248±0.1028) + gate
  intervals + decomposition + proxy caveat in prose.
  **Naming fix:** Kimi's risk "R-4" (rarity control) is renamed **R-6** to resolve the collision
  with variant R-4 (AR-table move).
- **Sol's additional safe-savings candidates (Phase 8 material, not Phase 4):** move secondary
  oscillation-origin controls (1209–1228) → App B (+0.10–0.15); move most unexecuted MRP-5
  protocol detail (1849–1863) → appendix (+0.05–0.10); drop axis narration for appendix-only
  mechanism figures (+0.03–0.06); compact numeric register for the reverse bridge (+0.10–0.20,
  needs separate layout+semantic review). Total +0.28–0.51 pp.

## G. Corrected savings arithmetic (Sol §7.2, adopted over Kimi's §4)

- Kimi section subtotals as listed sum to **≈9.07 pp** (non-float 7.94 + floats 1.13), not the
  stated 9.9–10.6; the 0.80 pp discrepancy is unresolved. **The manifest adopts Sol's corrected
  arithmetic.**
- Recommended map landing: 21 − 9.07 ≈ **11.9 main-text pages**.
- With author-approved R-1+R-2+R-4 (+0.93): ≈ **11.0 pages** (R-3/R-5 excluded).
- With Sol's Phase-8 extras (+0.28–0.51): ≈ **10.5–10.7 pages**.
- **Residual gap to 9.0 hard target: ≈ 1.5–2.0 pages** after all currently safe actions —
  an author-level scope decision; the evidence floor (`tab:sd-grid-final-matrix`,
  `tab:lca-frontier`) is not movable (both models agree).
- The compile loop (`scripts/compile_and_count_main.py`, Docker) is the arbiter; all page
  figures above are estimates with ±15–20% calibration uncertainty on math/float-heavy units.

## H. Author decisions required at this checkpoint (before any prose rewrite)

1. Approve the manifest as a whole (A–E) for Phase 4 execution.
2. N-F1: unify 24910/24916 after artifact verification, or drop the duplicate prose value?
3. N-F2: explicit scoping words for 0.941 vs 0.936±0.007, or relocate the single-control detail?
4. D-9: provide an evidence anchor for the rarity/position control, or approve a weaker bounded
   rewording?
5. Approve/reject variants R-1, R-2, R-4 (float relocations priced +0.93 pp total)?
6. Gap policy: accept ≈10.5–11.9 projected pages pending compile, then run the Phase-8 loop
   (new narrower Kimi proposal + Sol re-review + renewed author approval) — or authorize a
   broader scope decision now?
