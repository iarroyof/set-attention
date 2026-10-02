All inputs are now read completely: 04b (authoritative directives), 04d (author reply), 04c (302 register hits), 03 (Sol's review), 04 (old manifest), and the artifact files — confirming N-F1 (admission 24910.2 vs Stage-B 24915.9 MiB, `audit/LCA_followup_20260730.md:81–84`), N-F2 (seed-0 probe best 0.9412 vs three-seed 0.9358±0.0067, per-seed bests 0.928–0.941, `audit/LCA_calibration_20260718.md:779–843`), D-9 (cells.tsv columns `early_freq/early_rare/late_freq/late_rare` present, 63 data rows), N-F4 (`collect_route_series` uses `tcrit=2.776 if n≤5`, `build_mrp1_paper_assets.py:836`), M-2 (`parse_mrp2_ar_table` at `build_mrp1_extra_tables.py:624` reads the audit with local + bridge headers), the F2 basis (`write_operating_regime_map`, :632 — currently mixing ΔPPL set−token with "GiB saved" token−set, :665–666), and the F1 sources (the architecture tikz has the two-lane computation graph with fine/coarse/anchor styles; the benchmark tikz has four pages: WikiText-2 / MQAR / natural-AR / LCA). Here is the deliverable.

---

# 02b — Revised Compression Map

**Authority:** `04b-author-directives.md` + `04d-reply-to-orchestrator.md` override the Phase-2 map and `04-approved-edit-manifest.md` wherever they differ; from 04 only global invariants i–vi, DELETEs D-1…D-4, MOVEs M-1…M-8 (retained-evidence conditions, now semantic-not-verbatim per FD-4), and §D keep-lists with Sol's amendments carry forward. Source frozen at SHA-256 `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`. The three `\iffalse` blocks (1398–1766, 3398–3555, 3704–3761) stay untouched and inactive; nothing below reactivates them. No prose, figure, or table is rewritten by this document: F1/F2 and the FD-6 table regeneration are **specified** here and produced only after plan approval. Claim IDs refer to `01-claim-ledger.md`; vocabulary follows `tab:results-glossary` plus V-1 ("anchor–span readout"). Action REGISTER-REWRITE = rewrite in finished-study reader register per AD-2 without changing claim content or strength; it never changes a number, a qualifier, or math content.

**Global mechanics noted once:** (a) section mergers retire labels `sec:results-all-fine-control`, `sec:results-blur-capacity`, `sec:results-lca-task` (zero `\ref` sites, verified in Phase 2); `sec:results-claim-boundary` (sole ref at 1314) and `sec:results-lca-claim-boundary` (sole ref at 1869) retire because AD-1 removes claim-boundary sections and both referencing sentences are themselves removed as campaign narration (R1/R4) — the editor re-verifies zero-ref status before dropping; (b) `neurips_checklist.tex` references only appendix labels (verified), and its Limitations justification **must be re-pointed to §6** (AD-1 rule); (c) non-rendering LaTeX comments (3–9, 178–185, 881–886, 1870–1875) may be dropped as their referenced actions land — the five PROOFREAD comments are resolved as follows: 178–185 → §2 condensation (§2 below), 881–886 → D-9 anchored control, 1870–1875 → D-4/S-3 deletion, 3979–3984 and 3839–3845 → appendix-internal, resolved by the N-F2 scoping and by leaving the glossary in place; (d) all page figures are design allocations — `scripts/compile_and_count_main.py` (Docker) decides.

## 1. AD-1 skeleton with page budget ≤ 8.7

The author's AD-1 budget sums to 8.95. Binding requirement: propose cuts of ≈0.3 pages inside it (author's candidates: Theory interpretations, Related Work, Setup/Model overlap). My cuts, exactly those three candidates:

1. **Theory interpretations (§4): 0.80 → 0.65 (−0.15).** AD-1 already specifies "four results, each with a one-sentence interpretation." Four theorem statements (~0.42 pp incl. displays) + four one-sentence glosses + one scope sentence ≈ 0.65; the longer interpretive material (slope intuition, complementarity reading) lives at the results sites (§5.2/§5.3). Sol's 4.6 amendment is retained inside the one-sentence glosses (L2048/B3 near-violation clause; full-span consequence).
2. **Related Work (§2): 0.45 → 0.35 (−0.10).** The five-work differentiation stated once in ~10 lines; the dense-branch evidence-scope sentence folded into the final sentence.
3. **Setup/Model overlap: §5.1 Setup 0.45 → 0.40 and §3 Model 1.40 → 1.35 (−0.10 total).** Config constants (D=384, d_ff=1536, K=6, H=8, ten epochs, lr 1e-4, disabled components) stated **once**, in §5.1's protocol paragraph; §3 keeps only architecture and equations; the b0–b100 row naming with head splits appears once (§5.1), with §3 defining only the blur allocation b$q$ as coarse-head fraction.

Arithmetic: 8.95 − 0.15 − 0.10 − 0.10 = **8.60**.

| AD-1 section | content | allocation (pp) |
|---|---|---|
| Title block + Abstract | one paragraph, ≤200 words (source: 336); R6 register | 0.60 |
| 1 Introduction | problem, idea, findings in plain language; 3–4-item contributions list; references F1; the single retained literal guard "exact dense set attention remains quadratic in the number of atoms" | 0.90 |
| 2 Related Work | five-work differentiation once; not recurrent/external-memory; evidence-scope sentence | 0.35 |
| 3 Multiresolution Set-Dictionary Attention | `\paragraph{}` run-ins (building blocks; banks and candidate fibers; pooling; set stacks; routing; anchor–span readout); all model equations except the deleted roadmap display; **F1**; V-1 term defined here | 1.35 |
| 4 Structural Properties | four theorems with one-sentence interpretations; proofs pointed to App B; scope sentence | 0.65 |
| 5 Experiments — 5.1 Setup | tasks, protocol ("prespecified" defined here), metrics, row/island naming, statistical conventions (incl. the t-interval convention after FD-6), what was fixed in advance | 0.40 |
| 5.2 Quality–memory frontier on WikiText-2 | **F2**; N-F3 wording; ≥1 exact PPL/VRAM pair with uncertainty in GiB; all-fine comparison; blur sweep; coefficient fit; feasibility boundary; B16 sentence | 1.50 |
| 5.3 What the fine and coarse groups learn | routing diagnostics, route removal (post-FD-6 wording), rarity/position control (D-9 anchored) | 0.50 |
| 5.4 Associative-recall probes | MQAR null; natural AR local; global bridge; ≈0.5 pp per S-1; tables and gate formula in appendix | 0.50 |
| 5.5 Long-context aggregation and task-dependent routing | LCA task+motivation; S-5 calibration sentence; b75 selection; **tab:lca-frontier** (KEEP); frontier patterns; S-2 estimator paragraph; dropout-free L=4096; S-4 reverse-bridge register | 1.30 |
| 6 Discussion and Conclusion | consolidated Limitations paragraph (R3); 2–4 future-direction sentences (S-3); short conclusion (§7 merged in under page pressure, AD-1-sanctioned) | 0.55 |
| **Sum** | | **8.60 ≤ 8.70** |

The sum is 0.60+0.90+0.35+1.35+0.65+0.40+1.50+0.50+0.50+1.30+0.55 = **8.60**, satisfying ≤8.7 with 0.10 slack to the safety target and 0.40 to the hard 9.0 limit. No subsection is shorter than ~1/3 page (shortest: §2 at 0.35, 5.1 at 0.40); no heading's only function is claim control (both claim-boundary sections and the Future Work section are gone). §4 may merge into §3 as its final part only under the §7 overage protocol. Related Work stays before §3 (standard flow; zero cost difference).

## 2. Paragraph-level map for EVERY active source unit

Every paragraph/display/float of source lines 61–1891 (the `\iffalse` block 1398–1766 excluded and untouched). Register normalization per §3 applies to every retained prose unit; the action below is the structural one. Binding retained-evidence conditions are cited by their 04/Sol/04b identifiers.

### Title and front matter

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| Title block + `\maketitle` (56–64) | KEEP | top | — | title unchanged |
| Header comment (3–9) | DELETE | — | — | internal evidence-state note; no render |
| Abstract (82–117) | CONDENSE | Abstract | C-01…C-08; NC-01, NC-04, NC-09, NC-14, NC-18 | ≤200 words (R6); no row keys, island tuples, or code literals (V-1: "anchor–span readout" or plain "span residual"); keeps: five-seed WikiText-2 scope; **mean** quality–memory frontier vs token and b0 at the larger tested islands; memory boundary with token/b0/b25 exceeding the limit and b50 trainable; LCA endpoint parity at −13.7% with token's best-of-trajectory higher; both-recipe AR null with non-AR localization; constant-factor-inside-quadratic framing; task dependence (04 §D.1 list) |

### 1 Introduction (119–175)

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| ¶1 (121–130) question framing | REGISTER-REWRITE | §1 ¶1 | C-09; NC-01 | R2: drop "The question is not whether… it does not"; positive: pooled-atom exact-dense allocation question + the single literal quadratic guard |
| ¶2 (132–141) two resolutions, thin anchor, endpoints | CONDENSE | §1 ¶2 | C-10; NC-02, NC-28 | R7: define row keys at first use ("the all-fine endpoint b0, the all-coarse endpoint b100, and interior mixtures b25/b50/b75"); positive "b0, the all-fine set model" (04b §3 example) |
| ¶3 (143–154) main result + boundary | CONDENSE | §1 ¶3 | C-11, C-12; NC-03, NC-04, NC-05 | plain-language findings; islands named only in §5.2; keep CI caution in plain words and "shorter islands still favor dense token attention"; N-F3 framing |
| ¶4 (156–168) theory + nulls | CONDENSE | §1 ¶4 + contributions list (3–4 items) | C-13, C-14, C-15; NC-14 | AD-1: contributions list added; theory = "structural and conditional results" (positive), both recall nulls one sentence each |
| ¶5 (170–175) organization | DELETE | — | none | D-1 (04 §B, unchanged) |

### 2 Related Work (177–221)

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| PROOFREAD comment (178–185) | DELETE | — | — | executed by the next row |
| ¶1–¶4 (186–220) | CONDENSE | §2 (one block, ~10 lines) | C-16, C-17, C-18, C-19, C-20; guardrail 29 | five-work differentiation stated once, cross-referencing §3 (implements the PROOFREAD comment); Sol 4.3's five unique claims retained; R3-positive: "the model is a single exact-dense forward pass over causal atoms"; "all reported evidence uses the dense multiresolution branch" (carries the provenance scope; inactive variants named only in App B code correspondence) |

### 3.1 Background and tasks (231–291) — redistributed to §3 and §5.1

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| ¶1a (234–247) inherited concepts + specialization | CONDENSE | §3 ¶"Building blocks" | C-20 | 3 sentences; positive specialization statement (local position-aware pooling; learned query-dependent probability readback) |
| ¶1b (247–260) vocabulary + metrics + Pareto rule | CONDENSE | §3 ¶"Routing vocabulary" (fiber/bandwidth/score mode/blur) and §5.1 (metrics, Pareto-better/matched-quality tradeoff) | C-21, C-22, C-23 | R7: compact inline definitions stay in main text; the glossary table is **not** moved (AD-2 R7); V-1 glossary row added there (appendix edit) |
| ¶2 (264–277) four tasks + figure pointer | MERGE | §5.1 tasks paragraph | C-24; NC-10, NC-25 | task-separation sentence kept (MQAR = exact key–value binding transport; natural AR = evaluation slice of trained checkpoints; LCA = distributed count aggregation); figure pointer dies with M-1 (F1 panel (c) covers supervision) |
| `fig:benchmark-lm-paths` (279–290) | MOVE | App E.1, unchanged, joining the three sibling task diagrams | C-24, C-25; NC-29 | M-1 conditions (four-task separation, merge-after-group-routing, "local = token-to-atom readback, globally causal set stacks" — the clause transfers to §3's fiber paragraph and F1's caption); **App E.1 heading/intro at 3785–3788 must be updated** (currently says the WikiText-2 diagram stays inline); ref sites 273/622/1356 become prose pointers |

### 3.2 Executed model (292–471) — becomes §3's equation core

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| Config ¶ (295–302) | MERGE | §3 opening ¶ + §5.1 protocol | C-26 | R5: code literals → App A code correspondence; positive: "candidate-fiber choice is a routing-recipe control that leaves the modules and equations unchanged"; config constants stated once in §5.1 |
| Roadmap display (303–313) | DELETE | — | none | D-2 + AD-4 (stage labels appear only as worded labels in F1) |
| Group set/topology ¶ (314–323) | CONDENSE | §3 ¶"Banks and head allocation" | C-27, C-30 | head partition + blur = coarse-head fraction defined here; b0–b100 row names land in §5.1 |
| Token-state ¶ + `eq:main-token-state` (325–332) | CONDENSE | §3 | C-27 | inline the equation; "the token MLP is disabled in all reported runs" (R5); thin-anchor fact kept (Thm-1 precondition) |
| Bank ¶ + `eq:main-bank`/`eq:main-bank-set` (333–348) | CONDENSE | §3 | C-27 | merge the two displays into one (mathematically identical; labels unreferenced — verified) |
| Fiber ¶ + `eq:main-strict-past-candidates` (349–357) | CONDENSE | §3 | C-27; NC-11, NC-29 | keep the endpoint-window display; global fiber inline; positive scope: "the global candidate fiber appears only in the LCA diagnostic and the reverse bridge (§5.5)"; NC-29 clause lands here |
| Pooling ¶ + `eq:main-pooling` (359–374) | CONDENSE | §3 | C-27 | keep the pooled-expectation display; soft-trimmed Boltzmann rule named; gate/quantile formulas stay in App A; trimming gate in words (AD-3 `r`-collision fix, §4 below) |
| Set-stack ¶ + `eq:main-set-score`/`eq:main-set-dense` (375–393) | CONDENSE | §3 | C-27, C-19 | keep the score display (head index renamed per §4); `SetDense = softmax(A)V` inlined; positive backend sentence ("the exact dense backend is the only backend used by any reported row"); inactive backends named only in App A/B |
| Router ¶ + `eq:main-router-score`/`eq:main-routing-probs` (395–419) | CONDENSE | §3 | C-27, C-28; NC-27 | both displays KEEP (referenced at 407–408); pre-stack-key / post-stack-value fact kept; empty fiber → zero routed vector |
| Routed/span ¶ + `eq:main-routed-head`/`eq:set-dictionary-span` (420–435) | CONDENSE | §3 | C-27 | merge into one display; W_o identity-when-D_set=D clause |
| Readout ¶ + `eq:main-anchor-span` (437–450) | CONDENSE | §3 ¶"anchor–span readout" | C-29; NC-28 | **V-1: "anchor–span readout" defined here, once**; keep the display (probability renamed per §4), "all dependence on x_{<t} reaches the logits through the routed span" (positive form of the no-token-tower fact), CE-only loss, span-ablation hook |
| `fig:set-dictionary-architecture` (452–464) | MOVE | App A (`sec:model-objects`), unchanged | C-01, C-27, C-29 | AD-4: replaced in main text by F1 (FD-3); zero `\ref` sites (verified) |
| Blur-fraction ¶ (466–469) | MERGE | §3 topology ¶ (definition) + §5.1 (row names/head splits) | C-30 | one statement of each |

### 3.3 Structural theory (473–594) — becomes §4

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| Scope ¶ (476–495) | CONDENSE | §4 opening (2 sentences) | C-39; NC-14 | positive: "four results, all structural or conditional; proofs and supporting statements in App B"; the four-way theory nonclaim consolidates in §6 (R3 amendment) |
| `thm:main-contextual-path-factorization` + gloss (497–513) | KEEP (statement verbatim) + CONDENSE (gloss → one sentence) | §4 | C-31, C-32 | Sol 4.6: the one-sentence gloss keeps **both** the group-ablation license and the full-span consequence (token-and-position predictor); kernel caveat stays in the statement |
| `thm:main-multigroup-routing-capacity` + gloss (515–533) | KEEP + CONDENSE | §4 | C-33, C-34 | gloss: block-diagonal rank, ceilings 2 (endpoints) / 4 (mixed rows), cannot distinguish b25/b50/b75 |
| `thm:main-exact-dense-memory-coefficient` + gloss (535–579) | KEEP (statement, incl. both count equations, both coefficient equations, named-tensors-not-total-VRAM clause, local-gather linear clause) + CONDENSE (gloss → 2 sentences) | §4 | C-35, C-36; NC-15, NC-01 | gloss keeps: measured matrix follows the quadratic coefficient within 0.015 per row (pointer to `tab:vram-quadratic-law`, appendix); bank-step asymmetry ratio 2.4–2.6 in every L≥1024 island with a complete blur chain (pointer to `tab:vram-bank-steps`, appendix) |
| `thm:main-conditional-interior-allocation` + gloss (581–594) | KEEP + CONDENSE | §4 | C-37, C-38 | gloss keeps: premises hold on 8 of 10 token-comparable islands with b25 the minimizer; fail at L1024/B4; **violated within one confidence interval at L2048/B3 with b25 still minimizer (Sol 4.6 amendment, mandatory)**; the minimizer is an empirical question (positive form of "does not say which interior row wins"); gains renamed Γ(n) per §4 |

### 4 Results (595–1397) — becomes §5

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| Protocol ¶ (598–613) | REGISTER-REWRITE | §5.1 | C-40, C-41(part); NC-11 | R1: "**prespecified**" defined once here (grid, MQAR gate, AR mechanism gate, seeds, stopping rules fixed before launch), then the adjective is dropped; finished-study voice ("every populated cell is a full-data, five-seed run that reached its training endpoint" — replaces scanner/smoke-row process language); config constants land here; no-LCA/WikiText-2-pooling rule kept verbatim-strength |
| 4.1 intro ¶ (618–633) | CONDENSE | §5.2 opening | C-41; NC-04 | keeps: local panel (endpoint-window fiber, ≤2 candidates, gathered scoring, nonbinding top-k=16); native-batch islands separated because batch changes optimization and the feasibility boundary; **"censored" defined at first main-text use** (R7): rows that exceed the memory limit are missing rather than imputed (invariant iv); ten token-comparable islands + the L4096/B4 boundary |
| `fig:sd-blur-path-frontier` (635–649) | MOVE | App E (with `fig:sd-operating-regime-map`), unchanged | C-42, C-43, C-44 | FD-2: superseded in main text by F2 |
| `tab:sd-grid-final-matrix` (652) | MOVE | App C.1 (`app:current-model-evidence-tables`) | C-03, C-04, C-42, C-44, C-47, C-50 | FD-2: the full ±/CI register lives here in the appendix; **App C.1 provenance sentence (3349–3356) must be repaired** to name its source (cells.tsv) and the two AR tables' source (M-2 resolution, below) |
| **F2 (new float)** | KEEP (specify only) | §5.2 | carries C-03, C-04, C-42, C-44, C-45 visually | full spec in §5 below; produced only after plan approval |
| Pattern 1 ¶ (654–675) | CONDENSE | §5.2 | C-42; NC-03, NC-05 | keeps: 9-of-10 best-set + 8-of-10 best-overall counts; both token-best islands named (L512/B16, L1024/B4); **≥1 exact PPL/VRAM pair with uncertainty in GiB** (e.g., L2048/B4: b25 916.4±27.1 PPL and 17.7 GiB vs token 942.8±15.6 and 18.2 GiB — exact MiB→GiB conversions 18117/1024→17.7, 18633/1024→18.2, matching the appendix table); **N-F3 wording verbatim-strength** ("mean quality–memory frontier"; paired b25−token difference excludes zero for b25 on four of ten islands, token on one, the rest overlap zero; pointer to `tab:paired-b25-token`, appendix) |
| Pattern 2 ¶ (677–686) | CONDENSE | §5.2 | C-43; NC-01 | positive: "b100 marks the low-memory, high-PPL end of the path, hundreds of PPL above the interior rows in every island"; dense-backend clause kept |
| Pattern 3 ¶ (688–696) | CONDENSE | §5.2 | C-44; NC-04 | R3-positive (04b's own example): "a feasibility result: at this island token, b0, and b25 exceed the memory limit while b50 trains at 893.2±39.3 PPL and 40.4 GiB" (41387/1024→40.4); the multiresolution-allocation prediction sentence kept |
| Pattern 4 ¶ (698–708) | MERGE | §5.2 (into Pattern 1's qualifier) | C-45 | keeps: b25 also best at L512/B3, L1024/B3, L512/B4; batch and context are not interchangeable memory controls; **the FD-2 B16 sentence**: token is the best-quality row and on the Pareto front at L512/B16; b25 is still the best set row there |
| Figure-roles ¶ (710–721) | DELETE | — | C-46 | D-3 (04 §B, unchanged) |
| 4.2 ¶1 (726–745) | MERGE | §5.2 | C-47; NC-02 | keeps: "b0, the all-fine set model, is the high-resolution control"; b25 beats b0 in mean PPL at most completed islands and is cheaper from L=2048 upward; one representative pair; the two exceptions named distinctly (L512/B16 token-vs-set vs L1024/B4 b0-best-set); **no memory comparison against the censored L4096/B4 b0 cell (Sol 3.5)**; "the useful blur allocation is usually interior" |
| 4.2 ¶2 (747–763) | MERGE | §5.2 | C-48 | **DELETE the reviewer hypotheticals** ("If b0 were… If b100 were… neither", R2/R4); keeps: b0 is Pareto-dominated in every island; token on the front only at L512/B16 and L1024/B4 (phrased so the censored boundary never looks measured, Sol 3.5); token-vs-set Pareto ≠ set-only allocation premise; premise holds at L512/B16, fails at L1024/B4, **and is violated within one confidence interval at L2048/B3 with b25 still minimizer (Sol amendment)** |
| 4.3 ¶1 (768–787) | MERGE | §5.2 | C-49, C-50; NC-15 | keeps: quality non-monotone in blur; b50 the memory-saving compromise; b75/b100 the quality-degraded side; **both coefficient vectors exactly** (measured 1.01/0.82/0.64/0.45/0.25 vs predicted 1/0.81/0.63/0.44/0.25); the fit concerns measured peak-VRAM quadratic coefficients whereas Theorem 3 counts named score tensors; "the whole blur path differs from token attention in the quadratic term alone" |
| 4.3 ¶2 (789–797) | DELETE | — | C-51 | duplicate of C-44 (M-6); one pointer clause in the Pattern-3 sentence |
| 4.4 diagnostics ¶ (802–841) | CONDENSE | §5.3 (~14 lines) | C-52, C-53; NC-23 | **AD-4: the appendix-figure axis/encoding narration (803–812) is deleted** — the figure is cited for the finding only; keeps Sol 4.10's list: sub-token-to-one-token fine effective range vs ≈3-token coarse range; fine newer-atom mass 0.63–0.69 (b0) vs 0.83–0.88 (mixed rows); b25 coarse mass 0.50–0.51 within 0.01 of the uniform two-atom average; 53/53 consistency checks (binary-entropy/top-1 inequalities stated in words — §4 notation rule); labels correspond to learned routing behavior; co-occurrence-not-causation clause (NC-23) |
| 4.4 route-removal ¶ (844–860) | CONDENSE | §5.3 (~9 lines) | C-54; NC-06 | keeps: route-removal cost definition (ΔNLL with \mathrm{remove} subscript, §4); b25 fine-removal 2.9–3.2 nats; coarse-removal near zero with **"several" intervals containing zero — re-verified after the FD-6 t-interval regeneration (N-F4)**; fine-removal falls ≈4.0 (b0) → 1.0–1.3 (b75); coarse-removal rises; complementarity reading with the "adding a small coarse group still improves b25 over b0" half; **FD-5: no L-ordered route-removal trend is added anywhere** |
| 4.4 mechanism-allocation ¶ (861–878) | CONDENSE | §5.3 (~3 lines) | C-55; NC-06 | **AD-4: axis narration (862–876) deleted**; keeps only the finding: the coarse stream remains a minor predictive carrier through the mixed region, so the memory gain is not obtained by making it dominant (positive phrasing allowed); the L512/B16 placement note is figure-production detail and leaves the main text |
| 4.4 rarity/position ¶ + comment (881–896) | CONDENSE | §5.3 (~4 lines) | C-56; NC-22 | **D-9 resolution (binding)**: keep the control, anchored with one sentence carrying the cells.tsv numbers — rare/frequent loss ratio ≥2.64; early−late difference ≤0.075 (frequent) and ≤0.269 (rare); b25<b0 in the frequent bucket at 10/10 islands in both halves; rare-bucket sign mixed (b25 worse than token and b0 at L1024 and L3584); cell means, no bucket-level intervals; wording stays descriptive ("does not appear to be driven by rare-token or late-context positions"); the MQAR/AR forward-pointer sentence (891–896) drops (§5.4 follows); comment 881–886 resolved |
| 4.5 preamble (901–907) | MERGE | §5.2 closing sentence + §6 Limitations | C-58; NC-01, NC-02, NC-03, NC-07 | positive scope sentence at §5.2 ("the matrix supports a mean frontier improvement at the larger fully comparable islands and a feasibility extension at L4096/B4"); the four stronger-claims-not-established content consolidates in §6 (R3 amendment; Sol 3.8's label concern is moot — the label and its only ref are both retired) |
| 4.5 MQAR ¶s (907–927) | CONDENSE | §5.4 opening (~6 lines) | C-59, C-60; NC-08, NC-26 | S-1 register: 18 primary rows, all near chance **including token**; b25 mean query accuracy 0.000247 vs the prespecified 0.90 gate; the gate decides whether group ablations may be read as recall specialization (not a state-of-the-art target); one synthetic context length (L=2048, batch 4) so it tests the blur ordering on a controlled recall task, not its scaling with context length; b25 best set row by loss and less peak VRAM than token and b0; direct all-past atom selection not tested (one clause); table stays appendix (`tab:mqar-prototype-comparison`) |
| 4.6 AR definition ¶ (932–938) | CONDENSE | §5.4 (~3 lines) | C-61; NC-09 | proxy caveat mandatory (Sol 4.13): "a repeated-bigram retrieval proxy; we do not claim every marked target requires long-range retrieval" |
| 4.6 protocol ¶ (940–953) | CONDENSE | §5.4 (~3 lines) | C-62 | full WikiText-2, L=2048, B=4, seeds 0,1,2, local-candidate-fiber recipe, final checkpoints of token/b0/b25/b100; 48,546 of 638,976 targets (7.6%) are AR targets; the evaluator partitions NLL after the routed span has produced logits; figure pointer → appendix |
| `tab:mrp2-ar-hits` (955–973) | MOVE | App C.1 | C-63 | AD-4 move list; **numbers carried in prose (04 §F R-4 conditions, now binding)**: AR NLL token 5.4940±0.0079, b0 5.6366±0.0582, b25 5.6311±0.0375, b100 5.9248±0.1028 + gate intervals + exact decomposition + proxy caveat; **provenance**: name `audit/MRP_2_natural_ar_hits.md` in App C.1's repaired provenance sentence (M-2 resolution; `parse_mrp2_ar_table` already parses it) |
| 4.6 local-result ¶ (975–985) | CONDENSE | §5.4 (~4 lines) | C-63; NC-16 | keeps: token lowest AR NLL on every seed (with the four means above); b25≈b0 on AR, b100 clearly worse; b25 lowest non-AR and all-target; **exact decomposition: −0.0155 = +0.0104 (AR) − 0.0259 (non-AR) at a 7.6% AR share** (AR share in words — §4 `w`-collision fix); pointers to `rem:ar-decomposition`/`tab:ar-decomposition` (appendix) |
| 4.6 gate ¶ (987–1005) | CONDENSE | §5.4 (~3 lines) | C-64 | S-1: **gate formula → appendix**; main text keeps the three bootstrap outcomes: b25−b0 AR difference −0.0054 [−0.0219, 0.0101] (crosses zero), DiD +0.0230 [0.0077, 0.0375]; vs b100 AR −0.2937 [−0.3127, −0.2749], DiD +0.0944 [0.0766, 0.1118]; "the prespecified mechanism gate fails: the result is null for b25 associative-recall specialization" |
| 4.6 group-ablation ¶ (1007–1015) | CONDENSE | §5.4 (~2 lines) | C-65 | +3.53 (fine removed) vs +0.33 (coarse removed) on AR targets; +2.91 vs +0.17 on non-AR; dependence not AR-specific |
| 4.6 bridge protocol ¶ (1019–1027) | CONDENSE | §5.4 (~2 lines) | C-66; NC-11 | complete recipe named in glossary terms: global candidate fiber + dense scoring + full routing, dropout disabled; 12 rows, one host, same ten epochs and seeds 0,1,2; **not pooled** with the local evaluation |
| `tab:mrp2-ar-hits-global-bridge` (1028–1049) | MOVE | App C.1 | C-67 | M-2 conditions + resolution (audit file named in the repaired provenance sentence); ref site 1051 becomes an appendix pointer |
| 4.6 bridge-result ¶ (1051–1061) | CONDENSE | §5.4 (~4 lines) | C-67; NC-09 | keeps: paired AR differences vs token b0 +0.174 [0.155, 0.192], b25 +0.146 [0.124, 0.168], b75 +0.233 [0.213, 0.254], all intervals excluding zero; the three DiDs (+0.0069 [−0.0096, 0.0241]; −0.0039 [−0.0228, 0.0152]; +0.0178 [0.0001, 0.0356]); "worse on both subsets" = observed means, not paired non-AR significance (Sol M-2 condition); b0/b25 uniformly worse, b75 at most a small additional AR penalty; both caveats (rules out a hidden set-specific AR advantage; does not prove targets required retrieval or identify the internal algorithm — second half may consolidate in §6) |
| 4.6 cross-recipe ¶ (1063–1072) | CONDENSE | §5.4 (~3 lines) | C-68; NC-19 | keeps: global-minus-local AR +0.0718 [0.0457, 0.0977] (b0) and +0.0495 [0.0203, 0.0775] (b25); **the causal object is the complete routing recipe, not the candidate fiber alone (Sol 4.18)**; DiD −0.1708 [−0.1949, −0.1477]: non-AR degrades more; "consistent with" (not "shown by") the §5.5 reverse bridge; not evidence that global readback improves AR targets |
| 4.6 verdict ¶ (1074–1082) | CONDENSE | §5.4 (~3 lines) | C-69; NC-06, NC-10 | keeps: majority-following ablations (b25: +3.85 fine vs +0.38 coarse; b75: +3.42 coarse vs +0.60 fine); allocation dependence — no per-head or dedicated-retrieval-circuit reading; the recipe-robust scoped null; global aggregation and associative-recall specialization dissociate (positive form allowed) |
| 4.7 motivation + task (1084–1110) | CONDENSE | §5.5 opening (~7 lines) | C-70, C-71; NC-11, NC-25, NC-29 | keeps Sol 3.7's mandatory list: whole-context motivation ("perplexity is dominated by local context, so a global-aggregation failure would be invisible in it"); **the supervision distinction (1091–1093): standard LM supervises every next-token position; final-token-only supervision belonged to the initial LCA calibration**; task definition (L∈{1024,2048,4096}, marker tokens, bucketed count, binary bucket chance 0.5, deterministic from the seed, 20,000 examples, shared data/supervision/architecture/update budget); positive scope: "LCA complements the WikiText-2 matrix; we use it as a controlled diagnostic and draw no natural-language conclusions from it" |
| 4.8 b75-selection ¶ (1114–1124) | CONDENSE | §5.5 (~5 lines) | C-72; NC-12 | M-3 keep-list: global candidate fiber + dense scoring + full routing + prefix supervision; three-seed L=1024 sweep, quality non-monotone in blur: b75 0.9233±0.0157 above b50 ≈ b25 (0.8956–0.8974) above b100; coarse atoms shrink the quadratic score tensor and pool wider spans; **the task-dependent inversion** (b25 optimum on WikiText-2, b75 on LCA) |
| `tab:lca-frontier` (1126) | KEEP | §5.5 | C-73, C-74, C-77, C-79 | evidence floor; unchanged; endpoint and best-of-trajectory columns stay (FD-1) |
| 4.8 pattern 1 ¶ (1128–1140) | CONDENSE | §5.5 (~6 lines) | C-73 | keeps: −12.5% / −21.1% / −26.2% growth with context length; Theorem-3-made-concrete sentence; token peaks at 33746 MiB, above a 24 GB GPU, while b75 at **24916 MiB** nearly fits — **N-F1 resolution: 24916 only; the admission-run parenthetical is dropped** (04b §1); host naming → App C compute; the tie to the censored L4096/B4 WikiText-2 boundary kept |
| 4.8 pattern 2 ¶ (1142–1160) | CONDENSE | §5.5 (~7 lines) | C-74; NC-24 | keeps: L=1024 pair (0.9233±0.0157 vs 0.9443±0.0317, within seed variation); L=2048 budget confound (0.8158 at 2000 updates → 0.9353 at 4000; three-seed 0.9078±0.0368 vs token 0.9438 saturated); **matched-quality tradeoff, not an axis-wise Pareto win** (glossary term); seed sd 0.037 vs 0.007; **host caveat as one clause** (R1 permission): the three b75 seeds were split across two hosts and a same-seed cross-host rerun differs by ≈0.06; token L-insensitivity (0.9443/0.9438/0.9407) |
| 4.8 pattern 3 ¶ (1162–1172) | CONDENSE | §5.5 (~5 lines) | C-75; NC-13 | M-4 keep-list: three seeds per bandwidth at b75/L=1024; monotone accuracy with no plateau; flat 2347–2408 MiB because dense scoring materializes the [B,H,L,M] score tensor regardless of k (T→L notation fix, §4); matched-budget L=2048 control 0.8099 (top-k=256) vs 0.9353 (full routing); scoped to the current dense-score implementation; the "sparsity would have to move into scoring itself" clause consolidates to §6 |
| 4.8 L=4096 correction ¶ (1175–1236) | CONDENSE | §5.5 (~9 lines) | C-76, C-77; NC-17, NC-21 | **S-2 (binding)**: keep (a) one sentence on why best-of-trajectory is reported next to the endpoint — endpoint-only evaluation at L=4096 initially suggested overfitting (0.8382 at 4000 → 0.7570 at 8000 updates with validation loss 0.348→0.896), but periodic validation shows the signal oscillates with amplitude ≈0.15 throughout training (b75 0.61–0.93; token 0.825–0.971), so a single endpoint is a phase sample, not a trend; (b) the with-dropout frontier numbers (b75 0.9222±0.0085 best / 0.9077±0.0191 endpoint vs token 0.9702±0.0010 / 0.9344±0.0276, at −26.2%); (c) the tradeoff-not-parity wording (NC-17, positive); **move to appendix** (App B limitations / App E research history, both already carrying versions): the bitwise replication checks, class-boundary swings (+0.74), loss correlations (−0.6 to −0.9), cosine-LR control, seed-swap control, **the single-seed dropout probe (0.880→0.941, seed 0 — N-F2)**, and second-epoch order sensitivity; NC-21 ("measured account, no derivation") → §6 |
| 4.8 dropout-free ¶ (1238–1263) | CONDENSE | §5.5 (~7 lines) | C-79; NC-18 | S-2 keep-list: **0.9448±0.0029 vs 0.9461±0.0315 endpoint parity at −13.7% peak VRAM** (17925 vs 20766 MiB — MiB kept here to match `tab:lca-frontier`); endpoint variance ±0.003 vs ±0.019 (tenfold lower; every set seed ends at its own best); token still oscillates at update 8000 (seed-2 endpoint 0.9114 vs best 0.9636); **token retains the higher best-of-trajectory 0.9680±0.0046 vs 0.9448, requiring checkpoint selection**; the −38.5% (token) vs −28.1% (set) dropout-buffer decomposition **as one clause**; structural edge grows −7.5% (L=2048) → −13.7% (L=4096); budget-not-model binding constraint; **N-F2 resolution**: any L=2048 dropout-free motivation cites the three-seed **0.936±0.007** and identifies the 0.880 with-dropout comparison value as a single-seed control (04b §1) |
| `fig:lca-l4096-trajectories` (1265–1279) | MOVE | App E (LCA region, beside `sec:results-lca-calibration`), caption traveling with it | C-76, C-77, C-79 | **FD-1 (approved; reverses Sol's R-3)**: `tab:lca-frontier` keeps endpoint and best-of-trajectory; the S-2 sentence carries the estimator justification in main text |
| `fig:lca-blur-frontier` (1281–1293) | MOVE | App E (LCA region) | C-72 | M-3 conditions; ref site 1120 becomes an appendix pointer |
| `fig:lca-topk-bandwidth` (1295–1308) | MOVE | App E beside `tab:lca-topk-bandwidth` (4153) | C-75 | M-4 conditions; ref site 1166 becomes an appendix pointer |
| 4.9 items (i)–(iv) ¶ (1313–1335) | DELETE (as a unit; content redistributed) | — | C-80; NC-01, NC-03, NC-13 | AD-1: no claim-boundary sections. Redistribution: (i) and (iii) are numeric summaries already carried at the §5.5 results (point-of-result register per R1/R6) — nothing is lost; (ii) → the S-5 calibration sentence in §5.5 (next row); (iv) nonclaim list → §6 Limitations consolidation |
| 4.9 sufficiency + AR-bridge sentences (1337–1341) | MERGE | §6 Limitations (budget-sufficiency scope clause) | C-81, C-82 | C-82's content also remains at the §5.4 verdict |
| 4.9 counting/additive ¶ (1341–1348) | MERGE | §6 future directions | C-83 | **the unique main-text copy** (D-4 conditions, binding): counting is a sum while softmax routing computes a normalized average; the oracle-with-count-feature result **0.985** shows the task is solvable once the count is represented (stated once, no internal "P3" ID); an additive-routing variant is a motivated aggregation-operator test, **not** a predicted repair for selective retrieval; any hybrid linear+sparse-retrieval branch is a new architecture with separate memory accounting and does not revise the set-only claims |
| 4.9 reverse-bridge ¶ (1350–1396) | CONDENSE | §5.5 (~9 lines) | C-84; NC-12, NC-19, NC-24 | **S-4 compact numeric register (binding)**: L512/B16 (three seeds) b25 861.6±24.2→1070.9±39.2 (+24%), b75 972.4±27.7→1155.5±70.7 (+19%); L3584/B3 (five seeds) b25 893.5±26.8→1125.7±46.0 (+26%), b75 1006.4±26.9→1120.5±28.7 (+11%); token nearly unchanged (990.6±15.0, +4.8%); train perplexity degrades alongside validation; dropout restoration 1125.0±42.5 with +31% peak memory (dropout quality-neutral for the set row here); top-k=16 with the global candidate fiber 1209.3±86.7 vs full routing 1205.4±73.4 (statistically indistinguishable — full routing is not the cause); **complete-routing-recipe causality only** (fiber and score mode coupled; not fiber isolation); blur-ordering inversion (b25 interior optimum locally; b25≈b75 globally); boundary sentence (both measurements stand — two routing recipes of one architecture on two task classes); host-variance one clause; **AD-4: the figure-panel narration (1355–1358) is deleted** (the task diagram is now an appendix figure) |

### 5 Conclusion (1768–1799) and 6 Future Work (1800–1891) — become §6

| unit (lines) | action | new location | IDs | notes |
|---|---|---|---|---|
| Conclusion ¶1–¶3 (1769–1796) | MERGE | §6 concluding paragraph (~6 lines) | C-85, C-86, C-87 | Sol 4.19's list mandatory: within-island/mean/censored scope; endpoint-vs-best distinction; current-implementation top-k null; MQAR gate; both AR recipes; no dedicated retrieval circuit; task-dependent routing ("a measured separation among local language modeling, global aggregation, and a repeated-bigram retrieval proxy, with their memory costs") |
| 6.1 VRAM-audit ¶ (1805–1818) | CONDENSE | §6 future directions (sentence 1–2) | C-88; NC-13 | S-3: memory-efficient routing direction — chunked or fused dense scoring keeps the model equations and the quadratic class; the **0.68 / 0.44 / 0.54 accounting triple becomes one clause** pointing to `tab:lca-quadratic-share` (appendix); tensor shapes written with L (§4) |
| 6.1 additive ¶ (1829–1844) | DELETE | — | C-90 | D-4 (04 §B, unchanged): content fully carried by the C-83 sentence in §6; literature-alignment sentences drop as padding |
| 6.2 MRP-5 ¶ (1846–1863) | MOVE | one appendix paragraph (App E research-history vicinity) | C-91; NC-20 | **FD-7 (binding)**: the unrun transfer protocol leaves the main text; the appendix paragraph keeps the frozen protocol + "approval-gated and has not been run; no transfer result is reported"; main text keeps only a §6 scope clause: "the frontier is measured on WikiText-2 under one tokenizer and one training budget" |
| 6.3 ¶ (1865–1890) | DELETE + MERGE | §6 future directions (sentence 3–4) | C-92 | the repeated counting-diagnosis sentences (1876–1883) DELETE (D-4); the fixed-peak-VRAM protocol item MERGEs: exact token attention vs compressed-memory and sliding-window token baselines matched to the same peak memory at longer context lengths |
| **NEW: §6 consolidated Limitations paragraph** | KEEP (assembled) | §6 | NC-registry | assembled per R3 from: §4 theory scope (structural/conditional; named-tensor counts vs total VRAM; the allocation theorem does not identify the winning row; memory-exceeding rows are hardware/software feasibility outcomes); b0 = the all-fine set model, not token attention; L4096/B4 feasibility vs measured win; mean-frontier statistical strength (four-of-ten/one-of-ten); route-removal measures allocation dependence, not retrieval circuits; MQAR gate unpassed at one context length; repeated-bigram proxy scope; global aggregation ≠ associative recall; LCA rows use a different routing recipe and training protocol and are not pooled with WikiText-2 rows; top-k null scoped to dense scoring in the current implementation; with-dropout L=4096 is a tradeoff with the widest uncertainty, dropout-free L=4096 is endpoint parity with token's best-of-trajectory higher; oscillation measured but not derived; host-variance clause; **~7× wall-clock per update budget at L=4096 (launcher timestamps, S-2)**; one-tokenizer/one-budget generality scope |
| Bibliography (1892–1893) | KEEP | — | — | excluded from the limit; no citation-key or .bib changes (invariant vi) |

## 3. R1–R7 classification of EVERY 04c hit

All 302 04c hits (97 N + 84 D + 49 M + 24 C + 8 I + 40 K) classified. Lines listed by 04c under multiple categories appear once per category for coverage completeness and receive one combined treatment (the union of their classes). Actions: DELETE / REPHRASE-POSITIVE / MOVE-TO-LIMITATIONS / KEEP (parentheticals name the §2 unit that carries the action). R3's amendment is applied throughout: positive restatement + the §6 Limitations consolidation satisfies guardrails 3/14/28/30; the single retained literal negation is "exact dense set attention remains quadratic in the number of atoms" (§1).

### N category (97 hits)

| 04c lines | class | action | new location | IDs |
|---|---|---|---|---|
| 106 | R3/R6 | KEEP (finding, plain form) | Abstract | C-06 |
| 126, 127 | R2 | REPHRASE-POSITIVE (pooled-atom question + the one literal guard) | §1 | C-09, NC-01 |
| 138 | R3 | REPHRASE-POSITIVE ("b0, the all-fine set model") | §1 | C-10, NC-02 |
| 152, 153* | R3 | REPHRASE-POSITIVE ("shorter islands still favor dense token attention" carries it) + §6 echo | §1, §6 | C-12, NC-03 |
| 162 | R3 | MOVE-TO-LIMITATIONS (positive "structural and conditional" at point of use) | §1 → §6 | C-13, NC-14 |
| 167 | R3 | KEEP ("the token advantage on repeated-bigram targets remains under the global bridge") | §5.4 | C-15 |
| 209, 211* | R3 | REPHRASE-POSITIVE ("a single exact-dense forward pass over causal atoms") | §2 | C-18 |
| 220 | R1/R3 | REPHRASE-POSITIVE ("all reported evidence uses the dense multiresolution branch") | §2 | C-19 |
| 245 | R2 | REPHRASE-POSITIVE (positive half only; named contrast once in §2) | §2/§3 | C-17, C-20 |
| 254 | R3 | REPHRASE-POSITIVE ("the all-fine and all-coarse set-model endpoints") | §3 | C-21, NC-02 |
| 288 | R3 | REPHRASE-POSITIVE ("'local' refers to token-to-atom readback; the set stacks are globally causal") | §3 fiber ¶ + F1 caption | NC-29 |
| 301 | R2 | REPHRASE-POSITIVE ("a routing-recipe control that leaves the modules unchanged") | §3 | C-26 |
| 356, 357 | R3 | REPHRASE-POSITIVE ("the global candidate fiber appears only in the LCA diagnostic and the reverse bridge") | §3 | C-27, NC-11 |
| 392, 393 | R1/R3 | REPHRASE-POSITIVE ("the exact dense backend is the only backend used by any reported row") | §3 | C-19, C-27 |
| 494 | R3 | MOVE-TO-LIMITATIONS ("structural and conditional" stays at §4) | §4 → §6 | C-39, NC-14 |
| 504, 523 | — (theorem content) | KEEP (verbatim statements) | §4 | C-31, C-33 |
| 559 | R3 | KEEP (in-theorem scope clause — clearest-guard class) | §4 | C-35, NC-15 |
| 569 | R3/R4 | REPHRASE-POSITIVE (drop "a count, not a memory model"; keep the within-0.015 fit) | §4 gloss | C-36 |
| 594 | R3 | REPHRASE-POSITIVE ("the minimizer is an empirical question") | §4 gloss | C-38 |
| 625 | R3 | REPHRASE-POSITIVE ("the matrix varies blur allocation under the local-candidate-fiber recipe", ≤2 candidates, nonbinding top-k=16) | §5.1/§5.2 | C-41 |
| 632 | R3 | REPHRASE-POSITIVE ("exceed the memory limit; their cells are missing rather than imputed") | §5.2 | C-41, C-44, NC-04 |
| 661 | R3 | REPHRASE-POSITIVE (finding sentence; token-best islands named) | §5.2 | C-42 |
| 669, 670 | R3 | KEEP (N-F3 statistical wording, invariant iii) | §5.2 | C-42, NC-05 |
| 679 | R4/R3 | REPHRASE-POSITIVE ("b100 marks the low-memory, high-PPL end of the path") | §5.2 | C-43 |
| 690 | R3 | REPHRASE-POSITIVE (04b's example: "a feasibility result: … while b50 trains") | §5.2 | C-44, NC-04 |
| 698, 699, 703, 705 | R4 | DELETE (meta framing; island facts stay) | — | C-45 |
| 710, 721 | R4 | DELETE (D-3) | — | C-46 |
| 723 | R2/R4 | DELETE (heading; content merges into §5.2) | — | — |
| 726, 729 | R3 | REPHRASE-POSITIVE ("b0, the all-fine set model, is the high-resolution control") | §5.2 | C-47, NC-02 |
| 731, 742 | R2 | REPHRASE-POSITIVE ("b25 beats b0 in mean PPL at most completed islands… the useful allocation is usually interior") | §5.2 | C-47 |
| 747–753 (747, 748, 749, 750, 751, 753) | R2/R4 | DELETE (reviewer hypotheticals) — Pareto facts stay in positive form | §5.2 | C-48, NC-02 |
| 772 | R2 | DELETE (carried by the B16 sentence + non-monotone finding) | — | C-45, C-49 |
| 774 | R3 | KEEP (empirical non-monotonicity) | §5.2 | C-49 |
| 781 | R4 | REPHRASE-POSITIVE (drop meta opener; fit sentence leads) | §5.2 | C-50 |
| 793 | R3 | DELETE (duplicate of the 690 feasibility statement) | — | C-51 |
| 802 | R2 | REPHRASE-POSITIVE ("the mixed rows route through two separate group paths") | §5.3 | C-52 |
| 825 | R2 | REPHRASE-POSITIVE ("the labels correspond to learned routing behavior") | §5.3 | C-52 |
| 858 | R3 | KEEP (complementarity finding, positive form) | §5.3 | C-54, NC-23 |
| 877 | R3 | KEEP ("the coarse stream remains a minor predictive carrier through the mixed region") | §5.3 | C-55, NC-06 |
| 890 | R3 | KEEP (D-9 anchored descriptive wording) | §5.3 | C-56, NC-22 |
| 892, 894 | R1/R3 | KEEP (findings at §5.4, finished-study voice; the pointer sentence itself drops) | §5.4 | C-57, C-59, C-63 |
| 898, 899, 901, 907 | R4 | DELETE (heading + "deliberately separated" framing); C-58's scope content → §5.2 closing + §6 | — | C-58 |
| 904 | R3 | MOVE-TO-LIMITATIONS | §6 | C-58, NC-01/02/03/07 |
| 910, 916 | R3/R4 | KEEP (gate role + one-context-length scope, positive) | §5.4 | C-59, NC-08 |
| 937 | R3 | KEEP (proxy caveat, mandatory) | §5.4 | C-61, NC-09 |
| 951 | R3 | REPHRASE-POSITIVE ("the evaluator partitions NLL after the routed span has produced logits") | §5.4 | C-62 |
| 979, 980 | R3/R4 | KEEP (the exact decomposition carries it positively) | §5.4 | C-63, NC-16 |
| 1012 | R3 | KEEP ("the same ordering appears on non-AR targets") | §5.4 | C-65 |
| 1023 | R3 | KEEP (no-pooling rule) | §5.4 | C-66, NC-11 |
| 1053 | R3 | KEEP (carried by the DiD numbers) | §5.4 | C-67 |
| 1059 | R3 | KEEP (both caveats; second half may consolidate to §6) | §5.4, §6 | C-67, NC-09 |
| 1071 | R3 | KEEP ("consistent with" boundary, mandatory) | §5.4 | C-68, NC-19 |
| 1078 | R3 | KEEP ("these values measure allocation dependence") + §6 echo | §5.4, §6 | C-69, NC-06 |
| 1082 | R3 | KEEP (null finding; positive "the two dissociate" allowed) | §5.4 | C-69, NC-10 |
| 1097 | R1 | DELETE (chronology; motivation stays positive) | — | C-70 |
| 1108 | R3 | KEEP (positive "complements … controlled diagnostic") | §5.5 | C-71, NC-25 |
| 1149 | R3 | KEEP (glossary-mandated "matched-quality tradeoff") | §5.5 | C-74 |
| 1168 | R3 | KEEP (finding + reason) | §5.5 | C-75, NC-13 |
| 1169 | R2 | REPHRASE-POSITIVE (matched-budget numbers lead) | §5.5 | C-75 |
| 1172 | R3 | MOVE-TO-LIMITATIONS ("sparsity would have to move into scoring itself") | §6 | NC-13 |
| 1188 | R1/R3 | KEEP (phase-sample finding sentence per S-2; chronology framing drops) | §5.5 | C-76 |
| 1218 | R1 | KEEP-content-MOVE (cosine control → appendix oscillation diagnostics per S-2) | App B/E | C-77 |
| 1230 | R3 | KEEP (tradeoff-not-parity wording, positive) | §5.5 | NC-17 |
| 1236 | R1/R3 | MOVE-TO-LIMITATIONS (with the 7× wall-clock, S-2) | §6 | NC-30 |
| 1259 | R3 | KEEP (decomposition as one clause, S-2) | §5.5 | C-79 |
| 1262 | R3 | KEEP ("the budget, not the model, is the binding constraint" — factual) | §5.5 | C-79 |
| 1331, 1332, 1333, 1334 | R3 | MOVE-TO-LIMITATIONS (five-member list consolidates) | §6 | C-80(iv), NC-01/03/13 |
| 1344, 1347, 1348 | R3 | KEEP (within the unique C-83 sentence) | §6 | C-83 |
| 1354, 1355 | R2/R4 | REPHRASE-POSITIVE (numbers lead; figure-panel narration deleted per AD-4) | §5.5 | C-84 |
| 1366 | R3 | KEEP ("train perplexity degrades alongside validation") | §5.5 | C-84 |
| 1371 | R3 | KEEP (dropout-restoration numbers, positive) | §5.5 | C-84 |
| 1376 | R3 | KEEP (fiber-control numbers, positive) | §5.5 | C-84 |
| 1378 | R3 | KEEP (part of the finding; may compress) | §5.5 | C-84 |
| 1383 | R3 | KEEP (coupling caveat, mandatory) | §5.5 | C-84, NC-19 |
| 1389 | R4/R3 | REPHRASE-POSITIVE ("both measurements stand: two routing recipes of one architecture on two task classes") | §5.5 | C-84 |
| 1775 | R3 | REPHRASE-POSITIVE ("within-island exact-dense results"; the literal guard already stated in §1) | §6 | C-85, NC-01 |
| 1787 | R4 | REPHRASE-POSITIVE (nulls stated directly) | §6 | C-87 |
| 1793, 1794 | R3 | KEEP (positive "measured separation" + Limitations echo) | §6 | C-87, NC-06 |
| 1812 | R3 | KEEP (within the §6 routing-memory clause) | §6 | C-88, NC-13 |
| 1824, 1825 | R3 | KEEP ("chunked or fused scoring keeps the equations and the quadratic class") | §6 | C-89, NC-01 |
| 1829 | R1 | DELETE (D-4; carried by C-82/§5.4 verdict) | — | C-90 |
| 1833, 1835 | R3 | KEEP (within the C-83 sentence) | §6 | C-83, C-90 |
| 1852, 1860, 1863 | R1/R3 | MOVE (protocol → appendix paragraph per FD-7; §6 keeps the one-tokenizer/one-budget scope clause) | App E + §6 | C-91, NC-20 |
| 1880, 1883 | R1 | DELETE (D-4 duplicates) | — | C-92 |

*Multi-category lines appear in their other categories below with the same treatment.

### D category (84 hits) — all R1; "registered" → "prespecified" defined once in §5.1

| 04c lines | class | action | new location | IDs |
|---|---|---|---|---|
| 84–175 band: 86, 92, 107, 127, 132, 144, 150, 156, 163 | R1/R6 | REPHRASE-POSITIVE (drop "active/corrected/registered/branch/code-faithful": "a five-seed WikiText-2 matrix", "the local-candidate-fiber routing recipe", "the model") | Abstract/§1 | C-01…C-15 |
| 175 | R1 | DELETE (with the organization ¶) | — | — |
| 209, 218, 220 | R1 | REPHRASE-POSITIVE (per N-category treatment) | §2 | C-18, C-19 |
| 274 | R1 | REPHRASE-POSITIVE ("the set path"; figure pointer dies with M-1) | §5.1 | C-24 |
| 295, 298, 357, 386, 437, 456, 477, 479 | R1/R5 | REPHRASE-POSITIVE (glossary names; literals → App A; "the reported model") | §3 | C-26, C-27, C-29 |
| 483 | R1 | REPHRASE-POSITIVE ("full proofs and code correspondence in Appendix B") | §3/§4 | C-39 |
| 570, 578 | R1 | REPHRASE-POSITIVE ("the matrix"; "every island with L≥1024 and a complete blur chain") | §4 gloss | C-36 |
| 599, 601, 608, 609 | R1 | REPHRASE-POSITIVE (§5.1 prespecified register) | §5.1 | C-40 |
| 618, 619, 620, 621, 628, 632 | R1 | REPHRASE-POSITIVE ("every populated cell is a full-data, five-seed run that reached its training endpoint"; scanner/smoke process language drops) | §5.1/§5.2 | C-41 |
| 638 | R1 | MOVE (caption travels with the figure to App E; appendix register out of AD-2 scope) | App E | C-42 |
| 688, 689, 789, 791 | R1 | REPHRASE-POSITIVE ("have no endpoint-valid rows: they exceed the exact-dense memory limit") | §5.2 | C-44, C-51 |
| 721 | R1 | DELETE (with D-3) | — | C-46 |
| 726, 729, 825 | R1 | REPHRASE-POSITIVE (per N-category treatment) | §5.2/§5.3 | C-47, C-52 |
| 770 | R1 | REPHRASE-POSITIVE ("measured peak memory follows the coefficient") | §5.2 | C-49 |
| 891, 893 | R1 | DELETE (pointer sentence; content at §5.4) | — | C-57 |
| 907, 909, 921 | R1 | REPHRASE-POSITIVE ("the prespecified MQAR matrix", then "MQAR") | §5.4 | C-59, C-60 |
| 940, 941, 958, 959, 987, 998, 1004, 1023, 1031 | R1 | REPHRASE-POSITIVE ("the evaluation uses…", "the prespecified mechanism gate", "paired within seed", "the mechanism gate fails") | §5.4 | C-62, C-64, C-66 |
| 1088, 1104 | R1 | REPHRASE-POSITIVE ("every set row in the matrix ran the same local-candidate-fiber routing recipe") | §5.5 | C-70, C-71 |
| 1136 | R1 + N-F1 | REPHRASE-POSITIVE (**24916 only; admission-run parenthetical dropped** — 04b §1) | §5.5 | C-73 |
| 1138 | R1 | REPHRASE-POSITIVE ("rows at this length require a 48 GB GPU"; host naming → App C) | §5.5 | C-73 |
| 1153, 1155, 1156, 1157, 1158 | R1 | KEEP (one host-variance clause, R1 permission) | §5.5 | C-74, NC-24 |
| 1191, 1197 | R1 | KEEP-content-MOVE (bitwise checks → appendix oscillation diagnostics, S-2; one clause may stay) | App B/E | C-76 |
| 1233, 1235 | R1 | MOVE-TO-LIMITATIONS (7× wall-clock + launcher qualifier, S-2) | §6 | C-78, NC-30 |
| 1239 | R1 | REPHRASE-POSITIVE ("a dropout-free re-measurement with three seeds on one host") | §5.5 | C-79 |
| 1268 | R1 | MOVE (caption travels with the figure, FD-1) | App E | C-76 |
| 1346 | R1 | KEEP (within the C-83 sentence) | §6 | C-83 |
| 1393, 1395, 1396 | R1 | KEEP (one host-variance clause) | §5.5 | C-84, NC-24 |
| 1771 | R1 | REPHRASE-POSITIVE ("the local-candidate-fiber routing recipe") | §6 | C-85 |
| 1825 | R1 | KEEP (content, per N-category) | §6 | C-89 |
| 1846 | R1 | DELETE (heading; FD-7) | — | C-91 |
| 1852, 1881 | R1 | MOVE / KEEP (per N-category treatment) | App E / §6 | C-91, C-92 |

### M category (49 hits)

| 04c lines | class | action | new location | IDs |
|---|---|---|---|---|
| 90 | R3/R6 | KEEP (positive half: "a constant-factor score-memory allocation inside the exact-dense quadratic family") | Abstract | C-02 |
| 152, 154 | R3 | REPHRASE-POSITIVE (per N-category) | §1 | C-12 |
| 157 | R1/R5 | REPHRASE-POSITIVE ("the executed model", V-1 name) | §1 | C-13 |
| 207 | R4 | KEEP (content clause within §2 condensation) | §2 | C-18 |
| 220 | R1/R3 | REPHRASE-POSITIVE (per N-category) | §2 | C-19 |
| 265 | R4 | KEEP (task list content) | §5.1 | C-24 |
| 393 | R1/R3 | REPHRASE-POSITIVE (per N-category) | §3 | C-19 |
| 610 | R4 | REPHRASE-POSITIVE ("the LCA diagnostic changes the routing recipe and training protocol; every such change is stated at the point of comparison") | §5.1 | C-40, NC-11 |
| 624, 626 | R4 | DELETE (meta openers; content stays) | §5.2 | C-41 |
| 670, 684 | R3 | KEEP (N-F3 wording; dense-backend clause) | §5.2 | C-42, C-43 |
| 698, 699, 703, 705 | R4 | DELETE (per N-category) | — | C-45 |
| 710 | R4 | DELETE (D-3) | — | C-46 |
| 739 | R4 | DELETE (editorializing; the two exceptions stay) | §5.2 | C-47 |
| 747, 748, 749 | R4 | DELETE (reviewer hypotheticals, per N-category) | — | C-48 |
| 772 | R2 | DELETE (per N-category) | — | C-49 |
| 898, 899, 901, 907 | R4 | DELETE (per N-category) | — | C-58, C-59 |
| 937 | R3 | KEEP (proxy caveat) | §5.4 | C-61 |
| 1128 | R4 | DELETE ("Three patterns matter" opener; findings lead) | §5.5 | C-73 |
| 1172 | R3 | MOVE-TO-LIMITATIONS (per N-category) | §6 | NC-13 |
| 1175 | R4/R1 | REPHRASE-POSITIVE (finished-study estimator sentence, S-2) | §5.5 | C-76 |
| 1230 | R3 | KEEP (per N-category) | §5.5 | NC-17 |
| 1240, 1245 | R1/R4 | DELETE (openers; the dropout-free result leads) | §5.5 | C-79 |
| 1254 | R4 | REPHRASE-POSITIVE (drop "The honest summary is"; the parity/variance/memory sentence itself is the summary) | §5.5 | C-79, NC-18 |
| 1310, 1311, 1313, 1314 | R4/R1 | DELETE (heading + campaign framing; both labels retire — sole refs at 1314 and 1869 are in deleted/restructured sentences; editor re-verifies zero-ref status) | — | C-80 |
| 1323 | R3 | KEEP ("routing recipe and training protocol matter as much as blur allocation") | §5.5 | C-80(ii) |
| 1331 | R3 | MOVE-TO-LIMITATIONS (per N-category) | §6 | C-80(iv) |
| 1348 | R3 | KEEP (within the C-83 sentence) | §6 | C-83 |
| 1355 | R4 | DELETE (figure-panel narration, AD-4) | — | C-84 |
| 1378 | R3 | KEEP (per N-category) | §5.5 | C-84 |
| 1775 | R3 | REPHRASE-POSITIVE (per N-category) | §6 | C-85 |
| 1787 | R4 | REPHRASE-POSITIVE (per N-category) | §6 | C-87 |
| 1812 | R3 | KEEP (per N-category) | §6 | C-88 |
| 1869 | R1 | DELETE (with the Future Work merge) | — | C-92 |
| 1883 | R1 | DELETE (D-4 duplicate) | — | C-92 |

### C category (24 hits) — all R5; V-1 applied

| 04c lines | class | action | new location | IDs |
|---|---|---|---|---|
| 85, 112, 136, 157, 437, 458, 478, 499, 604, 605, 729 (`\texttt{anchor\_span}`) | R5/V-1 | REPHRASE-POSITIVE ("anchor–span readout"; defined once in §3; added to the glossary; code literal only in the appendix) | Abstract/§1/§3/§5.1/§5.2 | C-01, C-07, C-10, C-13, C-27, C-29, C-40, C-47 |
| 296, 297 (`SetOnlyLM`, `output_residual_mode=…`) | R5 | REPHRASE-POSITIVE (plain description; literals → `sec:mrp6-code-correspondence`) | §3 | C-26 |
| 299, 300, 355, 1022, 1374, 1381, 1810 (`endpoint_window` / `all_past`) | R5 | REPHRASE-POSITIVE ("local candidate fiber" / "global candidate fiber") | §3/§5.4/§5.5/§6 | C-26, C-27, C-66, C-84, C-88 |
| 331 (`model.token\_mlp.enabled=false`) | R5 | REPHRASE-POSITIVE ("the token MLP is disabled in all reported runs") | §3 | C-27 |
| 434 (`set\_output\_proj`) | R5 | REPHRASE-POSITIVE ("the set-output projection W_o") | §3 | C-27 |
| 1090, 1091 (`endpoint_window`, `router\_topk=16`, `router.score\_mode=candidate\_gather`) | R5 | REPHRASE-POSITIVE ("the local candidate fiber with top-k=16 and gathered scoring") | §5.5 | C-70 |

### I category (8 hits)

| 04c lines | class | action | new location | IDs |
|---|---|---|---|---|
| 469 | — | KEEP (label name is internal; printed text is the appendix letter) | §3 pointer | C-27 |
| 962, 975, 1024, 1035, 1051 | — | KEEP-as-appendix-refs (labels internal; refs become "Appendix C" pointers when the tables move) | App C.1 | C-63, C-66, C-67 |
| 1342 ("P3 oracle") | R1 | REPHRASE-POSITIVE ("an oracle that receives the true marker count as an input feature solves the task (0.985)") | §6 | C-83 |
| 1852 ("MRP-5") | R1 | MOVE (ID may appear in the appendix paragraph; main text drops it) | App E | C-91 |

### K category (40 hits) — all R6/R7

| 04c lines | class | action | new location | IDs |
|---|---|---|---|---|
| Abstract: 84, 85, 86, 87, 95, 98, 99, 100, 102, 103, 105, 109, 112 | R6 (+R5 on 85/112) | KEEP the findings in plain language; DELETE from the Abstract the (w,s) tuples (87), row keys and head splits (95, 102), island tuples (98–99), and code literals (85, 112) — the abstract says "a small coarse allocation", "the larger tested configurations", "a coarse-heavy set row under a global routing recipe", "token attention retains the higher best checkpoint accuracy" | Abstract (content homes: §3/§5.2/§5.5) | C-01…C-07 |
| Intro: 124, 125, 128, 132, 133, 134, 136, 138, 139, 140, 141, 146, 147, 148, 150, 151, 153, 157, 159, 162, 164, 166 | R6/R7 | REPHRASE-POSITIVE (plain language; every term defined at first use or deferred to §3/§5.1 — "censored" and "candidate fiber" leave the Intro; row keys defined inline at first use; `anchor_span` → V-1 name) | §1 | C-09…C-15 |
| Related: 191, 202, 204, 211, 215 | R6 | KEEP (content sentences survive the §2 condensation) | §2 | C-16…C-19 |

**Coverage statement:** every one of the 302 04c line hits appears above (97 N + 84 D + 49 M + 24 C + 8 I + 40 K); multi-category lines are listed under each of their categories with one consistent treatment.

## 4. AD-3 notation table and renames

**Renames (all mathematically identical; disposition of the appendix mirror stated per rename):**

| collision | resolution | appendix mirror |
|---|---|---|
| `w`: window width w_g vs AR share w=0.076 (L981) | AR share becomes **words** ("at a 7.6% AR share"; single-use quantity loses its symbol per AD-3); `w_g` keeps the window meaning only | none needed (App B `rem:ar-decomposition` keeps its internal w; it no longer collides because the main text uses words) |
| `p`: coarse-head fraction (Thm 3) vs next-token probability p(x_{t+1}\|x_{≤t}) (L442) vs blur percent q (b$q$ key) | Thm 3 keeps `p` = coarse-head fraction (unique in main text); the readout display renames the probability to **p_{\mathrm{next}}(x_{t+1}\mid x_{\le t}) = \operatorname{softmax}(\ell_t)** (\mathrm{} subscript per AD-3); b$q$ row keys are names, not variables — the one definitional sentence ("b$q$ assigns q percent of the eight routing heads to the coarse bank") uses words; "blur fraction" is always written as the coarse-head fraction H_c/H | one mapping sentence added to App A (`sec:lm-head`): "the main text writes p_{\mathrm{next}} for the next-token distribution written p in this appendix" |
| `h`: token state h_t^{(0)} vs set-attention head index (h,g) (L379) vs binary entropy h(P) (L839, undefined in main text) vs H head count | h_t^{(0)} and H unchanged; the set-score display's head index is renamed **u** (matching the router's head index u∈U_g already used in §3 — mathematically identical); the binary entropy is stated in **words** in §5.3 ("logged entropy is at most the binary entropy of the mean newer-atom mass; logged top-1 at least the larger of that mass and its complement") — no symbol | one mapping sentence in App A (`sec:set-processing`): "the main text indexes set-attention heads by u, written h in this appendix"; none needed for the binary entropy (main text uses words) |
| `G`: marginal gains G(n) (Thm 4) vs group set \mathcal G | Thm 4's gains renamed **Γ(n)** = E(n−2)−E(n) over the prespecified two-head steps (identical object); \mathcal G unchanged | one mapping sentence in App B (`thm:conditional-interior-allocation`): "the main text writes Γ(n) for the marginal gains G(n)"; `tab:allocation-premise` (appendix) keeps G |
| `C`: candidate count C (L1809) vs candidate fiber \mathcal C_t^g | §6 routing-memory sentence uses **words** ("a small local candidate count"); \mathcal C_t^g unique | none |
| `T`/`L`: [B,H,T,M] (L1167) vs [B,H,L,M] (L1806) vs glossary [B,H_g,T,M_g]; T undefined in main text | main text writes all score-tensor shapes with **L** (sequence length): [B,H,L,M] and, where group-indexed, [B,H_g,L,M_g] | optional alignment in the appendix captions; not required (appendix-internal notation) |
| `r`: routed vector r_t vs trimming gate r^{trim,g}_{j,m} (L368) | the gate appears in **words** in §3 ("a soft trimming gate"); its formula stays in App A; r_t unique | none |
| ad hoc: \bar P_{\mathrm{new}}, Δ_all, ΔNLL_remove/ΔPPL_remove, GiB_token−GiB_set | \bar P_{\mathrm{new}} KEEP, defined at first use in §5.3 ("the mean routing mass on the newer of the two candidate atoms"); Δ_all KEEP as \Delta_{\mathrm{all}}, defined at first use in §5.4 ("the all-target mean-NLL difference"); route-removal cost KEEP as \Delta\mathrm{NLL}_{\mathrm{remove}} / \Delta\mathrm{PPL}_{\mathrm{remove}} (\mathrm{} subscripts fixed), defined once in §5.3; F2 and its caption write **ΔPPL = PPL(set) − PPL(token)** and **ΔGiB = GiB(set) − GiB(token)** in words/legend, no new symbol | none (the appendix figure's GiB axis label is appendix-internal; F2 supersedes its convention in main text) |
| V-1 | "anchor–span readout": defined once in §3 (readout paragraph); one glossary row added (appendix edit); code literal `anchor\_span` only in the appendix | glossary row added to `tab:results-glossary` |

**Main-text notation table (every symbol the compressed main text keeps):**

| symbol | meaning | defined (new location) | used |
|---|---|---|---|
| L, B | sequence length; native training batch size | §3 banks ¶ (also §5.1 islands) | throughout |
| D, K, H | model width; set-attention blocks per group; total routing heads | §5.1 protocol (config constants, once) | §3–§5 |
| \mathcal G, g, \mathcal U_g, H_g | resolution-group set; group index; group's routing heads; their count | §3 topology ¶ | §3, §4 |
| (w_{\mathrm f},s_{\mathrm f})=(2,1), (w_{\mathrm c},s_{\mathrm c})=(4,2) | fine/coarse bank window and stride | §3 banks ¶ | §3 |
| M_g(L), S_m^g, a_m^g, e_m^g | bank size; atom's token set; atom start/end | §3 banks displays | §3, §4 |
| h_t^{(0)}, e(x_t), p_t | thin anchor; token embedding; positional embedding | §3 token-state sentence | §3, §4 |
| z_m^{0,g}, \mathcal P_g, \omega | pooled atom; pooling operator; pooling weights | §3 pooling display | §3 |
| \Phi_g, z_m^{K,g} | group set stack; processed atom | §3 set-stack ¶ | §3 |
| \mathcal C_t^g | candidate fiber (local = endpoint window; global = all sealed past atoms) | §3 fiber display | §3, §4, §5 |
| q_t^{u,g}, k_m^{u,g}, d_m^g, g_{t,m}^{u,g}, \tilde g | router query/key/descriptor/score/masked score (head index u) | §3 router displays | §3 |
| \pi_{t,m}^{u,g}, \tau_{r,\mathrm{eff}}, k | routing law; effective router temperature; routing bandwidth (top-k) | §3 router display | §3, §5 |
| r_t^{u,g}, r_t^g, r_t, W_o, \operatorname{span}_t | routed head/group/full vectors; set-output projection; routed span | §3 routed/span display | §3, §4 |
| f_t, \ell_t, W_{\rm lm}, p_{\mathrm{next}}(·) | readout state; logits; LM head; next-token distribution (renamed) | §3 readout display (V-1 definition site) | §3, §4 |
| b0, b25, b50, b75, b100 | model rows: 0/2/4/6/8 coarse heads of H=8 | §5.1 (row naming, once) | §5 |
| island (L,B) | one fixed sequence length and native batch size | §5.1 (R7: first main-text definition — currently only in the appendix glossary) | §5 |
| p | coarse-head fraction (Thm 3 only) | §4 Thm 3 statement | §4 |
| A_{\rm set}, A_{\rm route}^{\rm dense} | exact-dense set-score count; dense-router score count | §4 Thm 3 displays | §4 |
| n, A(n), E(n), \Gamma(n) | coarse-head count; head-weighted score count; error; marginal gains (renamed) | §4 Thm 4 statement | §4 |
| \bar P_{\mathrm{new}} | mean routing mass on the newer candidate atom | §5.3 first use | §5.3 |
| \Delta_{\mathrm{all}} | all-target mean-NLL difference | §5.4 first use | §5.4 |
| \Delta\mathrm{NLL}_{\mathrm{remove}}, \Delta\mathrm{PPL}_{\mathrm{remove}} | route-removal cost in nats / in PPL | §5.3 first use | §5.3 |
| PPL, NLL, peak VRAM, GiB | exponentiated mean token NLL; token negative log-likelihood; PyTorch maximum allocated training memory (GiB = MiB/1024, exact) | §5.1 metrics | §5 |

## 5. Float plan with panel-by-panel F1 and F2 specs

**Disposition of every current float:**

| float (source line) | action | destination | conditions / notes |
|---|---|---|---|
| `fig:benchmark-lm-paths` (279) | MOVE | App E.1, unchanged, joining the MQAR/natural-AR/LCA diagrams | M-1 conditions; **App E.1 heading/intro at 3785–3788 updated** (it currently says the WikiText-2 diagram stays inline); NC-29 clause transfers to §3's fiber paragraph + F1's caption |
| `fig:set-dictionary-architecture` (452) | MOVE | App A (`sec:model-objects`), unchanged | AD-4; replaced in main text by F1; zero `\ref` sites |
| `fig:sd-blur-path-frontier` (635) | MOVE | App E beside `fig:sd-operating-regime-map`, unchanged | FD-2; superseded by F2 |
| `tab:sd-grid-final-matrix` (652) | MOVE | App C.1 | FD-2; keeps the full ±/CI register incl. the B16 row; **App C.1 provenance sentence repaired** to name cells.tsv (matrix) and `audit/MRP_2_natural_ar_hits.md` (both AR tables, per M-2 resolution) |
| `tab:mrp2-ar-hits` (955) | MOVE | App C.1 | numbers in prose per §2 (the four AR means + gate intervals + decomposition + proxy caveat) |
| `tab:mrp2-ar-hits-global-bridge` (1028) | MOVE | App C.1 | M-2 conditions; provenance repair as above |
| `tab:lca-frontier` (1126) | KEEP | §5.5, unchanged | evidence floor (FD-1 keeps endpoint + best-of-trajectory columns) |
| `fig:lca-l4096-trajectories` (1265) | MOVE | App E (LCA region), caption traveling | FD-1 (reverses Sol's R-3) |
| `fig:lca-blur-frontier` (1281) | MOVE | App E (LCA region) | M-3 conditions |
| `fig:lca-topk-bandwidth` (1295) | MOVE | App E beside `tab:lca-topk-bandwidth` | M-4 conditions |
| **F1 (new)** | CREATE (spec below; produced only after plan approval) | §3, referenced from §1 and §3 | FD-3 approved; Sol faithfulness review separately |
| **F2 (new)** | CREATE (spec below; produced only after plan approval) | §5.2 | FD-2 approved; replaces `tab:sd-grid-final-matrix` + `fig:sd-blur-path-frontier` in main text |

**F1 specification (panel by panel):** one low-height `\textwidth` figure (single row, target height ≈ 4–5 cm ≈ 0.22–0.28 pp inside the §3 allocation), TikZ standalone derived from `docs/set_dictionary_architecture_figure.tikz.tex` (lane structure, thin anchor rail, finebox/coarsebox/mergebox/readbox styles) and `docs/benchmark_task_diagrams.tikz.tex` (page 1, lines 75–184: amber endpoint-window rails, violet all-past rails; loss nodes of pages 1/3/4 for panel (c)). Entirely notation-free (it is referenced from §1, before any symbol is defined): no x_t, h_t^{(0)}, w, s, M_g, \mathcal C_t^g — words and pictures only.

- **Panel (a) — "Token attention vs the set dictionary"** (notation-free): one token sequence; top lane: a token attends to past tokens → next-token prediction; bottom lane: tokens → pooled into atoms at two resolutions (fine = overlapping 2-token windows, coarse = 4-token windows, drawn as brackets, two colors) → atoms contextualized by exact dense set attention within each resolution (two parallel lanes that do not cross) → processed atoms routed back to each token as a probability-weighted combination → added to the token's own embedding (thin rail) → next-token prediction. Derived from the source figure's left panel with the notation mathbox stripped.
- **Panel (b) — "Local vs global candidate fiber"**: one query token; a row of sealed atoms; the local candidate fiber highlights the most recent endpoint atoms (at most two; amber, from page 1's amber rails); the global candidate fiber highlights every sealed past atom (violet rails). Words only: "local candidate fiber: the most recent endpoint atoms (≤2)" / "global candidate fiber: every sealed past atom".
- **Panel (c) — "What each task supervises" (optional; include — it carries C-24 visually at low cost)**: three small cards: WikiText-2 = next-token prediction at every position; natural repeated-bigram AR = NLL split by whether the target bigram occurred earlier in the same context; LCA = a count bucket of marker tokens. (MQAR may be a fourth card only if the height budget holds; otherwise §5.4 prose carries it.)
- **Caption content class**: descriptive (what the panels show) + the one scope sentence "'Local' refers to token-to-atom readback; the set stacks are globally causal" (NC-29 carrier). No numbers, no result claims. New label `fig:model-overview`.

**F2 specification (operational restatement of 04b §5, binding):**

- **Generator**: a new function (e.g., `write_matrix_frontier_figure`) in `scripts/build_mrp1_paper_assets.py`, TikZ standalone in the style family of `write_operating_regime_map` (line 632), reading `out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708/cells.tsv` (columns `L, B, row, ppl_mean, vram_mean`; every populated cell is five-seed). No hand-typed values. Compiled with `texlive/texlive:latest` through the project's Docker path. **Produced only after plan approval; Phase 3b reviews the specification.**
- **Grid**: rows L ∈ {512, 1024, 2048, 3584, 4096}; column groups b0, b25, b50, b75, b100; each group is an adjacent **B3-left / B4-right** cell pair; batch is never a separate row. There is no token column (every cell is relative to the matched token row of its island).
- **Panels**: two aligned panels on the identical grid — (a) **ΔPPL = PPL(set) − PPL(token)**; (b) **ΔGiB = GiB(set) − GiB(token)** (GiB = peak PyTorch allocated training memory ÷ 1024, exact). **Both panels use set−token, so negative = favorable in both** (the current appendix map mixes conventions — ΔPPL set−token vs "GiB saved" token−set at `build_mrp1_paper_assets.py:665–666`; F2 must not). Each cell prints its five-seed mean difference (means only; no ±).
- **Color**: one diverging binned scale per panel, centered at 0, shared by B3 and B4 within the panel, with the same favorable/unfavorable color roles in both panels; bins symmetric around 0 near zero and saturated at the extremes (so b100's ≈ +508 PPL does not wash out the −104…+46 interior range); **bin edges stated in the legend**.
- **L=4096/B4 row**: no token control exists (token exceeds memory), so Δ is undefined: b50/b75/b100 cells show **absolute** PPL and GiB in neutral gray with an in-figure note ("no token control at L4096/B4; absolute values"); b0 and b25 cells are marked **"exceeds memory"**; nothing is imputed or difference-colored.
- **B16**: the L512/B16 island leaves the figure entirely; its row stays in the appendix matrix table; the main text keeps one sentence (§5.2): token is the best-quality row and on the Pareto front at L512/B16; b25 is still the best set row there.
- **Units/legend/fonts**: units appear once in the panel titles or colorbar labels and are repeated in the caption; colorbar/legend placement adds no asymmetric whitespace (thin full-width horizontal colorbar under each panel, or a shared right-side colorbar column of equal height); fonts ≥ 6 pt at final width.
- **Uncertainty register**: cells carry means only; the full ±/CI register lives in the appendix `tab:sd-grid-final-matrix`; §5.2 prose keeps the **N-F3 statistical wording** (mean quality–memory frontier; the paired b25-vs-token difference favors b25 on four of ten islands, token on one, the rest overlap zero; pointer to `tab:paired-b25-token`) and **≥1 exact PPL/VRAM pair with uncertainty** (e.g., L2048/B4: b25 916.4±27.1 PPL and 17.7 GiB vs token 942.8±15.6 and 18.2 GiB — exact conversions 18117/1024→17.7, 18633/1024→18.2, matching the appendix table's GiB display). **Main-text units match the figure (GiB); every MiB→GiB conversion is exact and is auditor-checked. Guardrail-30 compliance of F2+prose is Sol's Phase-3b check.**

**Also in the float plan:**
- **FD-6 (approved)**: regenerate `tab:route-removal-nats` with **t-intervals** (t_{0.975,4} = 2.776·sd/√n at n=5 — the convention `collect_route_series` already uses at `build_mrp1_paper_assets.py:836`), i.e., update the table writer in `scripts/build_mrp1_extra_tables.py`; update the caption's "1.96 sd/√n" sentence accordingly; then **re-verify the main-text statement "several coarse-removal intervals contain zero"** under the widened intervals (t/1.96 ≈ 1.42× wider; the b25/b50 coarse-removal cells stay zero-containing; confirm none of fine-removal claims is affected). Residual inconsistency flagged for the editor: `tab:paired-b25-token` still states the 1.96 convention — FD-6's scope is the route-removal table only; the §5.1 statistical-conventions sentence should name the convention(s) actually used.
- **FIG (kept repair)**: the appendix `fig:sd-mechanism-allocation` keeps the 2026-09-14 repair, and its caption gains exactly: "Within each coarse-head level, islands are offset horizontally in order of increasing L."
- **FD-5**: the L-ordered route-removal trend is **not** mentioned anywhere (no new observation).
- **Rule**: main text never narrates the axes or encodings of appendix figures (removes source 803–812 and 862–876 narration); it cites them for the finding only.

## 6. Claim coverage: every C/NC id → new location → form

Treatments are identical within each marked group; no id is dropped silently. "Positive in place" = the claim survives at its point of use, phrased positively where the source used a guarding negation (R3 amendment, FD-4).

| id(s) | new AD-1 location | form | carrying action (§2 unit) |
|---|---|---|---|
| C-01 | Abstract, §1, §3 (+F1 panel (a)) | positive in place | CONDENSE (abstract); MERGE (config ¶); F1 |
| C-02 | Abstract, §1 | positive ("constant-factor … inside the exact-dense quadratic family") + the one literal guard in §1 | CONDENSE; REGISTER-REWRITE (¶1) |
| C-03 | Abstract, §1, §5.2 | in place with N-F3 wording; anchor: F2 + appendix matrix | CONDENSE (Pattern 1) |
| C-04 | Abstract, §1, §5.2 | positive ("exceed the memory limit … while b50 trains"); anchor: F2 gray row | CONDENSE (Pattern 3) |
| C-05 | Abstract, §5.5 | in place with the full qualifier stack; anchor: `tab:lca-frontier` (KEEP) | CONDENSE (dropout-free ¶) |
| C-06 | Abstract, §1, §5.4 | null result in place; anchors: prose numbers + both appendix AR tables | CONDENSE (§5.4 units) |
| C-07 | Abstract, §1, §4 | in place | KEEP theorem statements |
| C-08 | Abstract, §1, §6 | in place | CONDENSE; MERGE (conclusion) |
| C-09, C-10 | §1 (C-10 also §3) | positive (incl. "b0, the all-fine set model") | REGISTER-REWRITE / CONDENSE |
| C-11, C-12 | §1 (plain) + §5.2 (full) | positive + N-F3 | CONDENSE |
| C-13 | §1, §4 | positive ("structural and conditional") + §6 consolidation | CONDENSE |
| C-14, C-15 | §1, §5.4 | null results in place | CONDENSE |
| C-16, C-17, C-18, C-19, C-20 | §2 (C-20 also §3 building blocks) | positive in place (incl. "all reported evidence uses the dense multiresolution branch") | CONDENSE (Related Work) |
| C-21 | §3 vocabulary ¶ | in place (inline definitions, R7) | CONDENSE |
| C-22, C-23, C-24 | §5.1 | in place (metrics, Pareto rule, task separation; F1 panel (c) reinforces C-24) | MERGE |
| C-25 | §3 fiber ¶ + F1 caption | positive ("'local' refers to token-to-atom readback…") | MOVE (figure) + CONDENSE |
| C-26 | §3 opening | positive ("a routing-recipe control that leaves the modules unchanged") | MERGE |
| C-27 | §3 equation core | in place (all definitions; merged/inlined displays mathematically identical) | CONDENSE |
| C-28, C-29 | §3 router/readout ¶s | in place (pre-stack keys/post-stack values; thin anchor; span carries all history dependence) | CONDENSE |
| C-30 | §3 (definition) + §5.1 (row names) | in place | CONDENSE / MERGE |
| C-31, C-33, C-35, C-37 | §4 | in place, statements verbatim | KEEP |
| C-32, C-34, C-36, C-38 | §4 one-sentence glosses | in place (C-38 incl. the L2048/B3 near-violation — Sol amendment; C-36 anchors: `tab:vram-quadratic-law`, `tab:vram-bank-steps`, appendix) | CONDENSE |
| C-39 | §4 opening + §6 Limitations | positive + consolidated | CONDENSE |
| C-40, C-41 | §5.1 (+ §5.2 opening) | "prespecified" register; positive (full-data five-seed cells; missing-not-imputed) | REGISTER-REWRITE / CONDENSE |
| C-42, C-43, C-44, C-45 | §5.2 | in place with N-F3; anchors: F2 + appendix matrix; C-45 incl. the B16 sentence | CONDENSE / MERGE |
| C-46 | — | deleted (meta-nonclaim; no empirical content) | DELETE (D-3) |
| C-47, C-48, C-49, C-50 | §5.2 (merged) | in place (incl. L2048/B3 near-violation; no comparison vs the censored b0 cell; both coefficient vectors) | MERGE |
| C-51 | — | deleted as duplicate; carried by C-44 | DELETE (M-6) |
| C-52, C-53 | §5.3 | in place (all numbers; no axis narration; binary entropy in words); anchors: appendix figure + `tab:two-candidate-routing` | CONDENSE |
| C-54 | §5.3 | in place ("several" zero-containing intervals re-verified post-FD-6); anchor: `tab:route-removal-nats` (appendix, regenerated) | CONDENSE |
| C-55 | §5.3 | finding only ("minor predictive carrier…"); anchor: appendix figure (FIG caption updated) | CONDENSE |
| C-56 | §5.3 | in place, D-9-anchored (cells.tsv numbers; descriptive wording) | CONDENSE |
| C-57 | — | deleted (forward pointer; content at §5.4) | DELETE |
| C-58 | §5.2 closing + §6 Limitations | positive scope sentence + consolidated nonclaims | MERGE |
| C-59, C-60 | §5.4 opening | null result in place (18 rows, incl. token, 0.000247 vs 0.90 gate, one context length); anchor: `tab:mqar-prototype-comparison` (appendix) | CONDENSE |
| C-61, C-62 | §5.4 | in place (proxy caveat; protocol; evaluator clause) | CONDENSE |
| C-63 | §5.4 | in place (four AR means in prose + exact decomposition); anchors: appendix AR tables + `tab:ar-decomposition` | CONDENSE |
| C-64 | §5.4 | in place (all gate intervals; gate formula → appendix per S-1) | CONDENSE |
| C-65, C-66 | §5.4 | in place | CONDENSE |
| C-67 | §5.4 | in place (paired differences + DiDs in prose); anchor: appendix bridge table | CONDENSE |
| C-68 | §5.4 | in place (complete-recipe causality; "consistent with") | CONDENSE |
| C-69 | §5.4 + §6 echo | in place (recipe-robust scoped null; dissociation sentence) | CONDENSE |
| C-70, C-71 | §5.5 opening | positive motivation + full task definition (incl. the supervision distinction) | CONDENSE |
| C-72 | §5.5 | in place (selection logic + inversion); anchors: `tab:lca-frontier` (KEEP) + appendix blur-frontier figure | CONDENSE |
| C-73 | §5.5 | in place — **24916 only** (N-F1) | CONDENSE |
| C-74 | §5.5 | in place (matched-quality tradeoff; host caveat one clause) | CONDENSE |
| C-75 | §5.5 | in place; anchors: appendix `tab:lca-topk-bandwidth` + moved figure | CONDENSE |
| C-76, C-77 | §5.5 (S-2 compressed) + appendix oscillation diagnostics | estimator-justification sentence + with-dropout numbers in place; controls/bitwise/single-seed probe → appendix (N-F2: 0.936±0.007 in main text; 0.880/0.941 seed-0 scope stated) | CONDENSE |
| C-78 | §6 Limitations | the ~7× wall-clock with launcher qualifier (S-2) | MOVE-TO-LIMITATIONS |
| C-79 | §5.5 | in place with the full qualifier stack (N-F2 scoping) | CONDENSE |
| C-80 | redistributed: (i)/(iii) carried at §5.5 results; (ii) → the S-5 sentence in §5.5; (iv) → §6 Limitations | positive + consolidated; the claim-boundary section is gone per AD-1 | DELETE (unit) with named carry |
| C-81, C-82 | §6 (C-81) + §5.4 verdict (C-82) | in place / scope clause | MERGE |
| C-83 | §6 future directions (unique copy; 0.985 stated once, no internal ID) | in place with all D-4 conditions | MERGE |
| C-84 | §5.5 | S-4 numeric register (all eight number groups; complete-recipe causality only) | CONDENSE |
| C-85, C-86, C-87 | §6 concluding paragraph | in place (Sol 4.19 list) | MERGE |
| C-88 | §6 future directions | one clause (0.68/0.44/0.54 → pointer to `tab:lca-quadratic-share`) | CONDENSE |
| C-89 | §6 future directions | in place ("keeps the equations and the quadratic class") | CONDENSE |
| C-90 | — | deleted; carried by C-83's §6 sentence | DELETE (D-4) |
| C-91 | appendix paragraph (FD-7) + §6 scope clause | appendix + Limitations clause ("one tokenizer, one training budget") | MOVE |
| C-92 | §6 future directions (fixed-VRAM sentence); duplicate deleted | in place | MERGE + DELETE (D-4) |
| C-93…C-100 (App A definitions) | App A, unchanged | appendix | KEEP (no action); App A additionally receives `fig:set-dictionary-architecture`; two rename-mapping sentences added (p_next; head index u) |
| C-101…C-127 (App B theory, incl. `rem:what-is-proven`, limitations, oscillation note) | App B, unchanged | appendix | KEEP (no action); one Γ(n) mapping sentence added; App B's oscillation paragraph absorbs the S-2 moved controls (it already carries a version) |
| C-128…C-134 (App C tables/provenance/compute) | App C, unchanged | appendix | KEEP; App C.1 receives the matrix table + both AR tables **with the provenance-sentence repair** (name cells.tsv + `audit/MRP_2_natural_ar_hits.md`); `tab:route-removal-nats` regenerated (FD-6) |
| C-135 (App D token MLP) | App D, unchanged | appendix | KEEP |
| C-136…C-145 (App E: diagrams, glossary, history, regime map, diagnostics figures, MQAR table, calibration, top-k table) | App E, unchanged | appendix | KEEP; App E.1 receives `fig:benchmark-lm-paths` **with its heading updated (3785–3788)**; App E receives `fig:sd-blur-path-frontier`, `fig:lca-l4096-trajectories`, `fig:lca-blur-frontier`, `fig:lca-topk-bandwidth`; `fig:sd-mechanism-allocation` caption gains the FIG sentence; the seed-0 dropout-probe number (0.9412) may be recorded in E.3/E.8 with its seed-0 scope (N-F2 relocation; audit is the source); the glossary gains the V-1 row |
| NC-01 | §1 (the one literal guard) + §6 | positive + one negation, stated once | REGISTER-REWRITE |
| NC-02 | §1/§3/§5.2 ("b0, the all-fine set model") + §6 clause | positive + consolidated | CONDENSE |
| NC-03, NC-04, NC-05 | §5.2 at point of use (N-F3 wording) + §6 echo | positive + consolidated | CONDENSE |
| NC-06 | §5.3/§5.4 ("allocation dependence") + §6 | positive + consolidated | CONDENSE |
| NC-07 | §5.4 (the nulls themselves) + §6 | in place | CONDENSE |
| NC-08, NC-09, NC-10, NC-11 | §5.4 / §5.1 / §5.5 at point of use | in place (gate role, proxy caveat, dissociation, no-pooling) | CONDENSE |
| NC-12 | §5.5 (calibration sentence + recipe boundary) + §6 | in place | CONDENSE |
| NC-13 | §5.5 (scoped finding) + §6 ("sparsity would have to move into scoring itself") | in place + consolidated | CONDENSE |
| NC-14, NC-15 | §4 ("structural and conditional"; in-theorem clause) + §6 | positive + consolidated | CONDENSE / KEEP |
| NC-16 | §5.4 | in place (exact decomposition) | CONDENSE |
| NC-17, NC-18 | §5.5 (+ Abstract for NC-18) | positive (tradeoff wording; endpoint parity with token's higher best-of-trajectory) | CONDENSE |
| NC-19 | §5.4/§5.5 | in place (coupling caveat) | CONDENSE |
| NC-20 | §6 clause + appendix protocol paragraph | consolidated + appendix | MOVE (FD-7) |
| NC-21 | §6 + appendix diagnostics | consolidated + appendix | MOVE-TO-LIMITATIONS |
| NC-22 | §5.3 | in place, D-9-anchored | CONDENSE |
| NC-23 | §5.3 | in place (co-occurrence clause) | CONDENSE |
| NC-24 | §5.5 (one clause, twice: frontier + reverse bridge) | in place | KEEP (R1 permission) |
| NC-25 | §5.5 | positive ("complements … controlled diagnostic") | CONDENSE |
| NC-26 | §5.4 one clause + App E.5 prose | in place (scoped) | CONDENSE |
| NC-27, NC-28, NC-29 | §3 | in place (empty fiber → zero route; thin anchor; "local" = readback) | CONDENSE |
| NC-30 | §6 Limitations + App C compute | consolidated + appendix | MOVE-TO-LIMITATIONS (S-2) |

## 7. Savings against the budget

**Reconciliation with the corrected Phase-3 arithmetic (Sol 03 §7.2 — accepted):** the Phase-2 map's listed section subtotals sum to ≈9.07 pp (non-float 7.94 + floats 1.13), not the 9.9–10.6 I stated; the 0.80 pp discrepancy was an arithmetic error in my §4 summary (the per-section table's prose column totals 7.94, not 8.57/8.74 — Sol's recomputation is correct, and the manifest adopted it). This revised map replaces that bottom-up estimation with the top-down AD-1 budget: the §1 allocations are the arithmetic, and every §2 unit targets its section's allocation.

**Projected landing (from §1, restated arithmetically):**
0.60 (title+abstract) + 0.90 (Intro) + 0.35 (Related) + 1.35 (Model incl. F1) + 0.65 (Theory) + 0.40 (Setup) + 1.50 (WikiText-2 incl. F2) + 0.50 (Groups) + 0.50 (Recall) + 1.30 (LCA incl. `tab:lca-frontier`) + 0.55 (Discussion/Conclusion) = **8.60 pages**, which satisfies ≤8.7 with 0.10 slack to the safety target and 0.40 to the hard 9.0 limit. Against the 21-page baseline this is a 12.4-page reduction, exceeding the required 12.3 by 0.1 — the margin comes from structural removals the old map lacked (both claim-boundary sections, the Future Work section, four merged subsections, seven floats out against two new compact floats in).

**Why this landing is credible where the old map's was not:** the main-text float inventory is now exactly F1 (≈0.25, inside Model's 1.35), F2 (≈0.40, inside 5.2's 1.50), and `tab:lca-frontier` (≈0.28, inside 5.5's 1.30) — 0.93 pp of floats total vs 2.8 in the baseline; the two largest prose masses (old 4.8 at 62→~30 retained lines per S-2; old 4.9's 88 lines → a 9-line register + redistribution) are cut by binding scope directives (S-1…S-5) rather than by my estimates; and the register pass (§3) is length-neutral-to-negative on every retained unit.

**If the compile exceeds 8.7, budget lines absorb in this order (each reversible, none touching evidence):**
1. **Merge §4 into §3** as its final part (AD-1-sanctioned): saves the section heading + spacing ≈ 0.05–0.10.
2. **Related Work 0.35 → 0.30**: compress the second differentiation sentence; the five-work statement stays.
3. **§5.3 Groups 0.50 → 0.45**: drop the two-candidate derivation clause (the numbers stay); the consistency-check sentence stays.
4. **F1 panel (c) dropped** if the figure runs over its height: ≈ 0.03–0.05 (C-24 then rests on §5.1 prose alone — acceptable; panel (c) is marked optional in AD-4).
5. **Future-direction sentences 4 → 3** in §6: merge the fixed-VRAM and aggregation-operator sentences; all C-83 content stays.
6. If still above **9.0** after (1)–(5): **stop and report to the author.** No further structural cuts exist inside this map: the non-movable floor is F2's main-text statistical register + the exact PPL/VRAM pair (H1/H2), `tab:lca-frontier` (H3/H4), the §5.4 recall-probe numbers (S-1 list, H5/H6), the §5.5 reverse-bridge register (S-4 list, H9), the calibration sentence (H11), and the §6 Limitations consolidation (guardrail 28). Guardrail 30 checks on the compressed whole — in particular F2+prose sufficiency — belong to Sol's Phase-3b review.

*End of Phase 2b deliverable. Structure: AD-1 skeleton at 8.60 ≤ 8.7 (§1); every active source unit mapped with exactly one action (§2); all 302 register hits classified (§3); notation discipline with seven collision resolutions and the V-1 rule (§4); ten current floats disposed plus panel-level F1/F2 specifications, FD-6 regeneration and the FIG caption sentence (§5); all 145 claim IDs and 30 nonclaim IDs placed (§6); savings reconciled to Sol's corrected arithmetic with an ordered overage protocol (§7). No manuscript, figure, table, script, or checklist file was modified.*

