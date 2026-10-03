# 10 — Semantic Audit (Kimi k3-max), editorial reconstruction vs frozen original

**Sources differed:** `out/final_paper_bundle/overleaf_ready/example_paper_conference_flat.tex`
(frozen, SHA-256 `93d35398…3155`, "O:" refs) vs `.paper-edit/paper_9p.tex` post-reconstruction
+ mechanical pass ("E:" refs; 3672 lines). Ledger `01-claim-ledger.md`; baseline `05` +
repairs `06b`; plan/decisions `08`/`09`; mechanical report `09c`; appendix scan `08a`.

**Read coverage / tooling caveat (material to what is first-hand):** in this session, Read
pagination was non-functional (first ~100k chars per file only) and Grep/Glob exclude the
ignored paths. First-hand reads: O:1–1625 (all active main text), E:1–1665 (**all** main
text; `\appendix` at E:1308; App A through `sec:routing-operator`), ledger C-01…C-112.
Second-hand (inherited) verification for E:1666–3672 and O-appendix: the 09c mechanical
report's digit-inspected self-diff (336 removed / 249 added lines, every digit-carrying line
classified), the 05 audit's coverage table, and 08a's appendix inventory. Every inherited
item below is marked **[inh]**; every inherited item was cross-checked for consistency
against its reachable main-text or App-A-head counterparts. The F2 *graphic itself* (PDF)
is outside tool reach; its audit is by caption + the 09 regeneration plan **[pending Sol
visual audit]**.

## 1. Executive verdict and counts

**Verdict: PASS — no CRITICAL, no HIGH. 2 MEDIUM, 7 LOW (+4 informational notes).**
The reconstruction preserves every headline claim, theorem statement, negative result, and
bounding nonclaim at source strength or its 05/06b-authorized strength. Both MEDIUMs are
one-clause repairs (§3.2). Claim accounting: 145 C-entries — 133 preserved (≈45 with
authorized change), 5 deleted-authorized (C-46 D-3, C-51 M-6, C-57 merge, C-90 D-4, and
C-19's §2 sentence, newly authorized by 09/E10/AC-17), 0 silently dropped, 7 carried with
accepted baseline LOW compressions. 30/30 NCs preserved at point of use and/or §6.

| Severity | Count | IDs |
|---|---|---|
| CRITICAL | 0 | — |
| HIGH | 0 | — |
| MEDIUM | 2 | RM-1, RM-2 |
| LOW | 7 | RL-1…RL-7 |
| Informational | 4 | RI-1…RI-4 |

## 2. Mandated re-checks (all seven audit requirements)

**(1) Claim preservation / special attention.**
- **NC-05 3/1/6 register** — consistent at every mandated site: Intro (words, code-free)
  E:146–153; F2 caption (named islands) E:553–557; §5.2 prose E:575–579; §6 E:1251–1252.
  No stale 4/10 anywhere. The new Intro sentence "of the four larger configurations, only
  one individually excludes zero" (E:149–150) is **verified correct** against the
  regenerated paired register (of L2048/B4, L3584/B3, L3584/B4, L4096/B3 only L4096/B3
  excludes zero; L3584/B3 −51.8±54.9 overlaps).
- **M-3 PPL-only qualifier** — LANDED, code-free (E:150–153): "The paired comparison
  concerns perplexity: at two of the three configurations that exclude zero in its favor,
  the mostly-fine configuration's peak memory is slightly higher than token attention's
  (Figure~\ref{fig:sd-matrix-delta}b)." "Two of the three" matches the +78/+98 MiB cells
  (L512/B3, L512/B4) vs L4096/B3. ✓
- **Thin-anchor §6 sentence** (E:1241–1247) — frames the anchor as a restriction with a
  cost ("a routing failure leaves the model without a contextual fallback, as the
  calibration sequence … illustrates"). Non-strengthening: it claims no new result and the
  illustration is apt (a token-and-position predictor is at chance on LCA). ✓
- **AdaMRA paragraph** (E:199–210) — within the arXiv:2108.04962 license verified in 08§F:
  per-head K/V compression at different rates ✓, per-query single-resolution selection via
  learned router ✓, kernel/linear-complexity layer ✓, LRA benchmark ✓, "without seed-level
  statistics" ✓. The +4.32/+3.66/≈10.4×/≈20%-at-4K numbers are omitted (no license needed
  for omission). The four contrast points match 08§F (i)–(iv). No external overclaim. ✓
- **M-1** (Student-t conventions in words, no seed-count `n`): intact at E:523–527. ✓
- **M-2** "(both seed 0)": intact at E:807. ✓
- **M-4**: the S-5 sentence reads "with b25 reached $0.936$ on one seed and
  $0.8956\pm0.0407$ over three seeds" (E:766) — attribution to **b25** intact; the
  row→configuration pass did not disturb it (09c mapped "the b25 row"→"b25", and "b25" is
  a label, not the schema word). 0.936/0.8956±0.0407 not attributable to b75 anywhere. ✓

**(2) Theorem equivalence.**
- **Thm 1** (E:396–404 vs O:497–505): only the authorized defined-term substitution
  ("active `anchor_span` model" → "anchor–span readout model"); statement + kernel caveat
  otherwise identical. ✓
- **Thm 2** (E:413–422 vs O:515–524): statement identical. ✓
- **Thm 3** (E:433–463 vs O:535–562) — **algebra verified independently**:
  A_set/(BKHL²) = (1−ρ)(M_f/L)² + ρ(M_c/L)² with M_g = (L−w_g)/s_g + 1 = L/s_g + O(1),
  giving (1−ρ)/s_f² + ρ/s_c² + O(L⁻¹); at (s_f,s_c)=(1,2): (1−ρ) + ρ/4 = **1−3ρ/4** ✓
  (= source's 1−3p/4). A_route^dense/(BHL²) = (1−ρ)(M_f/L) + ρ(M_c/L) =
  (1−ρ)/s_f + ρ/s_c + O(L⁻¹); at (1,2): **1−ρ/2** ✓ (= source's 1−p/2). The w_g-dependence
  is correctly absorbed by O(L⁻¹). The statement itself prints the reduction ("For the
  reported banks … these read 1−3ρ/4 and 1−ρ/2"). p→ρ consistent in main text [inh: App B
  propagation ×16 per 09c; Boltzmann-law p(τ) untouched; ρ collision-free]. "Constant-factor
  … named score tensors, not total peak VRAM" caveat kept twice (E:458–460, 469–471). ✓
- **Thm 4** (E:473–479 vs O:581–584): content identical; A(n) naming added per AC-41
  ("the set-score count of Theorem 3 at that allocation" — A(n) = A_set/(BK); the
  identification is correct up to the stated per-block/per-sequence constant; see RL-note
  in coverage). Conditionality sentence kept verbatim. ✓
- **Gloss relocations (E21/AC-40,43):** all five empirical items landed in §5.2 — 0.015
  fit (E:608–610), 2.4–2.6 bank-step ratio with L≥1024/complete-chain scope (E:610–612),
  8/10 premise satisfaction incl. L512/B16 nuance (E:589–592), L1024/B4 failure (E:592–593),
  L2048/B3 within-one-Student-t-interval violation (E:593–594), "which interior allocation
  wins is an empirical question" (E:486). Theorem glosses now carry no experiment IDs. ✓

**(3) Numerical identity.** Every number in E's reachable text traced exact to source or
authorized register: frontier pair 916.4±27.1/17.7 GiB vs 942.8±15.6/18.2 GiB; b50
893.2±39.3/40.4 GiB; coefficient vectors 1.01/0.82/0.64/0.45/0.25 vs 1/0.81/0.63/0.44/0.25;
mass ranges 0.63–0.69/0.83–0.88/0.50–0.51 + 53/53; route-removal 2.9–3.2, 4.0→1.0–1.3,
exactly two zero-containing coarse-removal islands (L1024/B4, L2048/B3); D-9 anchors
2.64/0.0753/0.2691; AR means ×4, decomposition −0.0155=+0.0104−0.0259 at 7.6%, gate
triplets, bridge +0.174/+0.146/+0.233 and DiDs, cross-recipe +0.0718/+0.0495 and −0.1708;
ablations 3.53/0.33, +2.91/+0.17, 3.85/0.38, 3.42/0.60; MQAR 18/0.000247/0.90; LCA
cascade 0.483–0.524/0.498/0.827/0.787-vs-0.903/0.985/0.936/0.8956±0.0407/0.9443±0.0317/
0.8171±0.0114; ΔVRAM −12.5/−21.1/−26.2 and −7.5/−13.7; 33746 vs **24916** (N-F1 fix
intact); dropout-free 0.9448±0.0029 vs 0.9461±0.0315, 17925 vs 20766, ±0.003 vs ±0.019 vs
±0.0315 ("sixfold/tenfold" arithmetic ≈6.3×/10.5× OK), 0.9680±0.0046 vs 0.9448, −38.5% vs
−28.1%; N-F2 scoping intact (0.936±0.007 three-seed; 0.880 labeled single-seed control,
E:838–839); reverse-bridge eight number groups + token 990.6±15.0 (+4.8%) + controls
1125.0±42.5/+31% and 1209.3±86.7 vs 1205.4±73.4; oscillation 0.8382/0.9407/0.7570/≈0.15/
0.61–0.93/0.825–0.971; with-dropout 0.9222±0.0085/0.9077±0.0191 vs 0.9702±0.0010/
0.9344±0.0276. R11 pointer-compressions [inh: 09c digit-inspected; L4096 set verified
present at primary site E:825–842; L2048 dropout-free set at App B primary per spec].
**No numerical mutation found.**

**(4) b_lm.** Main-text readout is bias-free (E:366–372). The proof edit
"anchor and the bias cancel" → "the anchor cancels" is **mathematically correct** for the
bias-free head: ℓ_t(x)−ℓ_t(x′) = W_lm(h⁽⁰⁾+W_o r_t(x) − h⁽⁰⁾−W_o r_t(x′)) =
W_lm W_o(r_t(x)−r_t(x′)); the anchor cancels because both histories share the current
token and position. Four-site internal consistency (eq:readout-appendix,
sec:mrp6-anchor-span, the factorization proof, cor:loss-sensitivity-pooling premise;
glossary already no-bias; `b_lm` count 4→0) [inh: 09c item C1; code-verified bias=False
per 09]. ✓

**(5) Mechanical passes.** Em-dash: no ` --- ` in active reachable prose; the two residuals
are inside the inactive `\iffalse` block (allowed); the `& --- \\` table glyph (E:~2834)
correctly left [inh: 09c]. Row→configuration: no experiment-schema "row" survives in
reachable active text; protected senses intact (matrix row E:1414; figure-matrix "Rows are
context lengths" E:546; "18 primary rows" E:674 correctly kept as a run count — 6
configurations × 3 seeds; "Model row &" table headers preserved per spec [inh]). No claim,
qualifier, or interval altered by either pass in reachable text [appendix: inh 09c]. ✓

**(6) Negative results / nulls / censored cells / nonclaims.** Censored = missing, not
imputed: defined at first use E:538–540, F2 "nothing is imputed" E:561–562, feasibility-
not-win E:615–619 + E:1253–1254. MQAR null, AR local null + exact decomposition, gate
failure, bridge null + both caveats, cross-recipe confound, ablation noncircuit guard,
recipe-robust null verdict, aggregation↔recall dissociation, top-k null scoped to dense
scoring/current implementation, no-parity-for-dropout-rows guard, checkpoint-selection
qualifier, host-variance caveats (E:865, E:1265–1266), tokenizer never-run nonclaim
[§6 scope clause E:1240; appendix paragraph inh] — all intact and correctly scoped. ✓

**(7) Regressions of 05 findings:** none. M-1…M-4 all in place (above). Accepted baseline
LOWs (L-3…L-25) stand as authorized; none worsened.

## 3. Findings (CRITICAL → LOW), with surgical repairs

### MEDIUM

**RM-1 — QUALIFIER_LOSS (C-39/C-13 theory-scope nonclaim enumeration no longer appears as
a set).** O:476–495 + O:161–163 carried the explicit enumeration ("assert no PPL win, no
token-attention equivalence, no subquadratic complexity, no intrinsic out-of-memory
theorem"); the 05 baseline kept it at E:354–355 and E:1188–1191. The reconstruction's §4
preamble (E:391–394) keeps only "all structural or conditional", and §6 (E:1247–1250)
carries the different caveat set (named-tensors-not-VRAM, allocator behavior, no intrinsic
feasible length, no winner-picking). Every member survives *somewhere* (subquadratic:
E:86–87, E:1271–1272; token-equivalence-of-b0: structural form E:1253; recall: nulls
E:1255–1257), but the guard that the **theory itself** asserts no empirical win is nowhere
explicit. A hostile reader can note the paper never states its theory proves no PPL
ordering / no b0↔token equivalence.
*Repair (one sentence, §4 preamble E:391–394):* append after "all structural or
conditional": ": they assert no perplexity ordering, no token-attention equivalence, no
subquadratic complexity, and no intrinsic memory bound". No numbers; no other change.

**RM-2 — CONDITION_LOSS / minor SCOPE_EXPANSION (C-14, Intro).** E:163–165: "a synthetic
associative-recall task stays near chance for every configuration, and a natural
repeated-bigram evaluation finds no set-specific recall advantage under either routing
recipe." The MQAR null lost its local-recipe conditioning while the adjacent AR null keeps
"under either routing recipe"; a reader can infer MQAR also ran under the global recipe
(it did not — O:163–164 scoped it, and §5.4 E:674–675 still does).
*Repair:* insert "under the local routing recipe" after "every configuration" at E:164
(four words, code-free, E1-compliant).

### LOW

- **RL-1 (C-01, abstract):** "separate banks, set stacks, and routers … concatenated"
  dropped from the abstract (E:83–86); full structure intact at E:122–124. Compression,
  not drift. No repair needed.
- **RL-2 (C-06/C-15, Abstract+Intro):** the non-AR-localization sub-clause ("b25's small
  all-target gain comes from non-recall targets") dropped at headline level; intact at
  point of use (E:700–704). No repair needed (optional: append "with the small local-recipe
  all-target gain localized to non-recall targets" at E:165 if space allows).
- **RL-3 (C-34, Thm-2 gloss):** gloss de-referenced (Lemma `prop:empty-strict-past-fibers`
  and Corollary `cor:topology-limited-routing-capacity` pointers dropped at E:424–431);
  content and 2/4 ceilings intact, instantiation-marked per E2. Navigational only.
- **RL-4 (C-36):** the explanatory clause "the small excess is the bias/mask tensors
  (Proposition `prop:refined-memory-law`)" did not survive the §4→§5.2 relocation (fit
  claim itself intact at E:608–610). Optional one-clause repair: append "; the small
  excess over the coefficient is the bias and mask tensors counted in
  Proposition~\ref{prop:refined-memory-law}" at E:610.
- **RL-5 (Intro register):** "configuration" now denotes both blur allocations and
  (length,batch) islands in code-free prose (E:141 "nine of ten configurations" = islands;
  E:140 = blur). Precise register ("islands") intact in §5/captions. Optional: E:141 →
  "in nine of the ten sequence-length/batch configurations".
- **RL-6 (new clauses since baseline; verified safe):** "direct all-past atom selection
  was not tested" (E:681) — true scope-limit (MQAR ran local-only), conservative;
  "this small direct cost is specific to the mostly-fine allocations" (E:657–658) —
  restates the source's rising coarse-removal trend; "of the four larger configurations,
  only one individually excludes zero" (E:149–150) — verified against the regenerated
  paired register. No action.
- **RL-7 (terminology):** abstract "best-checkpoint accuracy" (E:96) vs the defined term
  "best-of-trajectory" (§5.5/§6/glossary). Optional one-word harmonization.

### Informational (no action)

- **RI-1:** `$b_{\mathrm{row}}$`/`$b_{\mathrm{token}}$` math subscripts (E:~2321) retain
  the old schema word inside a symbol [inh: 09c uncertain-list]; renaming math symbols was
  out of the approved map.
- **RI-2:** `Lemma~\ref{prop:empty-strict-past-fibers}` environment/label type mismatch —
  pre-existing (08a), unchanged by this pass.
- **RI-3:** residual `& --- \\` missing-data glyph cell (E:~2834) correctly exempt from the
  em-dash ban [inh: 09c].
- **RI-4:** F2 in-figure CI-exclusion markers: caption legend verified (E:558–560:
  thick frame + corner triangle = excludes zero in favor of b25; thin dotted frame =
  overlaps zero); the PDF glyph rendering itself awaits Sol's visual audit (09 assigned
  it; no report in my inputs).

## 4. Claims now supported only by appendix material

- C-36's residual-explanation clause (NEW since baseline — see RL-4); the 0.015 and
  2.4–2.6 claims themselves remain in main text (E:608–612).
- C-34's supporting Lemma/Corollary (de-referenced gloss; NEW since baseline — RL-3).
- C-47's full seven-island numeric list (F2 + App C matrix; baseline L-3 deferral stands).
- C-52's within-island blur-slope detail; C-53's coarse-mass drift clause (baseline
  L-5/L-6, accepted).
- C-62's frequency/lag-bin inferential detail (lost entirely in baseline; L-7 accepted).
- C-77's token seed-determinism / set best-range 0.916–0.932; the seed-2 0.9114/0.9636
  illustration (baseline L-10, accepted; the latter lost entirely).
- C-88's tensor-shape detail (App C `tab:lca-quadratic-share`; triple 0.68/0.44/0.54 in
  main text E:1271–1275 ✓).
- C-91's registered-protocol details (FD-7 appendix paragraph [inh]; §6 scope clause
  E:1240 ✓).
- NC-23 (App B; main text keeps the hedged "supports a complementarity reading" E:653,
  matching source strength).
- All Tier-A/B proof content (C-102…C-127) and App A implementation detail (C-93…C-100):
  appendix-only by design [inh].

## 5. New content in E with no original-license check

All new content is author-authorized (09) or verified conservative: title (E-1); Intro
reconstruction incl. the words-register and the RL-6 sentences (E-3 clarification;
register verified); AdaMRA paragraph (E-12; within license, §2 above); §3
general-architecture-first presentation incl. "pooled set state", query/score-mode
definitions (E2/E14/E16); Thm-3 general stride forms + ρ rename + Thm-4 A(n) naming
(E-2/AC-38/AC-41; algebra verified); §5.1 b$q$ definition (plan C); §5.2 relocated
theory-checks (E21); §6 thin-anchor tradeoff sentence (E11; non-strengthening); F2
CI-exclusion markers + legend (E-4/E8; data source = regenerated paired register, no
recomputation); mechanical renames/punctuation (09c). **No NEW_UNSUPPORTED_SYNTHESIS.**
The only genuinely new *factual* clauses are the three RL-6 items, all verified true to
the source register.

## 6. Claim-coverage table

O = original lines; E = edited lines (direct-read; appendix E-locations approximate/inh).
P = preserved; P-AC = preserved with authorized change; DEL-A = deleted-authorized.

| ID | O loc | E loc | Status | Sev | Note |
|---|---|---|---|---|---|
| C-01 | 82–88 | 83–86, 117–125 | P-AC | RL-1 | abstract structure clause compressed; §1 intact |
| C-02 | 88–90 | 86–87, 112–113 | P | — | both halves |
| C-03 | 92–99 | 87–92, 138–154, 553–557, 568–579 | P-AC | — | 3/1/6 register all sites |
| C-04 | 99–101 | 90–92, 144–146, 538–540, 614–619 | P-AC | — | comparator scope at E:617 |
| C-05 | 101–105 | 93–96, 825–842 | P | — | full qualifier stack |
| C-06 | 106–111 | 96–98, 163–165, 686–742 | P-AC | RL-2 | localization at §5.4 |
| C-07 | 111–114 | 98–99, 156–162, 388–486 | P | — | |
| C-08 | 114–116 | 100–102, 1293–1296 | P | — | |
| C-09 | 121–130 | 107–115 | P | — | |
| C-10 | 132–141 | 117–131, 508–510, 1253 | P-AC | — | b0≠token via §5.1/§6 |
| C-11 | 143–150 | 138–154 | P-AC | — | 9/10 + four larger configs (words) |
| C-12 | 150–154 | 144–154 | P | — | both halves |
| C-13 | 156–163 | 156–162, 391–394, 1247–1250 | P-AC | RM-1 | enumeration compressed |
| C-14 | 163–164 | 163–164, 674–684 | P-AC | RM-2 | Intro lost local-recipe scope |
| C-15 | 164–168 | 164–165, 686–742 | P-AC | RL-2 | |
| C-16 | 186–191 | 188–192, 217–220 | P | — | primary-objects contrast kept |
| C-17 | 193–204 | 193–198 | P | — | five differentiators kept |
| C-18 | 206–211 | 210–215 | P | — | "single exact-dense forward pass" kept |
| C-19 | 213–220 | — (App A 1586–1591) | DEL-A | — | authorized E10/AC-17; appendix-carried |
| C-20 | 234–247 | 196–198 | P-AC | — | as baseline (deep contrasts in App E) |
| C-21 | 247–255 | 308–346, 281–282, 126–131, 508–510 | P | — | three-way distinction inline, stronger |
| C-22 | 255–257 | 519–527 | P | — | M-1 intact |
| C-23 | 258–260 | 381–386 | P | — | |
| C-24 | 264–277 | 494–502 | P | — | task separation kept |
| C-25 | 279–290 | 243–257, 301–302 | P | — | NC-29 clause in F1 caption |
| C-26 | 295–301 | 532–535, App A | P-AC | — | recipe identified code-free |
| C-27 | 303–443 | 226–379 | P | — | general-first rewrite; displays verified |
| C-28 | 403–409 | 324–326 | P | — | pre-stack key / post-stack value kept |
| C-29 | 444–450 | 375–379, 506 | P | — | |
| C-30 | 466–468 | 281–282 | P | — | |
| C-31 | 497–505 | 396–404 | P | — | defined-term substitution only |
| C-32 | 507–513 | 406–411 | P | — | ablation license intact |
| C-33 | 515–524 | 413–422 | P | — | statement identical |
| C-34 | 526–533 | 424–431 | P-AC | RL-3 | 2/4 ceilings kept, instantiation-marked |
| C-35 | 535–562 | 433–463 | P | — | algebra verified; ρ rename consistent |
| C-36 | 564–579 | 465–471, 601–612 | P-AC | RL-4 | 0.015 + 2.4–2.6 relocated intact |
| C-37 | 581–584 | 473–479 | P | — | A(n) naming correct up to BK factor |
| C-38 | 586–594 | 481–486, 589–595 | P-AC | — | 8/10, L1024/B4, L2048/B3 interval, minimizer |
| C-39 | 476–495 | 391–394, 1247–1250 | P-AC | RM-1 | see finding |
| C-40 | 598–613 | 504–517 | P | — | no-pooling rule verbatim-strength |
| C-41 | 618–633 | 532–540 | P | — | censored defined at first use |
| C-42 | 654–675 | 568–579 + F2 caption | P | — | counts + caveat intact |
| C-43 | 677–686 | 597–600 | P | — | b100 magnitude kept |
| C-44 | 688–696 | 614–619, 1253–1254 | P | — | "feasibility result, not a measured win" |
| C-45 | 698–708 | 570–571, 581–588 | P | — | both token-favoring islands named |
| C-46 | 710–721 | — | DEL-A | — | D-3 |
| C-47 | 726–745 | 583–588 | P-AC | — | qualitative + exceptions; L-3 deferral stands |
| C-48 | 747–763 | 583–595 | P | — | Pareto-vs-premise separation kept |
| C-49 | 768–780 | 597–607 | P | — | |
| C-50 | 781–787 | 601–607 | P-AC | — | both vectors exact; L-4 accepted |
| C-51 | 789–797 | 614–619 | DEL-A | — | M-6 |
| C-52 | 802–825 | 624–641 | P-AC | — | L-5 accepted |
| C-53 | 826–841 | 629–639 | P | — | mass ranges + 53/53; L-6 accepted |
| C-54 | 844–860 | 643–660 | P | — | exact zero-cell count; complementarity both halves |
| C-55 | 861–878 | 649–660 | P | — | "rather than replacing the fine path" |
| C-56 | 887–891 | 662–669 | P | — | all five D-9 anchors |
| C-57 | 891–896 | — | DEL-A | — | merged into §5.4 |
| C-58 | 901–907 | 575–577, 1240–1267 | P | — | |
| C-59 | 907–919 | 674–684 | P | — | 18 rows, 0.000247, 0.90 gate, scope |
| C-60 | 921–927 | 675–684 | P | — | "including token" kept |
| C-61 | 932–938 | 686–691 | P | — | proxy caveat kept |
| C-62 | 940–953 | 691–695 | P-AC | — | L-7 accepted |
| C-63 | 955–985 | 697–704 | P | — | means + exact decomposition |
| C-64 | 987–1005 | 704–711 | P | — | gate + three intervals |
| C-65 | 1007–1015 | 712–714 | P | — | |
| C-66 | 1019–1027 | 716–719 | P-AC | — | L-8 accepted |
| C-67 | 1028–1061 | 719–729 | P | — | "on observed means" kept |
| C-68 | 1063–1072 | 729–736 | P | — | complete-recipe causality |
| C-69 | 1074–1082 | 737–742 | P | — | verdict + dissociation |
| C-70 | 1087–1100 | 747–749, 755–757 | P | — | supervision distinction kept |
| C-71 | 1100–1109 | 749–758 | P | — | complement/no-NL-conclusions |
| C-72 | 1114–1124 | 772–777 | P | — | selection numbers + inversion |
| C-73 | 1128–1140 | 784–791 | P-AC | — | 24916 only (N-F1); admission clause authorized-drop |
| C-74 | 1142–1160 | 792–801 | P-AC | — | tradeoff-not-Pareto + host caveat; L-12 accepted |
| C-75 | 1162–1172 | 801–810, 1260–1262 | P | — | M-2 "(both seed 0)" intact |
| C-76 | 1175–1195 | 812–821 | P-AC | — | S-2 split intact; L-10 accepted |
| C-77 | 1196–1232 | 821–825 | P-AC | — | no-parity guard kept |
| C-78 | 1233–1236 | 1266–1267 + App C | P | — | launcher qualifier kept |
| C-79 | 1238–1263 | 825–842 | P | — | every qualifier; N-F2 scoping intact |
| C-80 | 1313–1335 | 784–842, 1240–1267 | P-AC | — | four items distributed at full strength |
| C-81 | 1337–1338 | — (840–842) | P-AC | — | L-13 accepted; budget-binding kept |
| C-82 | 1339–1341 | 741–742, 1257–1258 | P | — | |
| C-83 | 1341–1348 | 1275–1280 | P | — | 0.985 twice (as baseline) |
| C-84 | 1350–1396 | 844–865 | P | — | all eight number groups + caveats |
| C-85 | 1769–1775 | 1285–1288 | P | — | |
| C-86 | 1777–1785 | 1288–1290 | P-AC | — | L-20 accepted; split in same section |
| C-87 | 1787–1796 | 1291–1296 | P | — | |
| C-88 | 1805–1818 | 1271–1275 | P | — | 0.68/0.44/0.54 + pointer |
| C-89 | 1820–1827 | 1269–1272 | P-AC | — | FlashAttention citation restored (06b); L-15 accepted |
| C-90 | 1829–1844 | — | DEL-A | — | D-4 |
| C-91 | 1846–1863 | App [inh] + 1240 | P-AC | — | NC-20 intact |
| C-92 | 1865–1890 | 1280–1283 | P | — | fixed-VRAM item kept |
| C-93…C-100 | App A | 1310–1665 + tail [inh] | P | — | constants/anchor/banks/fibers/pooling/stacks/routing verified to E:1665 (λ-rename visible E:1547–1553; score-mode equivalence E:1625–1627); readout/diagnostics tail + b_lm removal + p_next mapping sentence inh via 09c/06b |
| C-101…C-127 | App B | App B [inh] | P | — | statements/proofs inh via 09c diff; ρ/η/λ/β renames enumerated; S-2 controls paragraph kept; L-1 fix pre-verified |
| C-128 | 3346–3356 | App C.1 [inh] | P | — | provenance paragraph untouched by 09c |
| C-129…C-131 | 3376–3605 | App C [inh] | P-AC | — | legacy-disposition longtable→paragraph; nonclaim content kept per 09c; `\iffalse` blocks md5-intact |
| C-132, C-133 | 3607–3683 | App C [inh] | P | — | 513 rows; 42 min vs 4.9 h ≈7× kept |
| C-134 | 3685–3702 | App C [inh] | P | — | |
| C-135 | 3763–3776 | App D [inh] | P | — | |
| C-136 | 3781–3783 | App E.1 [inh] | P | — | |
| C-137 | 3785–3837 | App E.1 [inh] | P | — | caption symbol rename h^λ per 09c |
| C-138 | 3846–3878 | App E.2 [inh] | P-AC | — | glossary trimmed to definition+pointer; code-literal sentence fixed; V-1 row kept |
| C-139 | 3880–4003 | App E.3 [inh] | P-AC | — | Research History 139→~60 lines per authorization; vocabulary definitions + tokenizer nonclaim kept |
| C-140, C-141 | 4006–4036 | App E [inh] | P-AC | — | captions descriptive; conclusions verified present in main prose (§5.2/§5.3) |
| C-142 | 4037–4055 | App E [inh] | P | — | borderline caption left (09c) |
| C-143 | 4057–4091 | App E [inh] | P-AC | — | caption descriptive; pattern in E:681–684 |
| C-144 | 4093–4149 | App E [inh] + 759–770 | P | — | main-text cascade verified incl. b25 attribution |
| C-145 | 4152–4175 | App E [inh] + 801–810 | P-AC | — | caption descriptive; claim in main text |
| NC-01 | multi | 86–87, 458–459, 1271–1272 | P | — | |
| NC-02 | multi | 508–510, 583–588, 1253, App | P | — | |
| NC-03 | multi | 153–154, 570–571, 581–583 | P | — | |
| NC-04 | multi | 90–92, 144–146, 538–540, 614–619, 1253–1254 | P | — | |
| NC-05 | multi | 146–153, 553–557, 575–579, 1251–1252, paired-table caption [inh] | P-AC | — | 3/1/6 consistent everywhere |
| NC-06 | multi | 658–660, 738–740, 1255–1257 | P | — | |
| NC-07 | 906–907 + App | 674–742, App E [inh] | P | — | carried by the nulls |
| NC-08 | 907–919 + App | 677–678, App E [inh] | P-AC | — | gate role kept |
| NC-09 | multi | 727–729, 1257–1258 | P | — | |
| NC-10 | multi | 741–742, 1291–1293 | P | — | |
| NC-11 | multi | 514–515, 718–719, 1258–1259, glossary [inh] | P | — | |
| NC-12 | multi | 768–769, 858–861 | P | — | "not an impossibility result" kept |
| NC-13 | multi | 801–803, 1260–1262, App B [inh] | P | — | scoped to dense scoring |
| NC-14 | multi | 391–394, 1247–1250, App B [inh] | P-AC | RM-1 | enumeration compressed |
| NC-15 | multi | 459–460, 606–607, 1247–1248 | P | — | |
| NC-16 | 981–985 | 701–704 | P | — | |
| NC-17 | 1229–1232 | 818–819, 1263–1264 | P | — | |
| NC-18 | multi | 93–96, 832–835, 1263–1264 | P | — | incl. checkpoint selection |
| NC-19 | multi | 731–733, 858–861 | P | — | coupling caveat both sites |
| NC-20 | 1862–1863 | 1240, App E [inh] | P | — | |
| NC-21 | 1210 + App | 1264–1265, App B [inh] | P | — | "measured but not derived" |
| NC-22 | 887–891 | 662–669 | P | — | |
| NC-23 | App B | App B [inh] + 653 | P | — | hedge at source strength |
| NC-24 | multi | 799–800, 865, 1265–1266 | P | — | |
| NC-25 | 1107–1109 | 757–758 | P | — | |
| NC-26 | App | 683–684, App E [inh] | P | — | |
| NC-27 | App B + multi | 336–338, App A/B [inh] | P | — | zero-route separate branch |
| NC-28 | multi | 236–238, 1241–1247 | P | — | thin-anchor restriction + cost |
| NC-29 | multi | 256–257, 301–302, App E [inh] | P | — | |
| NC-30 | multi | 1266–1267, App C [inh] | P | — | |

*End of audit. No file was modified by the auditor. (Write-up delivered for
orchestrator persistence: this session exposed no write-capable tool.)*
