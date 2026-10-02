I have now completed the full comparison: the frozen original (all 4180 lines including the three `\iffalse` blocks), the complete edited working copy (3698 lines), the two regenerated tables, the moved/kept appendix tables (`sd_grid_final_matrix`, `lca_frontier`, `allocation_premise`), the checklist, and all specification/execution documents. Here is the deliverable.

---

# 05 — Semantic Audit (Kimi k3-max), original vs Phase-4 working copy

**Sources differed:** `example_paper_conference_flat.tex` (frozen, SHA-256 `93d35398…3155`, "O:" line refs) vs `.paper-edit/paper_9p.tex` ("E:" line refs); ledger `01-claim-ledger.md`; spec `02b`/`02c-repair`/`04g`; execution records `05a`/`05b`/`06a`. Tables and figure assets inspected directly.

## 1. Verdict and finding counts by severity

**Verdict: PASS — CLEAN (no CRITICAL, no HIGH).** Every headline claim, theorem statement, negative result, and bounding nonclaim is preserved at source strength or at its authorized weakened/restated strength; every load-bearing number I traced matches the source or the authorized regenerated registers. Four MEDIUM findings (one notation-discipline violation of Repair R3, one dropped single-seed label, one mandated N-F3 qualifier clause not landed, one row-attribution gap in the new S-5 sentence) and a tail of LOW compression notes. All repairs are surgical (≤1 sentence each), listed in §2/§6.

| Severity | Count | IDs |
|---|---|---|
| CRITICAL | 0 | — |
| HIGH | 0 | — |
| MEDIUM | 4 | M-1…M-4 |
| LOW | 24 | L-1…L-24 |

Counts of claims: 145 C-entries + 30 NC-entries all traced. 141 C-claims preserved (of which ~40 preserved-with-authorized-change); 4 C-claims deleted as authorized (C-46 D-3, C-51 M-6, C-57 merge, C-90 D-4); none silently dropped. 30/30 NCs preserved at point of use and/or §6 consolidation.

## 2. Findings (sorted CRITICAL → HIGH → MEDIUM → LOW)

### MEDIUM

**M-1 — DEFINITION_DRIFT (notation collision; violates Repair R3 / audit structure check "no seed-count symbol n outside Theorem 4").**
O: n/a (R3 mandated seed counts in words). E:482–484 (§5.1): "every 95\% interval computed over seeds uses the Student-$t$ convention $t_{0.975,n-1}\,\mathrm{sd}/\sqrt n$" — introduces `$n$` as seed count in main text, colliding with Theorem 4's coarse-head count `n` (E:435, verbatim per R4). Repair R3 explicitly required: "Seed counts in words throughout main text … The §5.1 conventions sentence uses words." (Note: `tab:lca-frontier`'s caption `($n=3$)` is inside the FD-1-authorized *unchanged* float and is not part of this finding.)
*Repair:* rewrite the clause without the symbol, e.g. "every 95\% interval computed over seeds uses Student-$t$ half-widths ($t_{0.975,4}=2.776$ at five seeds; $t_{0.975,2}=4.303$ at three)". One clause; no number changes.

**M-2 — CONDITION_LOSS (single-seed label dropped; tension with checklist).**
O:1169–1171: "at $L=2048$ with a matched 4000-update budget, top-$k{=}256$ reaches $0.8099$ vs $0.9353$ for full routing **(both seed 0)** — a genuine bandwidth loss." E:754–755 keeps the numbers but drops "(both seed 0)". The checklist (neurips_checklist.tex:113–115) asserts "single-seed exceptions are labeled"; the edit labels the 0.880 value (E:786–787 ✓) but not this pair, so a checklist-relying reader infers a three-seed comparison — a stronger evidential reading than licensed (C-75/NC-13 support claim). Borderline HIGH; classed MEDIUM because the number pair is unchanged and the claim is a secondary control within C-75.
*Repair:* insert "(both seed 0)" after "full routing" at E:754–755.

**M-3 — QUALIFIER_LOSS (mandated N-F3 "PPL-only" note not landed in the Intro).**
02c-repair R6/BC-7 mandates the Intro register to state that the paired register is PPL-only because "at L512/B3 and L512/B4 b25's peak memory is slightly higher than token's" (paired table: ΔVRAM $+78/+98$ MiB, `paired_b25_token.tex:16–17`). E:134–139 carries the 3/1/6 register, the ≈0.7-PPL margin, and the four-vs-three distinction correctly, but omits the memory-direction note; it is visible only in F2 panel (b) (+0.08 ΔGiB cell, 05b-verified) and the appendix table. Without it, a reader can over-read the two short-island exclusions as quality–memory wins.
*Repair:* append one clause to E:139 (or to §5.2 at E:533), e.g. "; the paired register is a perplexity comparison — at L512/B3 and L512/B4 b25's peak memory is slightly higher than token's (Figure~\ref{fig:sd-matrix-delta}b)". No other change.

**M-4 — TASK/ROW-ATTRIBUTION ambiguity in the new S-5 calibration sentence.**
E:707–718 (§5.5) reports the combined-recipe results — "reached $0.936$ on one seed and $0.8956\pm0.0407$ over three seeds, against token's $0.9443\pm0.0317$, with top-$k{=}16$ at $0.8171\pm0.0114$" — without naming the row. The appendix source (O:4140–4145; C-144) identifies these as **b25** rows; since the next paragraph introduces **b75** as the LCA frontier row, the values can be misattributed to b75, which would (mis)strengthen the perceived evidence behind the b75 selection.
*Repair:* insert "with the b25 row" before "reached $0.936$" at E:713 (or "for b25: full routing reached…"). No number changes.

### LOW (compression-level; no claim-strength change; repairs optional unless noted)

- **L-1** (typo introduced by BC-13 edit, appendix): E:2514–2516 reads "violated within one Student-$t$ 95\% interval over the five seeds **interval** on L2048/B3" — duplicated "interval" (O:3153–3154 had "within one confidence interval on L2048/B3"; the convention-naming was applied without deleting the old noun). *Repair:* delete the second "interval". (The `allocation_premise.tex` caption applied BC-13 correctly.)
- **L-2** App A missing the mandated p_next mapping sentence (02c-repair resolution 2: "the main text writes $p_{\mathrm{next}}$ for the next-token distribution written $p$ in this appendix"; absent at E:1614–1627). *Repair:* add that one sentence to App A §lm-head.
- **L-3** C-47: no representative b25-vs-b0 numeric pair in §5.2 (02b required one; e.g., $916.4$ vs $956.5$ at L2048/B4). Claim unchanged; evidence: F2 + appendix matrix.
- **L-4** C-50: premise clause "the constant and linear terms are nearly row-independent" dropped (O:785–787); the conclusion "differs … in the quadratic term alone" kept (E:557–558).
- **L-5** C-52: within-island blur-slope observation ("coarse path becomes slightly more concentrated with more heads", O:821–824) dropped; figure is appendix.
- **L-6** C-53: clause "moves toward selection only as more heads become coarse" (O:833–834) dropped; the coarse-mass drift ranges live in `prop:matrix-regularities` item 4 (E:2522–2525).
- **L-7** C-62: frequency-bin/lag-bin protocol detail ("all five bins ≥1,000 AR targets inferential; longest lag bins descriptive", O:944–946) lost entirely (it was main-text-only in the source).
- **L-8** C-66: "same ten epochs" and "12 rows" qualifiers compressed out of the bridge protocol sentence (E:664–667); seeds/host/no-pooling kept.
- **L-9** C-75: "three seeds per $k$" dropped from main text (appendix table caption carries it, E:3658–3659).
- **L-10** C-77 compressions: explicit gap summary "≈0.05 best / ≈0.03 endpoint" (O:1200–1202), the "gap wider than at L=2048" caveat (O:1209–1210), token seed-determinism vs set best-range $0.916$–$0.932$ (O:1204–1208; qualitative version survives at E:3430–3432), "best losses in the 6000–8000 region" (O:1202–1203), and the seed-2 $0.9114$/$0.9636$ illustration (O:1249–1250, lost entirely). The estimator justification (S-2) survives at E:759–768.
- **L-11** C-73: "falls toward its asymptotic value" and the "backend stays dense" clause compressed (E:734–736); Thm-3 statement carries the dense-backend content.
- **L-12** C-74: "mostly a budget confound" → "a budget confound" (hedge dropped, E:743); seed-1 $0.8660$ detail dropped (O:1150–1151); host-caveat interpretive clause ("part of the apparent seed variance may be host variance") present only as bare facts at E:747–748 but explicitly in §6 ("seed variance on LCA includes a cross-host component", E:1206–1207). NC-24 preserved.
- **L-13** C-81 ("measured LCA rows are sufficient; longer budget = sensitivity check, not prerequisite", O:1337–1338) dropped; the budget-binding sentence (C-79) survives at E:787–789.
- **L-14** C-84: "dilutes the local structure next-token prediction depends on" and "b25's six fine heads only pay off when routing is local" compressed (E:803–810); the inversion and boundary sentences kept verbatim-strength.
- **L-15** C-89 second half ("a genuinely subquadratic branch requires a different scoring or accumulation operator and must receive separate accounting", O:1825–1827) dropped; NC-01 unaffected (E:1211–1212 keeps "without changing the model equations or the quadratic exact-dense class").
- **L-16** Citation losses: `vaswani2017attention`, `bengio2003neural` (O:234–236 "we build on…" sentence condensed away), `dao2022flashattention` (O:1822–1823; the fused-kernel suggestion at E:1210–1211 is now unattributed). No claim impact; *repair (optional):* one `\citep{dao2022flashattention}` at E:1211.
- **L-17** C-20's deep contrasts (PMA seed / unordered sum / online clustering, O:241–247) absent from main text; §2 keeps the five structural differentiators per the authorized map (E:179–182); the 02b "Building blocks" §3 paragraph did not materialize.
- **L-18** $0.985$ stated twice in main text (E:713 §5.5 S-5 sentence; E:1217 §6 C-83 sentence) vs 02b's "stated once"; both copies match the source (P3 $=0.985$). Benign duplication, not drift.
- **L-19** C-80(ii)'s synthesis aphorism "routing recipe and training protocol matter as much as blur allocation" (O:1322–1323) not restated; substance carried by the S-5 sentence + reverse bridge + inversion.
- **L-20** C-86 conclusion compression: "token-level endpoint accuracy with lower peak memory" (E:1229–1230) drops the best-of-trajectory clause and the −13.7% number from the concluding paragraph; both are in the same section (E:1204–1205) and in Abstract/§5.5.
- **L-21** No active main-text `\ref` to `tab:sd-grid-final-matrix` remains (F2 caption's "the appendix register", E:516–517, is the only pointer). Navigational gap; H1/H2 main-text evidence (F2 + prose register + paired-table pointer) is intact.
- **L-22** Register residuals: "the registered matrix" (E:426, Thm-3 gloss) and "registered $(w,s)$ metadata" (E:589) vs R1's "prespecified" convention (defined E:473–475). Cosmetic.
- **L-23** Regenerated `route_removal_nats.tex` caption says zero-containing cells "are expected at coarse-removal for b25/b50 (F8.5)" while only b25 cells contain zero; appendix-internal looseness from the authorized regeneration (05a).
- **L-24** C-04 abstract: "remains trainable with comparable perplexity" drops the comparator scope "to the longer-context frontier rows" (O:100–101 → E:91–92). K-register-authorized; the §5.2 sentence keeps the comparator (E:565).

### Verified non-findings (explicitly checked, no drift)

- Four theorem environments byte-verbatim incl. literals `\texttt{anchor\_span}` (E:362) and "candidate-gather" (E:418) inside the environments; mapping sentence outside (E:356–358). `τ_{r,\mathrm{eff}}` display byte-identical to O:413–418 (E:293–298); max-formula lives in App A (E:1337) with the §3 pointer sentence (E:299–301). `p_{\mathrm{next}}` distribution-valued (E:334). Mandatory pre-stack-key/post-stack-value sentence present (E:287–291). Empty-fiber zero-route separate branch (E:301–303). Routed vectors defined before the readout display (E:319–325 vs 329–335).
- N-F3 register (3/10 b25: L512/B3, L512/B4, L4096/B3 by ≈0.7 PPL; 1/10 token: L512/B16; 6 overlap; L3584/B3 $-51.8\pm54.9$ overlapping) consistent at all five mandated sites: Intro E:134–139, §5.2 caption E:511–514, §6 E:1191–1193, regenerated `paired_b25_token.tex` caption/favors, and the prose "mean quality–memory frontier result, not a theorem or a settled universal superiority claim" E:529–531. No stale 4/10 anywhere.
- Route-removal register: main text E:594–597 matches the regenerated table (exactly 2 zero-containing cells, L1024/B4 & L2048/B3 b25 coarse); "several" correctly replaced by the exact count.
- F1 caption: NC-29 clause present (E:223–224), notation-free content per 05b, MQAR card correctly titled. F2 caption: N-F3 register, four named headline configurations (E:509–510), gray-absolute L4096/B4 note + "nothing is imputed" (E:515–516), B16 exclusion note, ± convention note — all mandated content present.
- Three `\iffalse` blocks: exactly three pairs (E:814–1182 relocated main-text legacy block before §6; E:2825–2982 App-C legacy; E:3131–3188 dense-only figures), all inactive, content spot-verified byte-identical to O:1398–1766 / 3398–3555 / 3704–3761 (including the interior `\clearpage` and the matched-quality paragraph). No reactivation.
- Retired labels fully removed with zero dangling refs (`sec:results-claim-boundary`, `sec:results-lca-claim-boundary`, `sec:background-primitives-tasks`, the three merged subsection labels — grep-clean); O:3902 re-pointed to `sec:results-sd-grid-final`–`sec:results-natural-ar` (E:3343–3344) per Repair R5; checklist Limitations justification re-pointed to `sec:discussion-limitations` (checklist:25–26).
- App A byte-identical except the authorized figure insertion (E:1269–1281 = O:452–464); App B byte-identical except (i) the authorized S-2 controls paragraph (E:2670–2685; N-F2 seed-0 scoping present: "seed 0; the three-seed dropout-free value is $0.936\pm0.007$") and (ii) the BC-13 convention naming with the L-1 typo; App C.1 provenance sentence repaired as specified ("eleven tables", cells.tsv + `audit/MRP_2_natural_ar_hits.md` named, E:2728–2739); both AR tables byte-identical to source (E:2759–2799 = O:955–973, 1028–1048); E.1 heading updated and WikiText-2 diagram added with byte-identical caption (E:3212–3229); glossary gained exactly the V-1 row (E:3316); mechanism-allocation caption gained Student-t naming + the FIG offset sentence (E:3524–3526); FD-7 tokenizer-transfer appendix paragraph carries the frozen protocol + "approval-gated and has not been run; no transfer result is reported" (E:3447–3460).

## 3. Claim-coverage table (C/NC id → verdict)

Locations: O = original lines; E = edited lines. "P" = preserved; "P-AC" = preserved-with-authorized-change; "DEL-A" = deleted-authorized (content carried elsewhere).

| ID | O location | E location | Verdict | Severity | Note |
|---|---|---|---|---|---|
| C-01 | 82–88 | 82–88, 117–125, 196–205, F1 | P-AC | — | K-register plain form; full structure in §1/§3 |
| C-02 | 88–90 | 86–87, 112–113 | P | — | positive half + literal guard in §1 |
| C-03 | 92–99 | 87–90, 127–140, 502–518, 522–533 | P-AC | — | N-F3 3/1/6 register at all 5 sites |
| C-04 | 99–101 | 90–92, 132–133, 495–497, 562–567 | P-AC | LOW-24 | comparator scope in §5.2 |
| C-05 | 101–105 | 93–96, 773–782 | P | — | endpoint parity + token best higher |
| C-06 | 106–111 | 96–98, 150–152, 634–690 | P-AC | — | non-AR localization at §5.4 (map-authorized) |
| C-07 | 111–114 | 98–99, 160–162, §4 | P | — | |
| C-08 | 114–116 | 99–102, 692 (heading), 1233–1236 | P | — | |
| C-09 | 121–130 | 107–115 | P | — | |
| C-10 | 132–141 | 117–125 | P-AC | — | R7 row keys; "b0 all-fine set model" positive form |
| C-11 | 143–150 | 127–140 | P-AC | — | CI caution in plain words + N-F3 sentence |
| C-12 | 150–154 | 132–133, 139–140 | P | — | |
| C-13 | 156–163 | 142–149, 354–358, 1188–1191 | P-AC | — | Thm-4 content added to Intro (accurate); triple nonclaim → §6 per R3 |
| C-14 | 163–164 | 149–150, 622–632 | P | — | gate in §5.4 |
| C-15 | 164–168 | 150–152, 634–690 | P | — | |
| C-16…C-19 | 186–220 | 171–190 | P | — | five-work differentiation once; dense-branch scope sentence |
| C-20 | 234–247 | 179–182 | P-AC | LOW-17 | deep contrasts (PMA/sum/clustering) dropped |
| C-21 | 247–255 | 274–309 | P | — | three-way fiber/bandwidth/mode distinction inline |
| C-22 | 255–257 | 478–481 | P | — | |
| C-23 | 258–260 | 344–349 | P | — | moved to §3 per repair 9a |
| C-24 | 264–277 | 453–461, F1(c) | P | — | task-separation sentence kept |
| C-25 | 279–290 | 223–224, 268, App E 3218–3229 | P | — | figure moved; NC-29 clause in F1 caption + §3 |
| C-26 | 295–301 | 274–286, 470–473, 810–812 | P-AC | LOW | "not a module change" carried by "two routing recipes of the same architecture" + appendix glossary |
| C-27 | 303–443 | 196–342 | P | — | merged displays mathematically identical; A2 moves faithful |
| C-28 | 403–409 | 286–291 | P | — | mandatory sentence present |
| C-29 | 444–450 | 327–342, 464–466 | P | — | |
| C-30 | 466–468 | 244–248, 466–468 | P | — | |
| C-31–C-38 | 497–594 | 360–445 | P | — | statements verbatim; glosses keep 2/4 ceilings, 0.015, 2.4–2.6, 8/10 + L1024/B4 + L2048/B3-Student-t, "empirical question" |
| C-39 | 476–495 | 354–355, 1188–1191 | P-AC | — | four-way nonclaim → §6 consolidation (R3) |
| C-40 | 598–613 | 463–475 | P | — | "prespecified" defined; no-pooling rule verbatim-strength |
| C-41 | 618–633 | 489–497 | P | — | censored = missing not imputed at first use |
| C-42 | 654–675 | 522–533 + F2 caption | P-AC | M-3 | counts + exact pair kept; PPL-only note missing (M-3) |
| C-43 | 677–686 | 550–553 | P | — | |
| C-44 | 688–696 | 562–567, 1194–1195 | P | — | "feasibility result, not a measured win" |
| C-45 | 698–708 | 535–537 | P-AC | — | FD-2 B16 sentence present |
| C-46 | 710–721 | — | DEL-A | — | D-3 |
| C-47 | 726–745 | 537–542 | P-AC | LOW-3 | no representative b25-vs-b0 pair |
| C-48 | 747–763 | 537–548 | P | — | Pareto vs premise distinction + Sol amendment kept |
| C-49 | 768–780 | 550–553 | P | — | |
| C-50 | 781–787 | 554–560 | P-AC | LOW-4 | both coefficient vectors exact |
| C-51 | 789–797 | 562–567 | DEL-A | — | M-6; carried by C-44 |
| C-52 | 802–825 | 572–589 | P-AC | LOW-5 | |
| C-53 | 826–841 | 577–587 | P-AC | LOW-6 | mass ranges + 53/53 kept; entropy/top-1 in words |
| C-54 | 844–860 | 591–608 | P-AC | — | post-FD-6 exact count (2 islands); complementarity both halves |
| C-55 | 861–878 | 596–608 | P | — | "costs almost nothing … rather than replacing the fine path" |
| C-56 | 887–891 | 610–617 | P-AC | — | D-9 anchors all present (see §4) |
| C-57 | 891–896 | — | DEL-A | — | content at §5.4 |
| C-58 | 901–907 | 529–531, 1187–1208 | P-AC | — | scope sentence + §6 consolidation |
| C-59 | 907–919 | 622–629 | P | — | 18 rows, incl. token, 0.000247 vs 0.90 gate, one context length |
| C-60 | 921–927 | 623–632 | P | — | "including token" kept |
| C-61 | 932–938 | 634–638 | P | — | proxy caveat kept |
| C-62 | 940–953 | 639–643 | P-AC | LOW-7 | |
| C-63 | 955–985 | 645–652 + App C 2761–2777 | P | — | four means + exact decomposition in prose |
| C-64 | 987–1005 | 652–659 | P | — | gate in words (S-1), all three intervals |
| C-65 | 1007–1015 | 660–662 | P | — | |
| C-66 | 1019–1027 | 664–667 | P-AC | LOW-8 | recipe named; not-pooled kept |
| C-67 | 1028–1061 | 667–677 + App C 2779–2799 | P | — | "on observed means" (Sol M-2) correctly applied |
| C-68 | 1063–1072 | 677–684 | P | — | complete-recipe causality; "consistent with" |
| C-69 | 1074–1082 | 685–690 | P | — | recipe-robust null + dissociation |
| C-70 | 1087–1100 | 695–697, 703–705 | P | — | supervision distinction kept |
| C-71 | 1100–1109 | 698–706 | P | — | full task definition; complements/no-NL-conclusions |
| C-72 | 1114–1124 | 720–725 | P | — | selection numbers + inversion kept |
| C-73 | 1128–1140 | 732–740 | P-AC | — | 24916 only; admission parenthetical dropped (N-F1, authorized) |
| C-74 | 1142–1160 | 740–749 | P-AC | LOW-12 | tradeoff-not-Pareto-win kept; host clause one clause |
| C-75 | 1162–1172 | 749–757, 1201–1203 | P-AC | M-2, LOW-9 | seed-0 label dropped (M-2) |
| C-76 | 1175–1195 | 759–768 + App B 2670–2676 | P-AC | — | S-2: amplitude + phase sample in main; bitwise checks → appendix (authorized) |
| C-77 | 1196–1232 | 768–772 | P-AC | LOW-10 | with-dropout numbers kept |
| C-78 | 1233–1236 | 1207–1208 + App C 3103–3107 | P-AC | — | moved to Limitations with launcher qualifier (S-2) |
| C-79 | 1238–1263 | 773–789 | P | — | full qualifier stack incl. checkpoint selection, dropout-buffer decomposition, budget-binding |
| C-80 | 1313–1335 | 707–718, 732–740, 773–789, 1187–1208 | P-AC | LOW-19 | AD-1 redistribution; (ii) now has main-text numbers (F9 resolved) |
| C-81 | 1337–1338 | — | P-AC | LOW-13 | budget-sufficiency clause dropped |
| C-82 | 1339–1341 | 688–690, 1197–1199 | P | — | |
| C-83 | 1341–1348 | 1215–1220 | P-AC | LOW-18 | all D-4 conditions; 0.985 twice (with S-5) |
| C-84 | 1350–1396 | 791–812 | P | — | all eight number groups verified (§4) |
| C-85…C-87 | 1769–1796 | 1225–1236 | P-AC | LOW-20 | Sol 4.19 list satisfied at §6 level |
| C-88 | 1805–1818 | 1210–1215 | P | — | 0.68/0.44/0.54 clause + pointer |
| C-89 | 1820–1827 | 1210–1212 | P-AC | LOW-15 | |
| C-90 | 1829–1844 | — | DEL-A | — | D-4; carried by C-83 sentence |
| C-91 | 1846–1863 | 3447–3460 + 1187–1188 | P-AC | — | FD-7; NC-20 scope clause in §6 |
| C-92 | 1865–1890 | 1220–1223 | P | — | fixed-VRAM item kept; duplicate deleted |
| C-93…C-100 | App A 1937–2335 | App A 1283–1696 | P (byte) | L-2 | + moved architecture figure (authorized) |
| C-101…C-127 | App B 2350–3342 | App B 1711–2721 | P (byte) | L-1 | + S-2 controls paragraph & BC-13 naming (authorized) |
| C-128 | 3346–3356 | 2728–2739 | P-AC | — | provenance repair executed (cells.tsv + MRP-2 audit named; "eleven tables") |
| C-129…C-131 | 3376–3605 | 2803–3032 | P (byte) | — | incl. both App-C `\iffalse` blocks inactive |
| C-132, C-133 | 3607–3683 | 3034–3110 | P (byte) | — | 513 rows; 42 min vs 4.9 h ~7× kept |
| C-134 | 3685–3702 | 3112–3129 | P (byte) | — | |
| C-135 | 3763–3776 | 3190–3200 | P (byte) | — | |
| C-136 | 3781–3783 | 3208–3210 | P (byte) | — | |
| C-137 | 3785–3837 | 3212–3278 | P-AC | — | E.1 heading updated; LM-paths figure added, caption byte-identical |
| C-138 | 3846–3878 | 3287–3320 | P-AC | — | + V-1 glossary row (authorized) |
| C-139 | 3880–4003 | 3322–3445 | P-AC | — | 3902 re-point (R5); N-F2-consistent (0.880→0.936±0.007 kept scoped) |
| C-140, C-141 | 4006–4036 | 3479–3508 | P (byte) | — | |
| C-142 | 4037–4055 | 3509–3528 | P-AC | — | Student-t named + FIG offset sentence (authorized) |
| C-143 | 4057–4091 | 3530–3564 | P (byte) | — | |
| C-144 | 4093–4149 | 3566–3622 | P (byte) | — | main-text S-5 sentence matches these numbers (M-4 row-name gap) |
| C-145 | 4152–4175 | 3655–3693 | P (byte) | — | |
| NC-01 | 11 sites | 86–87, 112–113, 417, 1211–1212 | P | — | |
| NC-02 | 5 sites | 123–124, 466–467, 1193–1194, glossary 3309, App B 2643–2644 | P | — | |
| NC-03 | 6 sites | 139–140, 535–537 | P | — | |
| NC-04 | 6 sites | 90–92, 132–133, 495–497, 562–567, 1194–1195 | P | — | |
| NC-05 | 148–150, 668–675 | 134–139, 511–514, 529–531, 1191–1193, regenerated caption | P-AC | M-3 | authorized A5 weakening (3/1/6) executed faithfully |
| NC-06 | 5 sites | 607–608, 687–688, 1195–1196, captions 3256–3257 | P | — | |
| NC-07 | 906–907, 3924–3926 | 622–690, 3359–3368 | P | — | carried by the nulls themselves |
| NC-08 | 907–919, 4082–4091 | 622–629, 3533–3539 | P-AC | LOW-25 | "not a SOTA bar" compressed; gate role kept |
| NC-09 | 4 sites | 637–638, 676–677, 1197–1199, 3441–3443 | P | — | |
| NC-10 | 3 sites | 689–690, 1231–1233 | P | — | |
| NC-11 | 3 sites | 470–473, 666–667, 1199–1201, glossary | P | — | |
| NC-12 | 3 sites | 717–718, 805–812 | P | — | "not an impossibility result for the candidate fiber" |
| NC-13 | 5 sites | 749–757, 1201–1203, App B 2231–2247 | P-AC | M-2 | scoped to dense scoring/current implementation |
| NC-14 | 4 sites | 354, 1188–1191, App B 1727–1729, 2604–2606 | P | — | |
| NC-15 | 3 sites | 417–418, 425–426, 1188–1190 | P | — | |
| NC-16 | 4 sites | 649–652 | P | — | exact decomposition at point of use |
| NC-17 | 1229–1232 | 771–772, 1203–1204 | P | — | |
| NC-18 | 4 sites | 93–96, 779–782, 1204–1205, 3436–3439 | P | — | incl. checkpoint selection |
| NC-19 | 1065–1068, 1381–1384 | 679–681, 805–808 | P | — | coupling caveat kept both places |
| NC-20 | 1862–1863 | 1187–1188, 3459–3460 | P | — | |
| NC-21 | 1210, 3304–3306 | 1205–1206, 2667–2668 | P | — | |
| NC-22 | 887–891 | 610–617 | P-AC | — | D-9 anchored; now cited with numbers |
| NC-23 | 3186–3188 | 2548–2550 | P | — | appendix (same as source; main text hedged "supports a complementarity reading") |
| NC-24 | 3 sites | 747–748, 812, 1206–1207, 3428–3430 | P | — | |
| NC-25 | 1107–1109 | 705–706 | P | — | |
| NC-26 | 4086–4091 | 629, 3559–3564 | P | — | |
| NC-27 | 2671–2683, 2219–2221 | 301–303, 1580–1582, 2036–2044 | P | — | zero-route separate branch |
| NC-28 | 3 sites | 121–123, 203–205, 327–339, 1642–1645 | P | — | |
| NC-29 | 3 sites | 223–224, 268, 3226–3227, 3274–3276 | P | — | F1 caption carries the clause |
| NC-30 | 1233–1236, 3676–3680 | 1207–1208, 3103–3107 | P | — | launcher qualifier kept |

## 4. Number-verification table (spot checks with sources)

All checked edited-main-text numbers trace exactly to the source or the authorized regenerated register. ✓ = identical/authorized.

| Quantity | Edited (line) | Source/authority | ✓ |
|---|---|---|---|
| b25 L2048/B4 vs token: $916.4\pm27.1$ PPL / 17.7 GiB vs $942.8\pm15.6$ / 18.2 GiB | 527–528 | O:665–666 (18117/18633 MiB); matrix GiB cells 17.7/18.2 | ✓ exact conversions |
| b50 L4096/B4: $893.2\pm39.3$ / 40.4 GiB | 562 | O:690 (41387 MiB; 41387/1024=40.42); matrix row | ✓ |
| AR means 5.4940±0.0079 / 5.6366±0.0582 / 5.6311±0.0375 / 5.9248±0.1028 | 645–647 | O:967–970; App C table E:2771–2774 | ✓ |
| Decomposition $-0.0155 = +0.0104 - 0.0259$ at 7.6% AR share | 649–651 | O:981–983; `rem:ar-decomposition` E:2561–2563 | ✓ |
| Gate: $-0.0054$ [$-0.0219,0.0101$]; DiD $+0.0230$ [$0.0077,0.0375$]; vs b100 $-0.2937$ [$-0.3127,-0.2749$]; DiD $+0.0944$ [$0.0766,0.1118$] | 655–659 | O:998–1003 | ✓ |
| Bridge paired: $+0.174$/$+0.146$/$+0.233$ with intervals; DiDs $+0.0069$/$-0.0039$/$+0.0178$ with intervals | 668–673 | O:1043–1045, 1054–1057 | ✓ |
| Cross-recipe $+0.0718$ [$0.0457,0.0977$], $+0.0495$ [$0.0203,0.0775$]; DiD $-0.1708$ [$-0.1949,-0.1477$] | 678–682 | O:1063–1069 | ✓ |
| Group ablations 3.53/0.33; +2.91/+0.17; 3.85/0.38; 3.42/0.60 | 660–662, 685–687 | O:1009–1011, 1074–1077 | ✓ |
| LCA ΔVRAM −12.5/−21.1/−26.2%; dropout-free −7.5/−13.7% | 732–733, 784–785 | O:1129, 1260–1261; `lca_frontier.tex` | ✓ |
| 33746 vs 24916 MiB; 24 GB / 48 GB hosts | 736–738 | O:1134–1138 with N-F1 fix (24910→24916, admission parenthetical dropped); table 24916 | ✓ authorized |
| Dropout-free L4096: 0.9448±0.0029 vs 0.9461±0.0315; 17925 vs 20766 MiB; best-of-traj 0.9680±0.0046 vs 0.9448; ±0.003 vs ±0.019 (sixfold) vs ±0.0315 (tenfold) | 773–781 | O:1241–1255; table rows | ✓ (sixfold/tenfold arithmetic: 6.3×, 10.5×) |
| With-dropout L4096: 0.9222±0.0085 / 0.9077±0.0191 vs 0.9702±0.0010 / 0.9344±0.0276 at −26.2% | 768–771 | O:1197–1202 | ✓ |
| Oscillation: 0.8382@4000, 0.7570@8000, amplitude ≈0.15, b75 0.61–0.93, token 0.825–0.971, 2048-example val | 759–765 | O:1178–1187 | ✓ (0.348→0.896 detail dropped, LOW-10) |
| b75 selection 0.9233±0.0157 above 0.8956–0.8974 above b100 | 720–722 | O:1117–1120 | ✓ |
| L1024 pair 0.9233±0.0157 vs 0.9443±0.0317; L2048 0.9078±0.0368 vs 0.9438; seed sd 0.037 vs 0.007; cross-host ≈0.06; token 0.9443/0.9438/0.9407 | 741–749 | O:1144–1160 | ✓ |
| Top-k: 2347–2408 MiB flat; 0.8099 vs 0.9353 | 752–755 | O:1166–1171 | ✓ (seed-0 label dropped, M-2) |
| Reverse bridge: 861.6±24.2→1070.9±39.2 (+24%); 972.4±27.7→1155.5±70.7 (+19%); 893.5±26.8→1125.7±46.0 (+26%); 1006.4±26.9→1120.5±28.7 (+11%); token 990.6±15.0 (+4.8%); 1125.0±42.5 (+31% mem); 1209.3±86.7 vs 1205.4±73.4 | 793–802 | O:1360–1376 | ✓ all eight groups |
| S-5 calibration: 0.483–0.524; 0.498; 0.827; 0.787 vs 0.903; 0.985; 0.936 one seed; 0.8956±0.0407; 0.9443±0.0317; 0.8171±0.0114 | 708–716 | O:4096–4145 (App E cascade) | ✓ (row name b25 missing, M-4) |
| D-9: ratio ≥2.64; early−late ≤0.0753 (freq) / ≤0.2691 (rare); 10/10 islands both halves; rare-bucket mixed (L1024, L3584); cell means, no intervals | 610–616 | cells.tsv anchors per 02b D-9 | ✓ |
| Coefficients 1.01/0.82/0.64/0.45/0.25 vs 1/0.81/0.63/0.44/0.25 | 554–557 | O:781–785 | ✓ |
| Within 0.015 coefficient fit; bank-step ratio 2.4–2.6 (L≥1024 complete chains) | 426–431 | O:570–579; props/tables appendix | ✓ |
| MQAR 18 rows; 0.000247 vs 0.90 gate | 622–626 | O:908–910 | ✓ |
| 48,546 / 638,976 (7.6%) | 641–642 | O:943 | ✓ |
| Quadratic-share 0.68 / 0.44 / 0.54 | 1212–1214 | O:1814–1817 | ✓ |
| Oracle 0.985 | 713, 1217 | O:1342, 4136 | ✓ (twice, L-18) |
| ~7× wall-clock (42 min vs 4.9 h per 4000 updates), launcher timestamps | 1207–1208, 3105–3107 | O:1233–1236, 3676–3680 | ✓ |
| Dropout-buffer decomposition −38.5% (token) vs −28.1% (set) | 783 | O:1257–1258 | ✓ |
| N-F2: 0.936±0.007 three-seed; 0.880 labeled single-seed control | 785–787 | table 0.9358±0.0067; audit seed-0 scope; App B 2681–2684 | ✓ |
| Paired register 3/1/6; L3584/B3 −51.8±54.9 overlap; L4096/B3 ≈0.7-PPL margin | 134–139, 511–514, 1191–1193 | `paired_b25_token.tex` (05a gate PASS) | ✓ authorized weakening |
| Route-removal: fine 2.9–3.2 (b25), 4.0→1.0–1.3 (b0→b75); coarse ≈0 with 2 zero cells (L1024/B4, L2048/B3) | 594–599 | `route_removal_nats.tex` (05a; no flips) | ✓ authorized |

No silently changed value found anywhere.

## 5. Authorized-change faithfulness check

| Authorized change | Executed faithfully? |
|---|---|
| AD-1 restructure (no claim-boundary sections, no Future Work, §6 Discussion & Limitations) | ✓ (E:1184–1236; labels retired, refs re-pointed, checklist re-pointed) |
| R1–R7 register rewrites (positive restatements) | ✓ (residual "registered" ×2, L-22) |
| A2 implementation-math moves + pointer sentences | ✓ (τ-eff pointer E:299–301; M-b/M-c/M-e/M-g forms as repaired; p_next distribution-valued; pre-stack/post-stack sentence present) |
| Four verbatim theorem environments + outside mapping sentence | ✓ byte-verified |
| A5 Student-t regeneration (both tables) + captions | ✓ per 05a gate; register 3/1/6; no flips; `allocation_premise` caption BC-13 ✓ (but L-1 typo in prop item 3; M-1 §5.1 formula violates R3) |
| N-F1 → 24916 only | ✓ (E:737) |
| N-F2 → 0.936±0.007 with 0.880 marked single-seed | ✓ (E:785–787; App B 2681–2684 seed-0 scoped) |
| D-9 anchored control | ✓ (E:610–617, all five anchor groups) |
| S-1 (MQAR/AR compressed, gate formula to words) | ✓ |
| S-2 (estimator paragraph; controls/bitwise/single-seed probe → appendix; 7× wall-clock → Limitations) | ✓ (E:759–772, 2670–2685, 1207–1208) |
| S-4 reverse-bridge register | ✓ all eight number groups + coupling caveat + inversion + boundary + host clause |
| S-5 calibration sentence | ✓ numbers; M-4 row-name gap |
| FD-1 (lca_frontier kept with endpoint+best columns) | ✓ (caption's `$n=3$` grandfathered) |
| FD-2/FD-3 (F2/F1 created; matrix + 5 floats moved) | ✓ (05b APPROVE; captions carry mandated content) |
| FD-6 route-removal regeneration + main-text re-verification | ✓ ("two of the ten islands" matches regenerated table) |
| FD-7 MRP-5 → appendix paragraph + §6 scope clause | ✓ |
| FIG caption sentence | ✓ (E:3525–3526) |
| V-1 anchor–span readout | ✓ (defined once E:327; glossary row E:3316; literals only in theorem environments/App) |
| `\iffalse` blocks inactive; legacy block relocated before §6 | ✓ three blocks, byte-preserved content, no reactivation |
| Line-3902 re-point (R5) | ✓ (E:3343–3344) |

Deviations from the authorized spec (all already listed as findings): M-1 (R3 seed-`n` in §5.1), M-3 (R6 PPL-only note not landed), L-1 (BC-13 typo), L-2 (A.5 mapping sentence missing), L-3 (one representative pair), M-2/L-9/L-10 (qualifier compressions beyond the letter of S-2/M-4 keep-lists).

## 6. Residual risks

1. **Claims now supported only by appendix material** (all LOW unless noted): C-47's b25-vs-b0 numeric list (F2 + App C matrix; M-3-adjacent); C-52/C-53's slope and coarse-drift details (App B prop item 4, App E figure); C-77's token seed-determinism / set best-range 0.916–0.932 (App E.3 only); C-88's tensor-shape detail (App C table); NC-23 co-occurrence caveat (App B; main text keeps the hedged "supports a complementarity reading", matching the source's main-text strength); the p_next symbol mapping (L-2). **Lost entirely** (were main-text-only in the source): C-62's frequency/lag-bin inferential detail (L-7) and the seed-2 0.9114/0.9636 illustration (part of L-10).
2. **New content in the edited version with no original license:** none beyond the authorized set (F1/F2 + captions; the S-5 sentence; the App-B S-2 controls paragraph; the FD-7 appendix paragraph; the "sixfold/tenfold" explicit comparators — faithful arithmetic restatements of source values). No NEW_UNSUPPORTED_SYNTHESIS. F2's caption claims (four islands; 3/1/6) match the source registers exactly.
3. **Borderline severity calls to be aware of at the author gate:** M-2 (single-seed label) is the strongest HIGH candidate — it conflicts with the checklist's "single-seed exceptions are labeled" sentence; repair is one parenthetical. M-3 leaves F2 panel (b) as the only evidence that the two significant short islands are PPL-only wins.
4. **No CRITICAL/HIGH structural risks:** the four-vs-three island-set distinction is visibly distinct (E:136–139); censored = missing-not-imputed is defined at first use (E:495–497) and no censored cell is treated as measured anywhere (F2 gray row + "nothing is imputed"); local-vs-global recipes are never pooled (E:470–473, 666–667); theorem environments are byte-verbatim with the mapping sentence outside; the appendix carries no promoted content.

*End of audit. No file was modified.*
