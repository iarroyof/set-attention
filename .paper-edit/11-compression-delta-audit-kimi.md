# 11 — Compression-Delta Audit (Kimi k3-max)

**Scope:** delta-only audit of the author-directed compression round applied to
`.paper-edit/paper_9p.tex` after the 10-audit state (which was PASS with RM-1/RM-2). Base
of comparison: the 10-audit working copy (3672 lines) as documented in
`10-semantic-audit-reconstruction-kimi.md`; current file 3678 lines. Frozen original
(SHA-256 `93d35398…3155`) remains the ultimate authority; nothing in this round was
permitted to change claim strength, numbers, or registers.

**Coverage / tooling caveat.** Read pagination was non-functional and Grep/Glob refuse the
git-ignored `.paper-edit/` path (`include_ignored` stripped in-session). First-hand
evidence: a complete fresh read of E:1–1669 = the **entire main text** (bibliography at
E:1287, `\appendix` at E:1296) plus App A through `eq:readout-appendix` (E:1665–1669).
Inherited-from-prompt (flagged in §5): the new App E "Full Quality–Memory Matrix"
subsection (E:~3200+), the rest of the appendix tail (unchanged by this round per the
edit manifest; prior state per 10-audit + 09c), and both figure PDFs' glyph rendering.

## 1. Verdict and counts

**Delta verdict: PASS — 0 CRITICAL, 0 HIGH, 0 MEDIUM; 4 LOW; 4 informational flags.**
Every compression edit is pure connective prose or author-approved restructuring; no
number, interval, register, qualifier, or claim direction changed; all five 10-audit
repairs are in place; NC-05's 3/1/6 register is intact at all four sites; censored-cell
semantics are internally consistent in both captions (compact side first-hand, full side
inherited); no new unsupported synthesis.

| Severity | Count | IDs |
|---|---|---|
| CRITICAL / HIGH / MEDIUM | 0 | — |
| LOW | 4 | LΔ-1…LΔ-4 |
| Informational (orchestrator action items) | 4 | IΔ-1…IΔ-4 |

## 2. Repairs from the 10-audit — all verified PRESENT

| Repair | Site (current) | Status |
|---|---|---|
| RM-1 (four-member theory nonclaim in §4 preamble) | E:390–393: "…all structural or conditional, with proofs and supporting statements in Appendix~B; they assert no perplexity ordering, no token-attention equivalence, no subquadratic complexity, and no intrinsic memory bound." | ✓ |
| RM-2 (MQAR null recipe-scoped in Intro) | E:164–166: "…stays near chance for every configuration under the local routing recipe…" | ✓ |
| RL-4 (bias/mask residual clause) | E:603–607: "…to within $0.015$ for every configuration …; the small excess over the coefficient is the bias and mask tensors counted in Proposition~\ref{prop:refined-memory-law}." | ✓ |
| RL-5 (island-vs-blur "configuration" disambiguation) | E:141–142: "…in nine of the ten tested sequence-length/batch configurations" | ✓ |
| RL-7 (best-of-trajectory term in abstract) | E:95–96 (and E:171–172) | ✓ |
| M-1 (Student-t in words) | E:523–527 | ✓ (unaffected by this round) |
| M-2 "(both seed 0)" | E:796 | ✓ |
| M-4 (S-5 b25 attribution) | E:757–758: "with b25 reached $0.936$ … $0.8956\pm0.0407$ …" | ✓ |
| M-3 (PPL-only qualifier, code-free) | E:151–154 | ✓ |

## 3. Item-by-item delta verification

**Item 1 — §5 subsection→paragraph conversion.** `\section{Experiments}` (E:489) followed
by five run-in `\paragraph{…}` units, labels kept: `sec:exp-setup` (E:492–493),
`sec:results-sd-grid-final` (E:529–530), `sec:results-group-diagnostics` (E:618–619),
`sec:results-natural-ar` (E:666–667), `sec:results-lca-frontier` (E:738–739). No
`\subsection` remains in the active §5 region (the ones at E:863+ sit inside the inactive
`\iffalse` block). Content comparison against the 10-audit state: every claim sentence,
number, and qualifier previously verified is present verbatim or in the author-listed
trimmed form (item 4 below). ✓ **But see LΔ-1 (reference rendering).**

**Item 2 — F2 compact swap** (`figure`, 0.78`\columnwidth`, `fig_sd_matrix_delta_compact.pdf`,
caption E:544–560, label `fig:sd-matrix-delta` kept). Mandated caption content, point by point:
- Four larger configurations named: "L2048/B4, L3584/B3, L3584/B4, and L4096/B3" (E:550–551). ✓
- 3/1/6 paired register with named islands: b25-favoring (L512/B3, L512/B4, L4096/B3),
  token-favoring (L512/B16), six overlapping, App C paired-table pointer (E:551–555). ✓
  Matches Intro (E:147–151) and §6 (E:1239–1240) exactly. **NC-05 consistent.** ✓
- Marker legend sentence: "In panel (a), a thick frame with a corner triangle marks b25
  cells whose interval excludes zero in favor of b25; a thin dotted frame marks overlap."
  (E:555–557). ✓ (markers correctly assigned to the ΔPPL panel, matching the PPL-only
  paired register).
- L4096/B4 gray/nothing-imputed note, now b50/b100: "At L4096/B4, where no token control
  exists, b50/b100 cells show absolute values in gray and b0/b25 exceed memory; nothing is
  imputed." (E:557–559). ✓ — internally consistent with the compact column set
  (b0/b25/b50/b100; b75 dropped). Cross-consistency: §5.2 prose (E:536–539, E:611–612)
  and §6 (E:1241–1242) still censor token/b0/b25 and call b50's trainability a
  feasibility result, not a measured win. ✓
- B16 appendix note: "The B16 island appears only in the appendix register." (E:559–560). ✓
- Pointer to the full matrix: "(blur allocations b0, b25, b50, and b100 shown; b75 and the
  complete matrix are in Appendix~E, Figure~\ref{fig:sd-matrix-delta-full})" (E:545–547). ✓
- Panel structure retained: "(a) ΔPPL; (b) ΔGiB" (E:548–549), so the Intro's
  `(Figure~\ref{fig:sd-matrix-delta}b)` pointer (E:154, M-3) still resolves. ✓
- The caption's headline sentence ("b25 improves the mean frontier relative to both token
  and b0 …") references only columns the compact actually shows (token/b0/b25). ✓

**Item 3 — new App E subsection with the full figure.** [INHERITED-FROM-PROMPT — see IΔ-1.]
Main-text side (the pointer at E:545–547) verified. The appendix side (existence of
`\label{fig:sd-matrix-delta-full}`, caption stating b75 is included, and its L4096/B4 gray
enumeration reading b50/b75/b100) is beyond my read window and must be confirmed by the
orchestrator (§5).

**Item 4 — specific trims.** Each verified against the 10-audit text:
- (a) §5.2 statistical-reading sentence (E:571–574): "The paired register is a mean
  quality–memory frontier comparison, not a theorem or a settled universal superiority
  claim; its direction is coherent: …" — the two load-bearing nonclaims and the direction
  sentence kept; only the meta-reference "follows Figure's register" dropped. ✓
- (b) §5.3 (E:631–634): the inequalities parenthetical removed; "satisfy the two
  consistency inequalities of the two-candidate fiber in all 53 populated cells
  (Appendix~C, Table~\ref{tab:two-candidate-routing})" kept. ✓ (see LΔ-3 for the dropped
  proposition pointer).
- (c) §5.4 MQAR (E:672–675): rephrase is content-identical ("ran at one synthetic context
  length, so it tests … not how it scales"); "direct all-past atom selection was not
  tested" kept. ✓
- (d) §5.5 trims: "Perplexity is dominated by local context, so a failure of global
  aggregation would be invisible in it." kept (E:740–741); the dropped callback clause was
  connective (C-70's core intact; see LΔ-4). Merged supervision sentence (E:746–748):
  "…training on 20,000 examples; the initial LCA calibration supervised only the final
  token." — the LCA-specific fact kept and the point is duplicated at E:750–751
  ("final-token-only supervision"). "Table~\ref{tab:lca-frontier} reports the resulting
  frontier." (E:769): the recipe identification survives by adjacency (the repaired recipe
  is enumerated at E:756–757, two sentences up) and in the table's own caption [inh];
  C-72's selection rationale + inversion intact (E:763–768). "The memory advantage grows
  with context length: −12.5% … −21.1% … −26.2%" (E:773–775) — numbers untouched.
  "…so we report endpoint and best-of-trajectory values" (E:807–808) — NC-17 substance
  kept. Bridge coupling (E:847–849): "Because the global fiber with gathered scoring is
  memory-infeasible, this bridge couples global candidate exposure to dense scoring, so
  its causal object is the complete routing recipe." — NC-19's core kept; the dropped
  "isolates bandwidth but not those two choices" nuance is carried empirically by the
  fiber-only control sentence (E:843–846). ✓
- (e) §6: fixed-peak-VRAM item merged with a semicolon (E:1268–1271), content intact
  (C-92 item 2). "in the larger ones" (E:1275) — cosmetic. ✓
- (f) Intro: NC-03 caveat merged and present (E:154–155: "…and shorter configurations can
  still favor dense token attention."). §3 generality sentence (E:232–234): "The
  architecture admits any collection of resolution groups, each determined by a window
  size and a stride; the reported experiments instantiate two." ✓ E2-compliant. Feasibility
  sentence (E:612–616): "crosses the observed memory boundary while keeping perplexity
  near the best measured longer-context configurations, as the multiresolution allocation
  view predicts when score memory, rather than parameter count, becomes the limiting
  resource." ✓ — boundary-crossing, quality comparability, and the prediction condition
  all kept; the separate "not a direct win" statement still stands at E:611–612 + §6.

**Item 5 — number integrity.** Full re-sweep of the reachable text against the 10-audit
register: no number, interval, sign, or percentage changed anywhere (frontier pair,
coefficient vectors, 0.015, 2.4–2.6, 53/53, mass ranges, route-removal ranges + two zero
islands, D-9 anchors, MQAR 18/0.000247/0.90, AR means + exact decomposition + gate
triplets, bridge +0.174/+0.146/+0.233 and DiDs, cross-recipe values, all four ablation
pairs, LCA calibration cascade incl. 0.936/0.8956±0.0407 attributed to b25, ΔVRAM
percentages, 33746/24916, dropout-free set incl. N-F2 scoping "0.936±0.007 … 0.880 …
single-seed control" at E:827–829, reverse-bridge eight groups + token control + both
attribution controls, 0.68/0.44/0.54, 0.985 ×2, 7× launcher). ✓ **Zero numeric drift.**

**Item 6 — inactive regions.** `\iffalse` block 1 (E:855–1223) spot-compared against the
frozen source's legacy block: content identical; still inactive. Blocks 2–3 [inh:
untouched by this round per the edit manifest].

## 4. Findings (LOW only), with surgical repairs

**LΔ-1 — reference-rendering ambiguity after the subsection→paragraph conversion (LOW,
navigational; no claim harmed).** Seven `Section~\ref{…}` sites point at the five new
paragraph labels and will now render identically as "Section 5" (assuming `neurips_2025`
leaves `\paragraph` unnumbered; if numbered, they render 5.1–5.5 and there is no issue):
E:319 (reverse bridge), E:411 (route-removal diagnostics), E:471–472 (coefficient
comparison), E:486 (premise checks), E:500 and E:502 (task-list pointers), E:1235
(calibration sequence). No explicit "Section 5.X" string exists anywhere; every affected
sentence remains true of §5 as a whole, so no mandated claim is damaged.
*Optional repair (one example):* E:486 "Section~\ref{sec:results-sd-grid-final} checks
them on the WikiText-2 matrix" → "the WikiText-2 frontier experiments check them
(Section~\ref{sec:results})". Compile first; if the class renders distinct paragraph
numbers, no action is needed.

**LΔ-2 — compact-caption sign convention now implicit (LOW).** The old caption's explicit
"ΔPPL = PPL(set) − PPL(token); ΔGiB = GiB(set) − GiB(token)" is compressed to "Cells print
five-seed mean differences: (a) ΔPPL; (b) ΔGiB; negative (teal) favors the set
configuration" (E:548–549). Since both axes are lower-is-better, "negative favors set"
pins the convention unambiguously; no misreading available. The dropped "peak GiB = PyTorch
maximum allocated training memory" is covered by the §5.1 conventions (E:521–522).
*Optional repair:* append "(set minus token)" after "mean differences". Not required.

**LΔ-3 — `prop:two-candidate-identities` lost its main-text pointer (LOW, navigational).**
The §5.3 trim removed both the inequality statement and the proposition reference; the
reduction claim now rests on the App C table pointer alone (E:634). The claim itself is
unchanged.
*Optional repair:* insert "(Proposition~\ref{prop:two-candidate-identities})" after
"reduce to one number per head" (E:627). Not required.

**LΔ-4 — two motivation-context clauses dropped in §5.5 (LOW).** The C-70 callback ("the
probes above give no evidence about what set states retain …") and the standard-LM half of
the supervision contrast ("Where standard language modeling supervises every next-token
position, …") are gone. The load-bearing cores survive: "invisible in perplexity"
(E:740–741) and "the initial LCA calibration supervised only the final token"
(E:747–748, duplicated as "final-token-only supervision" at E:750–751). No repair.

## 5. Informational flags / orchestrator action items (not findings)

- **IΔ-1 (confirm, one compile + one look):** the new App E "Full Quality–Memory Matrix"
  subsection exists beyond my read window. Confirm (i) `\label{fig:sd-matrix-delta-full}`
  exists so the E:546 `\ref` resolves; (ii) its caption states b75 is included; (iii) its
  L4096/B4 gray-cell note reads **b50/b75/b100** (the full column set), so the two
  captions are jointly consistent with the censored-cell semantics. The compact side is
  verified first-hand; the full side is inherited from the edit manifest.
- **IΔ-2 (visual audit pending):** the compact figure is a new render; confirm glyph-level:
  b75 column absent, CI-exclusion markers present on the b25 cells (thick+triangle at
  L512/B3, L512/B4, L4096/B3; dotted elsewhere), gray absolute cells at L4096/B4 for
  b50/b100, B16 absent. (Carries over RI-4 from the 10-audit.)
- **IΔ-3:** compile check for undefined references generally (no new textual labels were
  removed in this round; paragraph labels were kept in place).
- **IΔ-4:** appendix tail (App A beyond E:1669, App B, C, D, E-minus-new-subsection)
  unchanged by this round; state inherited from the 10-audit + 09c (b_lm-free readout
  additionally re-confirmed first-hand at `eq:readout-appendix`, E:1665–1669).

*End of delta audit. No file was modified by the auditor.*
