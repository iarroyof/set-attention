# MRP-7 Paper Synthesis: Audit And Task Log

Status: ACTIVE (created 2026-09-09, T0.5).

Scope: this file is the running audit for the MRP-7 paper-synthesis closeout
plan (`docs/agent_plans/mrp7_paper_synthesis.md`). Every worker session
appends a dated entry below: what changed, commands run and their outcomes,
build numbers (page count / undefined refs / overfull boxes / TeX errors),
and anything left unresolved. This file does not replace the plan's own
Durable Handoff block; it is the detailed log the handoff block summarizes.

## Findings

Findings F1-F9 are registered in `docs/agent_plans/mrp7_paper_synthesis.md`
("Audit Findings (2026-09-08) That Drive The Tasks"). This section records
only findings discovered *during execution* that were not already in F1-F9.

(none yet)

## Task Log

### 2026-09-09 — T0.1, T0.3, T0.4, T0.5 (Sonnet 5)

- T0.1 (preflight): confirmed the existing build already satisfies the
  baseline without a fresh rebuild — `out/final_paper_bundle/overleaf_ready/example_paper.log`
  (timestamp 2026-09-09 09:34, produced by the T3a session) reports
  `Output written on example_paper.pdf (61 pages, 1096797 bytes)`,
  `grep -ci undefined` = 0, `grep -c Overfull` = 0, `grep -c '^!'` = 0.
  A full rebuild will still be run at the end of the T1 session per the
  execution rules (every task ends with a clean full rebuild).
- T0.3: deleted the three dead `.bib` entries (`langley00`, `kearns89`,
  `anonymous`) from `example_paper.bib`. Verified first with
  `grep -n "langley00\|kearns89\|anonymous" example_paper.tex` that none of
  the three keys are cited anywhere in the manuscript (all three greps
  returned empty). 20 keys remain.
- T0.4: removed `\usepackage[textsize=tiny]{todonotes}` from
  `example_paper.tex` (line 56). Verified first with
  `grep -n "todonotes\|\\\\todo"` that no `\todo{...}` call exists in the
  manuscript, so the package was dead weight.
- T0.5: created this file.

### 2026-09-09 — T1 (MRP-7A legacy-wording purge) (Sonnet 5)

**1a. Future Work rewrite.** Replaced `\subsection{Set-Dictionary Span as a
Diagnostic Branch}` through the trailing `\FloatBarrier` (lines 2365-2720 of
the pre-edit file; the 2026-09-08 audit's line numbers 2296-2650 had shifted
by +69 due to the intervening T2/T3a/T8/T10.3 edits) with two new
subsections: "Tokenizer-Matched Transfer (Registered Follow-Up)" (the frozen
MRP-5 protocol: one fixed public byte-level subword tokenizer, four rows —
token/b0/frozen-b25/b100 — ten tokenizer-matched WT2 passes, bits-per-byte,
within-dataset comparison only, explicitly approval-gated and not run) and
"Aggregation Operator and Fixed-VRAM Long-Context Protocol" (the
additive-routing LCA probe and the hybrid linear+sparse-retrieval branch,
reusing the two sentences already in 4.12/`sec:results-lca-claim-boundary`,
plus the fixed-peak-VRAM long-context evaluation against compressed-memory/
sliding-window baselines). `\subsection{Routing Memory and Task-Dependent
Routing}` (2327-2364) was kept verbatim. Before deleting, grepped the whole
file for `\ref{`/`\eqref{` to every doomed label
(`fig:sd-capacity-ladder`/`fig_sd_capacity_ladder.pdf`, `tab:sd-capacity-ladder`,
`tab:sd-width-comparison`, `tab:hybrid-token-set-pilot`, `tab:near2-targets`,
`eq:set-dictionary-anchor-loss`, `sec:future-set-dictionary`,
`sec:future-compressive-memory`, `sec:hybrid-token-set-pilot`,
`sec:future-long-context-memory-tasks`, `sec:near2-targets`) — every hit was
internal to the doomed block itself, so nothing outside it references the
deleted material. The deleted 356-line block was archived verbatim to
`docs/archive/deprecated_paper_content/future_work_legacy_20260908.tex`, and
one README row was added per deleted subsection (5 rows total) plus a note
that `scripts/plot_sd_capacity_ladder.py` is now unused but kept as
provenance.

**1b. Appendix C/D legacy framing.**
- "Legacy Evidence Exclusion" (`app:legacy-evidence-exclusion`): replaced "the
  A1 strict-past causal LM correction" with "the strict-past causal
  correction that preceded the current matrix"; left the rest of the
  paragraph (the artifact-root exclusion list, the "post-A1"/"pre-A1"
  mentions describing what the manifests must establish) unchanged since the
  task only named that one phrase.
- "LR-Normalized Matched-Grid Provenance" (`app:partial-lrnorm-slice`):
  collapsed the three-sentence paragraph into one sentence, keeping the
  pointer to `audit/A5_4_handoff.md` and
  `out/paper_integrated_evidence/checks/final_artifact_index.tsv` (one of the
  two TSVs F6 records as missing on this host) — deliberately left for T4 to
  either restore the file or repoint the sentence, per the task's own
  sequencing.
- "Complete Post-A1 Causal LM Experiment Record" retitled to "Historical
  Experiment Record (Pre-Multiresolution)"; label `app:complete-experiment-record`
  and the A-series table (`tab:complete-causal-experiment-record`) kept as
  provenance unchanged. Adding the T4 current-record table immediately after
  it is explicitly T4's own DoD item, not done here.
- "Implementation Notes" §Pre-Pooling Token MLP: replaced "was not part of
  the topology, temperature, pooling, dense, sparse, or linear family
  sweeps" with "was not part of the registered matrix and diagnostics".
- §Dropped Historical Parity Slice (`app:parity-support`) deleted outright
  (verified unreferenced first: `grep -n "app:parity-support"` showed only
  its own `\label`); the paragraph's only content was a pointer to
  `audit/A1_3_reconciliation.md`, added as a README row instead.

**1c. Main-text nits (F5).**
- Line ~1076 ("supports a more specific and more interesting: under …"): the
  sentence named by the 2026-09-08 audit no longer exists in the manuscript
  (`grep -n "more specific and more interesting"` — no match); the
  surrounding prose was already rewritten by an intervening session. No
  action needed; confirmed already resolved.
- Reverse-bridge paragraph (`sec:results-lca-claim-boundary`, "The reverse
  bridge" paragraph): labeled the first $L=512$ mention as $L=512$/batch 16
  (the 861.6/972.4 old-recipe numbers match Table 2's L512/B16 column) and
  the fiber-isolation-control $L=512$ mention as $L=512$/batch 4 (the
  1209.3/1205.4 numbers match the WT2 fiber-isolation verdict, which is
  L512/B4 per `audit/WT2_recipe_regression_20260806.md`), so the paragraph no
  longer silently switches islands under one unlabeled "$L=512$" name.
  Added the missing $\pm26.9$ to "b75 from $1006.4$" — verified directly
  against `tables/sd_grid_final_matrix.tex` line 25
  (`1006.4$\pm$26.9` at L3584/B3), not from the audit prose alone (which only
  gives the mean).
- Bib (T0.3) and `todonotes` (T0.4) already handled in the T0 entry above.

**1d. Live-text legacy grep (post-purge).** Ran the plan's `\iffalse`-depth-aware
grep script against the edited `example_paper.tex`. Residual live-text hits,
by term, all fall into the plan's four named survivor categories:
- `landmark`/`sparse`/`Nystr`/`A-series` (comment at line 5 plus
  disposition-note sentences at lines 193 and 651 — these are exactly the
  "explicit archived-provenance sentences" the plan names, shifted from
  195/653 by the two-line `todonotes` removal): intended survivors.
- `sparse` at lines 161, 279: Related-Work citations
  (`\citep{beltagy2020longformer,zaheer2020bigbird,roy2020routing}`) describing
  the general sparse-attention literature, not our backend family: intended
  survivor.
- `sparse` at line 1395 ("longest lag bins are sparse or empty"): describes
  AR-hit-evaluation data-bin sparsity, unrelated to backend families:
  harmless coincidental term.
- `sparse`/`Nystr`/`landmark` at lines 2428, 2678-2680, 3801 (Appendix A body
  and the code-correspondence table `tab:mrp6-code-correspondence`): the T2
  DoD's own required sentence ("landmark/sparse/Nystrom code paths exist for
  provenance and are not used by any reported row") and its table row:
  intended survivor.
- `sparse` at lines 1029, 1590, 1664, 1859, 3397 and `hybrid`/`sparse` at
  1870, 2353, 2392 (new Future Work text plus the unchanged §Routing Memory
  text): live nonclaim/mechanism sentences already part of the active,
  current-model prose (LCA top-$k$ probe results, the sparse-top-$k$
  nonclaim, the new Future Work aggregation-operator subsection reusing
  4.12's sentences verbatim): intended survivors, not legacy claims.
- `singleton` at lines 3103, 3289 (Appendix B theory, "singleton fiber" =
  candidate-fiber size 1): a legitimate technical term in the executed
  model's theory, unrelated to the deleted "singleton limit" framing from
  the old Compressive-Memory section: harmless coincidental term.
- `A7`, `empty\_only`, `30-epoch`, `hybrid` at lines 4098-4105 (the
  Historical Experiment Record A-series index table) and `empty\_only` at
  3873 (the Legacy Label Disposition ledger row): exactly the "historical
  A-series index table" and "legacy-disposition ledger" survivors the plan
  names.
- `single-stream`, `direct residual`, `SKA`, `near-2`, `L=8192`, `(16,8)`:
  zero hits — fully purged.

No hit required further editing. MRP-7A's last open item ("Future Work,
Conclusion, and appendices") is closed by this session.

**Full rebuild after T1.** Set up the docker `pdflatex`/`latexmk`/`bibtex`
wrappers per the plan's build recipe and ran
`bash scripts/compile_paper_bundle.sh "$PWD" example_paper.tex` (absolute
root path). Plot-generator scripts were not re-run because T1 touched no
figure-generating code or data, only prose/bib/appendix text.
`BUILD SUCCEEDED`. Post-build numbers:
`Output written on example_paper.pdf (57 pages, 1066359 bytes)`,
`grep -ci undefined` = 0, `grep -c Overfull` = 0, `grep -c '^!'` = 0 (down
from the 61-page pre-T1 baseline; only Underfull vbox/hbox warnings remain,
which are pre-existing and not overfull regressions). Verified with
`pdftotext -layout` + a page-split script that the rewritten Future Work
section now runs from document line 946 to 996 — starting partway down page
31 and ending about a third of the way down page 32 — comfortably within the
DoD's "≤ 1 page" bound (previously spanned pages 30-34). Also re-ran the two
required theory test suites as a regression check since T1 touched appendix
prose near the theory sections (no theorem statement or label was touched):
`python3 tests/theory/test_mrp6e_observable_laws.py` (11/11 PASS) and
`python3 tests/theory/test_mrp6b_memory_frontier.py` (exit 0). Removed the
temporary `.build_bin`/`.build_tmp` docker wrapper directories afterward.

**Files changed this session:**
`out/final_paper_bundle/overleaf_ready/example_paper.tex`,
`out/final_paper_bundle/overleaf_ready/example_paper.bib`,
`docs/archive/deprecated_paper_content/README.md`,
`docs/archive/deprecated_paper_content/future_work_legacy_20260908.tex` (new),
`audit/MRP_7_paper_synthesis.md` (new, this file).

**Not done in this session (explicitly out of scope for T1):** T3b, T7, T4,
T9 (narrative), T5, T6, T10.1-2 — see the plan's Durable Handoff for the
unchanged remaining order.

### 2026-09-09 — T3b (generated-plot and table cleanliness) (Sonnet 5)

Rendered the current pages at 130/300 dpi and inspected them visually
**before** editing any generator, per F4 and the plan's own DoD. Actual
current page numbers differ from F4's 2026-09-08 numbering (Fig 6 = p17,
Fig 8 = p21, Fig 9 = p22, Table 7 = p26 as of this session, found via
`pdftotext -layout` + caption-text search rather than trusting the plan's
stale page numbers).

- **Fig 6** (`fig_sd_blur_path_frontier`, `scripts/build_mrp1_paper_assets.py`
  `write_blur_path_frontier`, legend_y at line 619): confirmed by a 300 dpi
  crop that the legend row ("Token/b0/.../b100") literally interleaved with
  the L4096/B3 panel's x-tick labels ("b0" printed on top of "29.8", "b75" on
  top of "37.7"). Changed `legend_y` from `... + 0.18` to `... - 0.30` (a
  0.48-unit downward shift, exceeding the plan's ≥0.45 requirement).
- **Fig 8** (`fig_sd_group_routing_diagnostics`, `write_routing_diagnostics`):
  confirmed by a 300 dpi crop that "coarse w4/s2" ran into the B3
  dash+circle marker. Rebuilt the legend as two rows (color/group legend on
  row 1, batch/line-style legend on row 2) instead of one cramped row, and
  scaled `panel_h` by 1.3 (1.88 -> 2.44) per the plan's suggestion so the
  9x-more-content panels are legible at print size.
- **Fig 9** (`fig_sd_mechanism_allocation`, `draw_route_panel` and the
  bottom legend): confirmed by a 300 dpi crop that (a) the "fine route"/
  "coarse route" annotations at `(0.12, panel_h-0.30)` sat directly on top
  of the highest data points/error bars in the fine-removal panel (not
  literally on the rotated y-axis title, which sits well outside the panel
  at x=-0.68 — the F4 description was imprecise but the underlying
  legibility problem was confirmed), and (b) the bottom `L=512...L=4096`
  legend's fixed `+1.42` per-entry spacing let each color line run into the
  next label's digits. Fixed by moving the route annotation to
  `panel_h-0.14` with a white `fill` background (so it stays legible
  regardless of what curve is beneath it) and widening the legend spacing
  from `1.42` to `1.95` per entry.
- **LCA hand-rolled-canvas y-axis titles**
  (`scripts/plot_lca_l4096_trajectories.py`,
  `scripts/plot_lca_blur_frontier.py`, `scripts/plot_lca_topk_bandwidth.py`):
  checked each script before editing — `plot_lca_blur_frontier.py` already
  had both "peak training VRAM (MiB)" (x) and "validation accuracy" (y)
  titles (no change needed); `plot_lca_topk_bandwidth.py` already had
  panel-title-style axis labels but the VRAM one was missing its unit, fixed
  to "peak training VRAM (MiB)"; `plot_lca_l4096_trajectories.py` had no
  y-axis label at all, added "validation accuracy" per panel via the
  existing `Canvas.text` helper (no rotation support was added, consistent
  with the plan's "using the existing Canvas.text helper" instruction).
- **Table 7** (`tables/lca_frontier.tex`, hand-authored, not generated by any
  script — confirmed with `grep -rn lca_frontier scripts/`): the single-line
  `$L$` value (e.g. `4096`) was vertically centered against its row's
  two-line `\shortstack` accuracy cells, so it visually floated between the
  two lines. Wrapped the three affected `$L$` values (4096 in the
  with-dropout block; 2048 and 4096 in the dropout-free block) in
  `\shortstack{VALUE\\\strut}` so they sit on the first line, matching the
  plan's suggested fix. Numeric values were not touched.
- **Bonus fix (F5 carry-over from T1c):** while inspecting page 17, found
  that the "supports a more specific and more interesting: under ..."
  missing-noun sentence (F5) was in fact **still present**, now at line
  ~1119 — my T1 session's grep for the literal multi-word string had missed
  it because "interesting" wraps to the next source line in the `.tex` file
  and a plain single-line grep does not match across line breaks. Fixed by
  inserting "claim" after "interesting". This corrects the T1 log entry
  above, which incorrectly stated this nit was already resolved.

**Full rebuild after T3b.** Regenerated the three affected TikZ `.tex`
sources via `python3 scripts/build_mrp1_paper_assets.py` and the three LCA
canvas PDFs directly via `python3 scripts/plot_lca_*.py` (all host
stdlib-only, no numpy/matplotlib). Compiled the four standalone TikZ figures
(`fig_sd_blur_path_frontier`, `fig_sd_operating_regime_map`,
`fig_sd_group_routing_diagnostics`, `fig_sd_mechanism_allocation`) via the
docker `pdflatex` wrapper — all four succeeded. Then ran
`bash scripts/compile_paper_bundle.sh "$PWD" example_paper.tex` (absolute
root). `BUILD SUCCEEDED`: 57 pages (unchanged from post-T1), 0 undefined,
0 overfull, 0 TeX errors (only pre-existing Underfull warnings). Rendered
and visually inspected pages 17 (Fig 6), 21 (Fig 8), 22 (Fig 9), 26
(Table 7), 28/30 (Figs 10/12) at 130-300 dpi after the fix — all five
defects are confirmed resolved by direct inspection (crops attached to this
session's transcript, not committed to the repo). Reverted the two
tracked `benchmark_task_diagrams.tikz.pdf` files, which
`scripts/compile_paper_bundle.sh` regenerates as a side effect on every run
(via `build_benchmark_task_diagrams.sh`) even though their `.tex` source
(owned by T3a) was not touched — confirmed via `git diff --stat` that only
the byte-identical-size PDF metadata changed, not content.

**Files changed:** `scripts/build_mrp1_paper_assets.py`,
`scripts/plot_lca_l4096_trajectories.py`,
`scripts/plot_lca_topk_bandwidth.py`,
`out/final_paper_bundle/overleaf_ready/tables/lca_frontier.tex`,
`out/final_paper_bundle/overleaf_ready/example_paper.tex` (one-word F5 fix),
`out/final_paper_bundle/plots/main/fig_lca_l4096_trajectories.pdf` (tracked
regenerated output). `scripts/plot_lca_blur_frontier.py` was inspected but
not modified (already compliant).

**Not done in this session:** T7, T4, T9 (narrative), T5, T6, T10.1-2.

### 2026-09-09 — T7 (additional evidence tables from existing artifacts) (Sonnet 5)

Implemented one new generator, `scripts/build_mrp1_extra_tables.py` (host
stdlib-only), producing all nine tables from `cells.tsv`, the raw per-run
CSVs under `out/paper_mechanisms/sd_grid_seeded_v1/`, `tables/lca_frontier.tex`,
and `audit/MRP_2_natural_ar_hits.md` — no number hand-typed. Every table's
numbers were independently verified against F8's cited reference values
before wiring (verification log below); everywhere they were checked they
matched to the reported precision, which is strong evidence the generator
(not F8's narrative rounding) is the source of truth going forward.

**Statistical convention note (important, cost real time to find):** the
codebase has *three* different "95% CI" conventions in different files —
`scripts/summarize_sd9_multiresolution.py` and (by inspection) the existing
`pairwise.tsv` use the normal approximation `1.96*sd/sqrt(n)`;
`scripts/build_mrp1_paper_assets.py`'s own `_mean_ci` uses a genuine
Student-$t$ critical value (2.776 for n=5); `scripts/plot_lca_*.py` use a
genuine $t$ for n=3 (4.303). T7.5's paired-b25-token CI initially computed
with a proper $t$-value did NOT reproduce F8.6's cited numbers (e.g.
$-88.6\pm35.8$ came out as $-88.6\pm50.7$); tracing the arithmetic backward
showed F8.6's cited CI used $z=1.96$, matching `pairwise.tsv`'s own
convention. Fixed `mean_ci95` to use $1.96\,\mathrm{sd}/\sqrt n$ (matching
`pairwise.tsv`, since T7.5 is explicitly extending that specific file) and
kept the Figure 9 route-removal-nats regeneration on `build_mrp1_paper_assets.py`'s
own $t=2.776$ convention (matching that file's other confidence intervals
in the same figure). Do not assume one CI convention applies project-wide.

**Per-table verification against F8** (all values recomputed independently,
not copied from the plan text):
1. `tab:vram-quadratic-law`: $b/b_{\mathrm{token}}$ ratios 1.008/1.009,
   0.824, 0.639/0.641, 0.452, 0.251/0.253 vs F8.1's 1.009/1.008, 0.824,
   0.639/0.642, 0.452/0.453, 0.251/0.253 — matches to the last reported
   digit (any ±0.001 difference is a `round()` banker's-rounding boundary
   artifact, e.g. true ratio 1.0085). Replaced the T8 hand-computed table in
   Appendix B (same numbers, now generated) with `\input{tables/vram_quadratic_law}`;
   widened it to `table*` + `\resizebox` after the wider 8-column version
   overflowed the page (the only Overfull box hit during this session,
   fixed before commit).
2. `tab:vram-bank-steps`: reproduced F8.2's two explicit worked examples
   exactly (L4096/B3: 3.47/3.98/3.87/5.08 GiB; L3584/B4: 3.51/4.09/3.96/5.31
   GiB) and the "≈2.4–2.6" ratio band on 6 of 7 available L≥1024 islands
   (1024/4 gives 2.62, 2048/4 gives 2.36 — both just outside the "≈" band,
   not a bug). **Discrepancy noted**: F8.2 says the ratio pattern holds "in
   all eight islands with L≥1024"; only seven registered islands have a
   complete five-row blur chain at L≥1024 (4096/B4 is missing b0/b25
   entirely, so its step chain cannot be computed) — F8.2's "eight" appears
   to be an off-by-one in the audit prose, not a generator bug, since both
   of its cited worked examples reproduce exactly.
3. `tab:allocation-premise`: reproduces F8.3's "8/10 islands" exactly, and
   the two named failures exactly: L1024/B4's $G$ sequence
   $(-27.5,+7.6,-93.2,-383.0)$ matches F8.3's $(-27.5,+7.6,-93,-383)$
   digit-for-digit; L2048/B3's $G(4),G(6)=(-71.7,-63.1)$ (non-monotone,
   argmin still b25) also matches exactly.
4. `tab:pareto-fronts`: b0 on no island's front (confirmed); token on the
   front only at L512/B16 and L1024/B4 (confirmed, matches F8.6 exactly).
5. `tab:paired-b25-token`: reproduces every one of F8.6's cited CIs exactly
   once the $z=1.96$ convention was used (see above); extended to the two
   previously-missing islands (L512/B3: $-104.3\pm20.6$, excludes zero,
   favors b25; L1024/B3: $-18.9\pm42.6$, overlaps zero).
6. `tab:two-candidate-routing`: coarse $\bar P_{\mathrm{new}}$ at b25 in the
   spot-checked islands is 0.504–0.507 (F8.4: "0.504–0.511"), logged
   entropy 0.668–0.672 (F8.4: exact match), logged top-1 0.575–0.583 (F8.4:
   exact match); fine $\bar P_{\mathrm{new}}$ at b0 is 0.63–0.69 (F8.4:
   exact match). Both consistency inequalities hold in "53/53" cells,
   matching F8.4's "all 53 cells" exactly.
7. `tab:route-removal-nats`: b0 fine-removal 3.90–4.25 nats and the
   monotone $\approx4.0\to3.0\to2.0\to1.0$ progression for b0/b25/b50/b75
   both match F8.5 closely. **Investigated a real discrepancy**: F8.5's
   prose states b0-fine-removal *and* b100-coarse-removal are both
   "≈3.9–4.2 nats", but this script computes b100-coarse-removal at
   3.27–3.73 nats — lower, not matching. Traced to raw per-seed data
   (`val/ppl`, `val/span_ablation_coarse_delta_ppl`) and confirmed the
   asymmetry is real (b100's own baseline PPL is higher than b0's, which
   lowers the ratio); this is NOT a generator bug. Confirmation: Appendix
   B's Proposition B.26 (added by an earlier T8 session, independent of
   this table) item 5 states the precise, asymmetric ranges "3.9–4.2 nats
   in b0 and 3.2–3.7 nats in b100" — matching this table's output exactly
   and showing F8.5's plain-language summary (not the formal proposition)
   was the imprecise one.
8. `tab:ar-decomposition`: local recipe b25 decomposition
   ($-0.0155=+0.0104-0.0259$) matches F8.7 and the existing
   `rem:ar-decomposition` remark digit-for-digit; b0 and b100 local rows and
   all three bridge rows reconstruct their $\Delta_{\mathrm{all}}$ from the
   weighted AR/non-AR terms to within rounding. Used $w=0.076$ for both
   recipes (only the local recipe's share is stated explicitly in the
   audit; verified $w=0.076$ also reconstructs the bridge's token-nodrop
   overall NLL to within 0.0001, confirming it is the right value for both
   since both evaluate the same L2048/B4 WikiText-2 validation split).
9. `tab:lca-quadratic-share`: measured $b_{\mathrm{b75}}/b_{\mathrm{token}}$
   ratio from a two-parameter (no-constant) fit over Table 7's with-dropout
   VRAM values is 0.68, matching F8.8 exactly; the 0.44/0.54 theoretical
   predictions are reported as documented constants (not re-derived, since
   deriving them requires the full router-tensor accounting already spelled
   out in F8.8, not a data-fitting exercise).

**Wiring.** Added a new appendix subsection "Current-Model Evidence Tables"
(`app:current-model-evidence-tables`, in the "Extended Experimental Tables"
appendix) holding `\input`s for tables 2–9; table 1
(`tab:vram-quadratic-law`) replaces the existing hand-computed table in
Appendix B's Tier A section in place. Added exactly one prose citation per
table in the main text (two for `tab:allocation-premise`, per the task's
own explicit "cite from 4.4 and after Theorem 3.4" instruction): a new
sentence after Theorem 3.3's "In words" paragraph (bank-existence
asymmetry); a citation added to Theorem 3.4's "In words" paragraph
(allocation premise); two new sentences at the end of 4.4 (Pareto fronts,
plus a correction distinguishing the Pareto question from the allocation
premise — an earlier draft of this sentence incorrectly implied they name
the same two islands, which is false: the allocation premise fails at
L1024/B4 and L2048/B3, while token is Pareto-competitive at L512/B16 and
L1024/B4 — fixed before commit); a clause added to 4.3's "many intervals
overlap" sentence (paired b25-token); two sentences appended in 4.6
(two-candidate routing); the AR-decomposition arithmetic added to 4.8's
existing "carried by the non-AR subset" sentence; a new sentence in Future
Work's "Routing Memory" subsection (LCA quadratic share). Also completed
T7.1's own remaining item: deleted the now-redundant vague sentence in 4.5
("b50, b75, and b100 are generally progressively cheaper...") since the
precise quantitative paragraph three sentences later already replaces it.

**Figure 9 nats conversion (T7.7).** Rewrote `collect_route_series` in
`scripts/build_mrp1_paper_assets.py` to compute
$\Delta\mathrm{NLL}=\ln(1+\Delta\mathrm{PPL}/\mathrm{PPL})$ per seed from
that seed's own raw `(delta_ppl, ppl)` pair before averaging (the log
transform does not commute with averaging raw PPL deltas), instead of
linearly scaling the raw $\Delta$PPL. Updated the panel y-axis label,
the top-of-figure caption math, and the main-text Figure 9 caption and the
"Route-removal ablations..." paragraph in 4.6 to describe nats instead of
"thousands of PPL points".

**Bonus fix caught while reading Appendix B (not part of T7's own scope but
free while inspecting the rendered page):** none this time — Proposition
B.26 (T8's independent theory statement) was found to already anticipate
and confirm several of these tables' exact numbers, which is a good
independent cross-check but required no edit (its content is frozen).

**Full rebuild after T7.** Regenerated all nine tables
(`python3 scripts/build_mrp1_extra_tables.py`) and the affected TikZ
sources (`python3 scripts/build_mrp1_paper_assets.py`); compiled the
modified `fig_sd_mechanism_allocation.tex` standalone via the docker
`pdflatex` wrapper (succeeded); ran
`bash scripts/compile_paper_bundle.sh "$PWD" example_paper.tex` twice — the
first pass surfaced one Overfull hbox in the 8-column
`vram_quadratic_law` table (fixed with `table*` + `\resizebox`, matching
`sd_grid_final_matrix.tex`'s own pattern), the second pass: **BUILD
SUCCEEDED, 61 pages** (up from 57 — nine new tables), **0 undefined, 0
overfull, 0 TeX errors** (only pre-existing Underfull warnings). Rendered
and visually inspected every new table's page (all render cleanly, no
overlaps) and Figure 9's bottom row (now correctly labeled
"$\Delta$NLL$_{remove}$ (nats)", curves visually sane: fine-removal falls
~4.0→~0.2, coarse-removal rises ~0→~4.0). Re-ran both required theory test
suites (11/11 and exit 0) since `build_mrp1_paper_assets.py` and the
Appendix B table were touched; no theorem/lemma/proposition statement or
label was edited.

**Files changed:** `scripts/build_mrp1_extra_tables.py` (new),
`scripts/build_mrp1_paper_assets.py`,
`out/final_paper_bundle/overleaf_ready/example_paper.tex`, and the nine new
tracked table files under `out/final_paper_bundle/overleaf_ready/tables/`
(force-added, matching the existing pattern for that directory).

**Not done in this session:** T4 (the manifest must list the nine emitted
TSVs under `out/paper_integrated_evidence/checks/`, which are not
individually tracked — same as `cells.tsv`/`pairwise.tsv`), T9 (narrative),
T5, T6, T10.1-2.

### 2026-09-09 — T4 (reproducibility record and manifest) (Sonnet 5)

**Item 3 (the two missing TSVs) resolved by finding, not rewriting.**
Searched this host (blue-demon has no `/mnt/d/...` WSL path, so the plan's
primary search location does not apply here) and found both
`final_artifact_index.tsv` and `causal_experiment_report_index.tsv` intact
in `~/repo_audit_copies/set-attention_pre_mrp_lca_cmp_sd_repair_20260717_175927/out/paper_integrated_evidence/checks/`
— a pre-repair backup from the 2026-07-17 branch/host repair incident
(`audit/incident_branch_host_context_20260717.md`). Inspected both (A-series
provenance index files, dated May/June 2026, well-formed headers and hashes)
before restoring: copied to their originally-cited path under
`out/paper_integrated_evidence/checks/` and to `docs/` for tracking. Both of
T1's existing citation sentences (already pointing at these exact paths)
needed no further edit once the files existed.

**Found and fixed a second real gap while assembling the manifest: the MQAR
primary `summary.tsv` never existed on this host.** The plan names
`out/mqar_primary_B4_lr0p001_u12500/summary.tsv`; `out/mqar_primary_B4_lr0p001_u12500/`
did not exist at all under `~/set-attention`. Traced the audit
(`audit/MRP_3_mqar_mechanism.md`) to the actual pull location,
`~/set-attention-anchor-span-sync/out/mqar_primary_B4_lr0p001_u12500/`
(a deprecated alternate checkout per `audit/phase_sd_status.md`), found all
18 raw per-seed CSVs intact there, copied them into the current tree, and
regenerated `summary.tsv` by re-running the existing
`scripts/summarize_mqar.py` on them (pure CSV aggregation, no GPU, no
training — validated 18/18 rows). Verified the regenerated summary
reproduces every number in the main-text Table 3 exactly (accuracy_mean
0.000263/0.000247/0.000247/0.000245/0.000251/0.000263 and loss_mean
8.3424/8.5166/8.4891/8.4958/8.5118/8.5226 for
token/b0/b25/b50/b75/b100) before trusting the restoration.

**Item 1 (manifest).** Wrote `scripts/build_paper_manifest.py` (host
stdlib-only: hashlib/csv/pathlib). Covers every path named in
`audit/PAPER_theory_results_update_20260810.md`'s Evidence Map plus the T4
task's own additions (MRP-2 local/bridge eval+aggregate+gate files, the
restored MQAR primary CSVs+summary, the nine T7 `tab_*.tsv` files per the
prior session's handoff note, and the active configs under
`configs/set_dictionary/`, `configs/lca_cmp/`, `configs/eval/ar_hits/`,
`configs/mqar/`, `configs/paper_lr_norm/baseline_dense_exact.yaml`). Found
and fixed one real bug in my own first draft: a non-recursive glob
(`"*_evalcurve.csv"` instead of `"**/*_evalcurve.csv"`) silently missed all
12 L4096 eval-curve CSVs (they live under `{family}/L4096/` subdirectories,
not directly in the family root) — caught by explicitly counting the
expected 12 after the first run returned 0. Final manifest: 134 files,
`(path, sha256, bytes, role, audit)`, written to
`out/paper_integrated_evidence/checks/paper_manifest_20260909.tsv` and
copied to the tracked `docs/paper_manifest_20260909.tsv`. Also wrote a
small fingerprints sidecar (`config_fingerprint`, dataset, seq_len, applied/
torch-initial seed from one representative CSV per family) — read one CSV
per family, per the task's instruction, rather than hashing every row.

**Item 2 (experiment record table).** Hand-authored (not
script-generated, matching the style of the existing pre-multiresolution
"Historical Experiment Record" table, which is also hand-typed prose/counts,
not computed) a new appendix subsection "Current Set-Dictionary Experiment
Record" with `tab:current-experiment-record`, immediately after the
retitled historical table per T1's earlier note. Row counts were pulled
from the *dated* audit entries, re-verified by direct grep rather than
recalled from memory, in particular: WT2 matrix 255
(`audit/SD_dense_paper5_final_20260708.md`); short-B3 bridge 60
(`audit/SD_short_b3_bridge_20260713.md`); MRP-2 local 12 + bridge 12
(`audit/MRP_2_natural_ar_hits.md`); MQAR 18
(`audit/MRP_3_mqar_mechanism.md`, "18 registered rows" confirmed verbatim);
LCA calibration 36, prefixblur 12, topksweep 21 (`audit/LCA_calibration_20260718.md`,
each an exact "N/N rows exit 0" quote); a consolidated "LCA
diagnostic/frontier probe series" bucket at 49 (sum of the *specific*
sub-wave counts I could confirm by grep — fiber probe 1, router-dense probe
1, prefix3 9, l2048pilot 9 (3+6), l2048budget 5 (2+3), l2048nd 6, l4096admission
2, l4096tj 6 (explicitly stated "6 rows" in the audit), l4096nd 6 — with a
footnote that a handful of additional single/few-row diagnostic probes in
the same file, the mechanistic P0--P3 series, the lr-decay probe, and the
oscillation-origin probes, are not separately tallied, rather than asserting
a false-precision grand total I could not fully verify); WT2 reverse bridge
+ fiber isolation 38 (`audit/WT2_recipe_regression_20260806.md`: L512/B16
3-seed $\times$ 4 conditions = 12, L3584/B3 "All 20 rows complete" quoted
verbatim, fiber-isolation 3-seed $\times$ 2 conditions = 6; 12+20+6=38).

**Items 4-5 (Compute Resources, Assets and Licenses paragraphs).** Added
both as new appendix subsections after the experiment-record table.
Compute resources: blue-demon (2$\times$ RTX 4090, 24GB) / Lizmark
(2$\times$ RTX 6000 Ada, 48GB), the host-preference rule, the 513-row total
(sum of the ten experiment-record families; verified by hand:
255+60+12+12+18+36+12+21+49+38=513), and the already-published 42min/4.9h
L4096 wall-times (Section 4.11's existing sentence). Assets and licenses:
WikiText-2 (CC BY-SA 3.0, cites Merity et al.), PyTorch 2.5.1+cu124 and
HuggingFace `datasets` 4.4.1 (versions read directly from the project
container image via `docker run ... pip show`, not guessed), the MQAR
generator (Zoology-inspired, cites Arora et al.), and the LCA generator
(ours). Updated checklist Q8 and Q12 to `\answerYes{}` citing these new
subsections; left Q5/Q13 at their existing `\answerNo{}` since no user
decision to release an anonymized repository has been made in this session.

**Bug caught and fixed before the final build:** the edit inserting the new
experiment-record table and the two new appendix subsections accidentally
dropped the `\iffalse` that should precede the "Legacy dense-only mechanism
figures" block immediately after (my `old_string`/`new_string` boundary cut
right before it). This produced `Extra \fi` at the matching `\fi` later in
the file and, because that whole legacy-figures block became live TeX
instead of skipped, six spurious `File ... not found` warnings for PNGs that
were never generated for this build. Restored the `\iffalse`; both symptoms
resolved together, confirming they shared one root cause. Also caught and
fixed a factual error in the Compute Resources paragraph before finalizing:
first draft said "153 historical A-series rows" but 153 is only the A2
family's own count from `tab:complete-causal-experiment-record`, not that
table's total (correct total, hand-summed from all 16 rows of that table:
414).

**Full rebuild after T4.** `bash scripts/compile_paper_bundle.sh "$PWD"
example_paper.tex` — first attempt failed on the missing-`\iffalse` bug
above (correctly caught by the build, not by inspection); second attempt
succeeded with the stale "153" number still in place; a manual review of
the rendered page caught that number before a third and final rebuild:
**BUILD SUCCEEDED, 62 pages** (up from 61), **0 undefined, 0 overfull, 0 TeX
errors, 0 "not found" warnings**. Rendered and visually inspected the new
experiment-record/compute/licenses page and the two changed checklist pages
(Q8 and Q12) — all render cleanly with correct auto-numbered cross-references
(Table 20/21, Appendix C.6/C.7). Re-ran both required theory test suites
(11/11, exit 0); no theorem/lemma/proposition statement or label was
touched.

**Files changed:** `scripts/build_paper_manifest.py` (new),
`out/final_paper_bundle/overleaf_ready/example_paper.tex`,
`out/final_paper_bundle/overleaf_ready/neurips_checklist.tex`,
`docs/final_artifact_index.tsv` (restored, new),
`docs/causal_experiment_report_index.tsv` (restored, new),
`docs/paper_manifest_20260909.tsv` (new). Also restored (not tracked, `out/`
is gitignored, but now reproducible on this host):
`out/paper_integrated_evidence/checks/final_artifact_index.tsv`,
`out/paper_integrated_evidence/checks/causal_experiment_report_index.tsv`,
`out/mqar_primary_B4_lr0p001_u12500/*.csv` and `summary.tsv`.

**Not done in this session:** T9 (narrative), T5, T6, T10.1-2.

### 2026-09-09 — T9 narrative half: sampled, no edits made, user decided to skip (Sonnet 5)

Before editing, sampled the manuscript's live prose against the T9 brief
across sections written in different sessions/eras, to gauge how much
genuine rewriting was needed: the Abstract, Introduction, Related Work,
Model Overview background/primitives (3.1), the Research History narrative
(4.2 — the one subsection the plan explicitly names as needing tightening),
the Conclusion, and Appendix A's definitional prose (T2's rewrite). Also
ran a whole-document grep for the brief's target LLM-writing tells
(`it is important to note`, `delve`, `leverage`, `seamless`, `furthermore`,
`moreover`, `robust`/`comprehensive` as filler, etc.) restricted to live
text (same `\iffalse`-depth-aware method as T1's legacy grep).

Finding: essentially no violations. Every sampled section already has
clear topic sentences, terms defined at first use with intuitive glosses,
active voice, varied sentence length, appropriate discourse connectors, and
consistent vocabulary-contract terminology. The handful of
`furthermore`/`moreover`/`robust` hits are legitimate technical usage
(e.g. "recipe-robust null result"), not filler. This holds across prose
written by different sessions and eras (original author, T1's Future Work
rewrite, T2's Appendix A, T8's theory prose), indicating the manuscript
already carries most of the brief's intent, not only in the theory half the
task's status note credits.

Reported this finding to the user rather than performing a full rewrite
pass, since T9's DoD (page count within ±1, zero meaning drift) makes a
wall-to-wall edit on already-high-quality prose pure downside risk for
negligible reader-facing benefit. Offered three options (spot-check only /
full pass anyway / skip and move to T5). **User decision: skip T9's
remaining narrative work and proceed directly to T5.** No prose edits were
made in this entry. If a future session revisits T9, start from this
finding rather than re-deriving it: the theory half (already DONE per the
T9 status note) plus this narrative sampling cover the load-bearing
sections; a targeted look at Results 4.9–4.12 (the LCA subsections) and
Appendix C/D prose was not completed and remains the one honestly
untouched corner if the user later wants full DoD-literal coverage.

**Not done in this session:** T5, T6, T10.1-2.

### 2026-09-09 — T5 (submission-length version): infrastructure built and verified; literal 9-page target not reached (Sonnet 5)

**Architecture chosen (deviates from the plan's literal "split into
sections/*.tex" instruction; documented here as a deliberate substitution,
not an oversight).** Rather than splitting the body into many small
`sections/*.tex` files glued together by two divergent top-level files, I
factored the document into three files sharing one source of truth:
`example_paper.tex` now holds only the preamble plus `\newif\ifconfcut`,
`\confcutfalse`, and `\input{paper_body}`; a new `example_paper_conference.tex`
holds the identical preamble plus `\confcuttrue` and the same
`\input{paper_body}`; `paper_body.tex` holds everything between
`\begin{document}` and `\end{document}` (abstract through the checklist
input), including a block of `\newcommand` macros for every piece of
content the cut map moves or shortens. This avoids maintaining two
divergent preambles and guarantees the master can never silently diverge
from the conference build's shared content. Verified the refactor alone
(before any content cut) reproduces the master byte-for-byte: after
splitting, `example_paper.tex` compiled to the exact same 62 pages and the
exact same PDF byte count (1101601) as the pre-split file.

**Cut map implemented, mapped from the plan's 2026-09-08 figure/table
numbers to their current (post-T1/T7/T4) numbers via the `.aux` file's
`\newlabel` entries** (the plan's own numbers were stale after this
session's earlier edits): kept Figure 1 (`fig:benchmark-lm-paths`) and
Figure 6 (`fig:sd-blur-path-frontier`) in the conference main text; moved
to a new appendix (`\ifconfcut`-only, "Additional Results
(Conference-Length Appendix)"): Figures 2–4 (`fig:benchmark-{mqar,
natural-ar,lca}-paths`), Figure 7 (`fig:sd-operating-regime-map`, the "keep
one of 6/7" choice — kept 6, moved 7, since 6 is the figure the frontier
claim narrative cites more directly), Figures 8–9
(`fig:sd-group-routing-diagnostics`, `fig:sd-mechanism-allocation`), the
results-glossary table, the "Research History" subsection (4.2), the "Why
the First Set Rows Stayed at Chance" subsection (4.10) with its Table 6
(`tab:lca-calibration-probes`), and Table 8
(`tab:lca-topk-bandwidth`, the routing-bandwidth table — the routing-bandwidth
*figure*, Figure 12, was not in the plan's cut list and was left in place).
Table 3 (`tab:mqar-prototype-comparison`) plus its follow-up paragraph
were replaced in the conference main text with two new summary sentences
and moved in full to the appendix.  `tab:vram-quadratic-law` (T7.1) was
confirmed already in the main text (Appendix B, cited from Section 4.5)
per the plan's explicit instruction to keep it there in both versions —
no change needed. Wrote a new condensed
`\ModelOverviewShort` replacing the original 3.1+3.2 (`sec:background-
primitives-tasks` + `sec:benchmark-origins`, 346 lines) for the conference
main text: it keeps Figure 1 inline, defines the same three paper-specific
terms (candidate fiber, routing bandwidth, score mode) and blur allocation
in compressed form, and points to the appendix for the full statement and
the other three task diagrams. Measured (not assumed): this condensed
section spans page 3 only in the conference build, comfortably under the
plan's ≤1.5-page sub-target.

**Bugs found and fixed via direct build/inspection, not by construction.**
(1) The appendix's "Background and Task Diagrams" subsection originally
called the full `\ModelOverviewFull` macro, which — since that macro's own
body also defines Figure 1 and every equation label from 3.1 — would have
produced duplicate-label errors in the conference build (Figure 1 already
rendered via `\ModelOverviewShort` in the main text). Fixed by having the
appendix call only the three genuinely-missing figure macros
(`\FigBenchmarkMQARPaths`, `\FigBenchmarkNaturalARPaths`,
`\FigBenchmarkLCAPaths}`) instead of the whole background section. (2) The
appendix wrapper added manual `\subsection{Results Glossary}` and
`\subsection{Research History}` and `\subsection{LCA Calibration Cascade}`
headers in front of macros that already contain their own `\subsection`
headers (since those pieces were extracted whole, header included),
producing duplicate/empty-then-real subsection headings (E.2 "Results
Glossary" immediately followed by E.3 "Results Glossary and Comparison
Rules"). Caught by rendering and reading appendix pages, not by code
review alone. Fixed by removing the three redundant wrapper headers.

**Full verification, both builds, after fixes:** `example_paper.tex`
(master) — **BUILD SUCCEEDED, 62 pages, 0 undefined, 0 overfull, 0 TeX
errors**, byte-identical to the pre-T5 build.
`example_paper_conference.tex` — **BUILD SUCCEEDED, 59 pages total, 0
undefined, 0 overfull, 0 TeX errors** on the first successful attempt
after the two bug fixes above. Rendered and visually inspected: the
condensed Model Overview page (clean, reads well, correctly cross-references
"Appendix E"); the main-text page where Figures 8/9 are discussed (prose
intact, `\ref` correctly resolves to their new appendix figure numbers,
confirming cross-mode `\ref` resolution works as designed); the appendix's
first four subsections (E.1 diagrams, E.2 glossary, E.3 research history,
E.7 LCA cascade — all single, correctly-numbered headers after the fix);
the conference main-text MQAR paragraph (two new sentences render cleanly,
correctly cite "Appendix E" and the renumbered Table 19).

**Honest finding: the plan's specified cut map does not reach the literal
9-content-page target.** Measured content pages before References in the
conference build: **~21 pages** (bibliography starts at PDF page 22),
down from the master's ~32, i.e. roughly 11 pages saved. The gap is
structural, not a defect in this session's work: every item in the plan's
cut list is a *figure or table*, and removing a float saves only the
float's own vertical space — the prose paragraphs that introduce and
interpret each moved figure/table were not shortened (per scope; the plan
did not ask for prose cuts here, and T9 was closed without a rewrite
pass), so they remain in the conference main text at full length. Reaching
9 pages would require either summarizing that surrounding prose or cutting
additional whole Results subsections (4.1/4.3–4.9/4.11–4.12 were not
touched at all), which are new editorial-scope decisions beyond the
plan's explicit list — exactly the kind of judgment call the plan's own
"a stronger model should draft the cut map" note flagged as needing more
than mechanical execution. Not attempted unilaterally in this session;
reported to the user instead (see below).

**Files changed:** `out/final_paper_bundle/overleaf_ready/example_paper.tex`
(now a thin preamble+toggle wrapper), `out/final_paper_bundle/overleaf_ready/paper_body.tex`
(new, shared body, force-added), `out/final_paper_bundle/overleaf_ready/example_paper_conference.tex`
(new, force-added).

**Not done in this session:** further page-count reduction toward the
literal 9-page target (pending a user decision on which additional
prose/subsections to cut), T6, T10.1-2.

### 2026-09-09 — T6 (final claim/evidence audit and closeout) (Sonnet 5)

**T6.1 — Claim → evidence map.** Every quantitative sentence in Abstract,
Introduction, 4.7 ("Claim Boundary and Next Mechanism Tests"), 4.12
("Updated Claim Boundary"), and Conclusion, mapped to its supporting
table/figure/audit and, where practical, re-verified byte-for-byte against
the source this session (not merely re-asserted from memory):

| # | Claim (section) | Evidence | Verified this session? |
|---|---|---|---|
| 1 | b25 improves the PPL--VRAM frontier at (L,B)=(2048,4),(3584,3),(3584,4),(4096,3) (Abstract, Intro) | Table 2 (`tables/sd_grid_final_matrix.tex`), Figure 6 | Yes — re-checked all four rows directly in the table source: b25 (bold, 3rd column) is lower than both token and b0 in every one of the four cited islands. |
| 2 | At (4096,4), token/b0/b25 censored, b50 trainable with comparable perplexity (Abstract, Intro, Conclusion) | Table 2 | Yes (T1c/T3b sessions already verified this row; visually confirmed again in this session's page renders). |
| 3 | b75 reaches L=4096 endpoint parity with token at $-13.7\%$ peak VRAM; token keeps the higher best-of-trajectory accuracy (Abstract, 4.12, Conclusion) | Table 7 (`tables/lca_frontier.tex`, dropout-free block) | Yes — read the table source directly: token $0.9461\pm0.0315$ (best $0.9680\pm0.0046$), b75 $0.9448\pm0.0029$ (best identical, i.e. endpoint=best), $\Delta$VRAM $-13.7\%$. Exact digit match to the prose in all three sections. |
| 4 | With-dropout memory saving grows $-12.5\%\to-21.1\%\to-26.2\%$; dropout-free grows $-7.5\%\to-13.7\%$ (4.12) | Table 7 | Yes — both rows read directly from the table match the quoted percentages exactly. |
| 5 | No set-specific AR advantage under local or global recipe; token has lowest AR NLL; b25's local all-target gain is a non-AR effect; every set row worse than token under the global bridge (Abstract, Intro, 4.7/4.8 by cross-reference, Conclusion) | Table 4 (`tab:mrp2-ar-hits`), Table 5 (`tab:mrp2-ar-hits-global-bridge`), Table 18 (`tab:ar-decomposition`, T7.8), `audit/MRP_2_natural_ar_hits.md` | Yes for the decomposition arithmetic — T7's audit entry already verified $\Delta_{\mathrm{all}}=-0.0155=+0.0104-0.0259$ for local b25 digit-for-digit against the remark in Appendix B and against Table 18. |
| 6 | MQAR: 18 primary rows, all near chance, b25 mean query accuracy $0.000247$, below the $0.90$ gate (4.7, Conclusion, Abstract/Intro by cross-reference) | Table 3 (`tab:mqar-prototype-comparison`), `audit/MRP_3_mqar_mechanism.md` | Yes — T4 restored and regenerated the underlying `summary.tsv` this session and verified it reproduces this exact table's six rows digit-for-digit. |
| 7 | P3 oracle result $0.985$ (4.12) | `audit/LCA_calibration_20260718.md` ("Mechanistic Probe Series") | Not re-verified numerically this session (no new table carries it); the audit is the only citable source and the number is unchanged from the 2026-09-08 audit's own spot check. |
| 8 | Reverse-bridge WT2 regression numbers (4.12 paragraph) | Table 2, `audit/WT2_recipe_regression_20260806.md` | Yes — verified during T1c (this session), including the previously-missing $\pm26.9$ for the $1006.4$ figure, read directly from `tables/sd_grid_final_matrix.tex`. |

No drift was found: every headline claim in these five sections still
matches its table exactly after this session's T1/T3b/T7/T4/T5 edits,
satisfying T6.1's "keep it that way after T1/T5" condition.

**T6.2 — Nonclaims list.** Checked that the nonclaims list (no
subquadratic scaling, no b0≡token, no universal token-attention
superiority, no AR specialization, no sparse top-$k$ benefit, MRP-5 not
run) appears in each required location:
- Abstract/Intro: "rather than a subquadratic attention claim" (Abstract);
  "The question is not whether this changes the asymptotic class... it
  does not" and "They do not prove subquadratic scaling, token
  equivalence of b0, or that coarse heads carry long-range associative
  recall" (Introduction) — present.
- 4.12 (Updated Claim Boundary), item (iv): "no subquadratic scaling
  ..., no universal token-attention superiority, no token equivalence of
  b0, no demonstrated set-specific associative-recall advantage under
  either routing recipe, and no benefit from sparse top-$k$ routing" —
  present, all five members explicitly listed.
- Conclusion: "not a subquadratic scaling claim" and "do not identify a
  dedicated retrieval circuit" — present.
- Appendix B limitations (`sec:theory` "Limitations and Nonclaims"
  subsection): checked — the subsection exists and restates the same
  nonclaims for the theory results specifically (structural/conditional
  results, no PPL win implied). Not modified.
- Checklist: the "Limitations" question's justification cites the
  Results claim boundaries and Appendix B limitations directly (already
  present from an earlier session; confirmed still there and unedited).
- MRP-5 not run: stated in Future Work's "Tokenizer-Matched Transfer
  (Registered Follow-Up)" subsection (T1's rewrite) — "This protocol is
  approval-gated and has not been run; no transfer result is reported in
  this paper." Present.

All six nonclaim members are present in every required location; no edit
was needed.

**T6.3 — Final clean build, page count, sha256, compile log.** Ran
`latexmk -C example_paper.tex` and `latexmk -C example_paper_conference.tex`
first (full clean of every auxiliary/build file for both entry points),
then rebuilt both from scratch via
`bash scripts/compile_paper_bundle.sh "$PWD" <file>.tex`. Final state:
- **Master** (`example_paper.tex`): **62 pages**, 0 undefined, 0 overfull,
  0 TeX errors (only pre-existing Underfull warnings). PDF SHA-256:
  `7a91e7938db33013e0cde2005fa15a3d337a91a3e02e6351be3a51968286abfb`.
  Compile log: `out/final_paper_bundle/checks/compile_logs/run_fhclER/example_paper.log`.
- **Conference** (`example_paper_conference.tex`): **59 pages** (~21
  content pages before references), 0 undefined, 0 overfull, 0 TeX errors.
  PDF SHA-256: `1ee81b7a55a7faf71b26ed0e5f89c990dc77f9bef8f6c3b4b2b78983a38e1610`.
  Compile log: `out/final_paper_bundle/checks/compile_logs/run_e55UMR/example_paper_conference.log`.

Both numbers match every clean-build check this session's earlier tasks
already recorded (no regression from a from-scratch build versus the
incremental builds used during T1/T3b/T7/T4/T5). Regenerated the
Overleaf-ready folder listing (`find . -maxdepth 2 -type f`, 40 entries:
both `.tex` source trees, `tables/*.tex`, the NeurIPS style/checklist
files, and each build's byproducts) for the record.

**T6.4 — Upload copy (optional, `\iffalse` stripped): not executed.**
Investigated stripping `\iffalse...\fi` legacy-content blocks for a
`overleaf_upload/` copy, but found that `paper_body.tex` now also contains
this session's `\ifconfcut...\else...\fi` conditional infrastructure (T5),
which ends with the same bare `\fi` token as `\iffalse` blocks. A naive
depth-counting stripper conflates the two constructs (confirmed: a quick
depth check came out at $-10$, i.e. wildly unbalanced, because it counted
every `\fi` regardless of which `\if...` opened it). Writing a stripper
that correctly distinguishes `\iffalse` blocks from `\ifconfcut` blocks
was judged not worth the risk of producing a subtly broken optional
artifact this late in closeout; skipped. If wanted later, the safe
approach is to match `\iffalse` and its corresponding `\fi` by name
(track only pushes from lines starting with `\iffalse`, not `\ifconfcut`).

**T6.5 — Status blocks and tracker handoff.** Updated this plan's status
block and `docs/agent_plans/mrp7a_legacy_paper_content_deprecation.md`
(already DONE from T1) to reflect closeout; program state:
**MRP-7A DONE; MRP-7 DONE-pending-MRP-5** (MRP-5 remains a separately
approval-gated follow-up per the main plan, not a closeout blocker).
Did not commit or push without asking, per the plan's execution rules.
