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
