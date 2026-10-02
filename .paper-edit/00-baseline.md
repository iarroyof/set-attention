# 00 — Baseline, source freeze, and inventory

Date: 2026-09-11
Workflow: two-model 9-page compression (prompts/COLD_START.md), phases 0–3 only in this run.
Repository root: `/home/iarroyof/set-attention` (branch `mrp-lca-cmp-sd`).

## Configuration (paper-edit.toml, authoritative)

- `source_tex = out/final_paper_bundle/overleaf_ready/example_paper_conference_flat.tex`
- `working_tex = out/final_paper_bundle/overleaf_ready/paper_9p_neurips.tex` (toml value)
- venue = NeurIPS; `hard_main_text_pages = 9`; `safety_target_pages = 8.7`
- references excluded from limit: yes; appendix excluded from limit: yes
- `preserve_original = true`; author approval required before first rewrite and before new
  material deletions after first rewrite
- `allow_venue_compliant_layout_cleanup = true`; `allow_formatting_hacks = false`
- models: `semantic_model = k3-max`, `editor_model = sol-max`
- claim/evidence cross-check: `audit/MRP_7_paper_synthesis.md` section "T6 (final
  claim/evidence audit and closeout)" (lines 727–821)
- bibliography: natbib/plainnat, `\bibliography{example_paper}`, bib at
  `out/final_paper_bundle/overleaf_ready/example_paper.bib` (do not change citation keys or .bib)
- compilation: no host LaTeX; `scripts/compile_and_count_main.py` runs latexmk inside
  `texlive/texlive:latest` via Docker.

### Working-copy path decision

The user instruction for this run and `.kimi-code/AGENTS.md` both place all edited prose under
`.paper-edit/`; `.kimi-code/AGENTS.md` names the working copy `.paper-edit/paper_9p.tex`.
The toml's `working_tex` points instead at
`out/final_paper_bundle/overleaf_ready/paper_9p_neurips.tex`. Resolution for this run:
**working copy = `.paper-edit/paper_9p.tex`** (per explicit user instruction "crea/modifica
solo la working copy configurada bajo .paper-edit/"). Nothing is written under
`out/final_paper_bundle/overleaf_ready/` except the compile script's own temporary
`__paperedit_count_*` files (created and removed by the script itself).

## Source freeze (SHA-256)

- source_tex SHA-256: `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`
  (frozen 2026-09-11; if this changes unexpectedly, stop and ask the author)
- working copy `.paper-edit/paper_9p.tex` SHA-256:
  `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`
  — **byte-identical copy of the source; zero prose changes so far.**
- source size: 4180 lines, 234,697 bytes, ~29,873 `wc -w` words (whole file, incl. LaTeX).
- source mtime 2026-09-10 21:23, **newer than** `paper_body.tex` mtime 2026-09-10 18:59
  → flat snapshot postdates the last `\ifconfcut`-build edit; not stale per
  README_paper_edition.md's freshness rule.

## Prohibited files (never opened for editing in this workflow)

- `out/final_paper_bundle/overleaf_ready/example_paper.tex`
- `out/final_paper_bundle/overleaf_ready/example_paper_conference.tex`
- `out/final_paper_bundle/overleaf_ready/paper_body.tex`
- the configured `source_tex` itself (read-only authority)

## Baseline compile (scripts/compile_and_count_main.py, Docker texlive/texlive:latest)

- `compile_status=PASS` (latexmk, 3 pdflatex passes, 0 errors)
- **`main_text_end_page=21`** → baseline main text = **21 pages** (ends immediately before
  `\bibliography{example_paper}` at source line 1892)
- **`total_pdf_pages=59`** (script's in-container `pdfinfo` is unavailable in the texlive
  image — `exec: "pdfinfo": executable file not found`; total obtained by running host
  `/usr/bin/pdfinfo` on the compiled PDF). 59 total / 21 main matches the T6.3 clean-build
  record exactly (59 pages, ~21 content pages before references).
- compiled PDF: `out/final_paper_bundle/overleaf_ready/__paperedit_count_3408432_build/__paperedit_count_3408432.pdf`
- compile log: `out/final_paper_bundle/overleaf_ready/__paperedit_count_3408432_build/__paperedit_count_3408432.launcher.log`
- Reduction required: 21 → ≤9 hard, ≤8.7 safety ⇒ **≈12.3+ main-text pages to remove**.

## Structure inventory (line numbers refer to source_tex)

### Active main text (lines 61–1891; ~13,904 `wc -w` words incl. commands)

| Lines | Section |
|---|---|
| 82–117 | Abstract |
| 119–175 | 1 Introduction |
| 177–221 | 2 Related Work |
| 228–593 | 3 Model Overview (`sec:model-overview`) |
| 231–291 | 3.1 Background and Evaluation Tasks (Condensed) |
| 292–472 | 3.2 Executed Causal Set-Dictionary Model (`sec:executed-model`; eqs. 1–11) |
| 473–594 | 3.3 Structural Theory (`sec:main-theory`; Theorems 1–4 + in-words glosses) |
| 595–1766 | 4 Results (`sec:results`) — active part ends at 1397 |
| 598–613 | Protocol and scope paragraph |
| 615–722 | 4.1 Exact-Dense Multiresolution Set-Dictionary Frontier |
| 723–764 | 4.2 All-Fine Control Is Not the Optimum |
| 765–798 | 4.3 Blur Sweep and Capacity Boundary |
| 799–897 | 4.4 Fine and Coarse Group Diagnostics |
| 898–928 | 4.5 Claim Boundary and Next Mechanism Tests |
| 929–1083 | 4.6 Natural Repeated-Bigram Associative Recall |
| 1084–1110 | 4.7 From Perplexity to Global Aggregation: the LCA Diagnostic |
| 1111–1309 | 4.8 The Memory Frontier on Long-Context Aggregation |
| 1310–1397 | 4.9 Updated Claim Boundary |
| 1768–1799 | 5 Conclusion |
| 1800–1891 | 6 Future Work (6.1 routing memory, 6.2 MRP-5 tokenizer-matched transfer, 6.3 aggregation operator / fixed-VRAM protocol) |

### Active appendix (lines 1900–4176; ~15,838 `wc -w` words incl. commands; excluded from page limit)

- A `sec:model-objects` Implementation-Level Definitions (1903–2336)
- B `sec:theory` Theory: statements, intuition, proofs (2337–3342)
- C `app:extended-experimental-tables` Extended Experimental Tables (3343–3605)
- D `app:implementation-notes` Implementation Notes (3763–3776)
- E `app:conference-additional-results` Additional Results (3778–4176), incl.
  `sec:results-glossary` (E.2, the vocabulary-contract table), research history,
  operating-regime/routing/mechanism figures, full MQAR table, LCA calibration narrative,
  LCA top-k table
- `\input{neurips_checklist}` (4177)

### Inactive `\iffalse ... \fi` blocks (inactive provenance — do NOT count, do NOT reactivate)

- lines 1398–1766: legacy Results (matched backend controls, `empty_only` calibration,
  mechanism sweeps, long-context, convergence, capacity diagnostics)
- lines 3398–3555: legacy pre-A1 Tier-C tables + cross-family complement sweeps
- lines 3704–3761: legacy dense-only mechanism figures

### Floats in ACTIVE main text (10)

1. `fig:benchmark-lm-paths` (figure, l.279) — WikiText-2 dataflow diagram
2. `fig:set-dictionary-architecture` (figure*, l.452) — architecture figure
3. `fig:sd-blur-path-frontier` (figure*, l.635) — blur frontiers
4. `tab:sd-grid-final-matrix` (`\input{tables/sd_grid_final_matrix}`, l.652) — **registered matrix, primary evidence**
5. `tab:mrp2-ar-hits` (table, l.955) — natural-AR local recipe
6. `tab:mrp2-ar-hits-global-bridge` (table, l.1028) — natural-AR global bridge
7. `tab:lca-frontier` (`\input{tables/lca_frontier}`, l.1126) — LCA frontier
8. `fig:lca-l4096-trajectories` (figure, l.1265)
9. `fig:lca-blur-frontier` (figure*, l.1281)
10. `fig:lca-topk-bandwidth` (figure*, l.1295)

### Floats in active appendix (21)

`\input` tables: `vram_quadratic_law` (l.3190), `vram_bank_steps`, `allocation_premise`,
`pareto_fronts`, `paired_b25_token`, `two_candidate_routing`, `route_removal_nats`,
`ar_decomposition`, `lca_quadratic_share` (l.3358–3372), `lca_calibration_probes` (l.4149).
Inline: `tab:mrp6-code-correspondence` (3250), `tab:mrp6-legacy-disposition` (longtable, 3312),
`tab:complete-causal-experiment-record` (3574), `tab:current-experiment-record` (3625),
`fig:benchmark-mqar-paths` (3789), `fig:benchmark-natural-ar-paths` (3803),
`fig:benchmark-lca-paths` (3819), `tab:results-glossary` (3855),
`fig:sd-operating-regime-map` (4007), `fig:sd-group-routing-diagnostics` (4023),
`fig:sd-mechanism-allocation` (4037), `tab:mqar-prototype-comparison` (4058),
`tab:lca-topk-bandwidth` (4153).
`tables/sd_grid_compact_frontier.tex` exists on disk but is **not** `\input` anywhere — orphan.

## Vocabulary contract note ("Table 1")

COLD_START/guardrails' "Table 1 (Results Glossary and Comparison Rules)" is
`tab:results-glossary`, located in Appendix E.2 (`sec:results-glossary`, source l.3846–3878).
In the last recorded conference-build `.aux` it compiles as **Table 18**, and the T6 audit
cites tables by an earlier numbering (e.g. its "Table 18" = `tab:ar-decomposition`).
**Canonical references in this workflow are the `\label` anchors, not printed table
numbers.** Every term used by claim ledger / compression map must resolve to a row of
`tab:results-glossary`; no synonyms.

## Git state note (no action taken — git mutations require author request)

- `example_paper_conference_flat.tex` is inside the gitignored `out/` tree and is not
  committed; README_paper_edition.md recommends one `git add -f` commit of the snapshot so
  the frozen SHA-256 corresponds to a real commit. Deferred to the author.
- `paper_body.tex` is tracked and currently modified vs HEAD (belongs to the out-of-scope
  T5 build; untouched by this workflow).

## Phase-5 compile note (forward-looking, no action now)

The working copy's relative includes (`tables/…`, `../plots/main/…`, `example_paper.bib`)
only resolve from `out/final_paper_bundle/overleaf_ready/`. When Phase 5 compiles
`.paper-edit/paper_9p.tex`, stage a scratch copy of the working tex inside that directory
(scratch `__paperedit_wc_*.tex` name) and run `compile_and_count_main.py` on the scratch
file; never overwrite the source.
