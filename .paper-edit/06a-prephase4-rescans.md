# 06a — Pre-Phase-4 verification rescans (03c-repair §5.3 mandatory)

Date: 2026-09-16. Executed by the orchestrator on the frozen source
(SHA-256 `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`) before Phase 4.
Scans exclude the three `\iffalse` blocks (1398–1766, 3398–3555, 3704–3761) and comment lines.

## (i) Complete 95%-interval / SD / bootstrap rescan

Scope: active source, `tables/*.tex` (including `\input`ed files), `neurips_checklist.tex`,
generator scripts reachable from active displays. Result: **every hit maps to the repaired
inventory (02c-repair §6)**. No unmapped hit.

- Paired b25−token register (source 669–673): 1.96 → regenerated under Student-t by 05a;
  favors column 3/1/6; caption names t and drops the ci95-matching claim. ✓
- Route-removal intervals (source 846–850): 1.96 → regenerated under t; exactly 2
  zero-containing cells (L1024/B4, L2048/B3 b25 coarse) computed dynamically into the caption;
  no flips (05a gate PASS). ✓
- `fig:sd-blur-path-frontier` caption (643–644), `fig:sd-group-routing-diagnostics` caption
  (4027), LCA figure captions (1276, 1286, 1304): already Student-t; consistent with their
  generators (`build_mrp1_paper_assets.py` `_mean_ci`/`_cell_ci`/route-series;
  `plot_lca_*.py` T_CRIT_95_DF2=4.303). ✓
- `fig:sd-mechanism-allocation` caption (4052): says only "95% confidence intervals" → the
  Phase-4 appendix edit names Student-t and adds the FIG offset sentence (04e A.6). ✓ pending
  in the edit spec.
- AR gate/bridge/cross-recipe intervals (997–1014, 1034–1045): paired 10,000-resample
  sequence-block bootstrap — unchanged by A5. ✓
- ± registers (matrix table, AR tables, LCA frontier, reverse bridge): sample SD — unchanged. ✓
- `tab:vram-quadratic-law` (seed-invariant, "no confidence interval applies"),
  `tab:allocation-p premise` (caption now names "one Student-t 95% interval over the five
  seeds" — 05a), `tab:lca-frontier` (± SD): consistent. ✓
- Checklist error-bars answer (`neurips_checklist.tex:112–114`): already states sample SD vs
  95% Student-t, 10,000-draw sequence-block bootstrap, labeled single-seed exceptions —
  consistent with the post-A5 state; no change needed. ✓
- Historical/legacy scripts: `plot_a7_*.py`, `plot_causal_diagnostics.py`, and the 1.96
  `summarize_*` scripts feed only `\iffalse`-inactive displays or historical registers —
  re-confirmed non-feeding. `summarize_sd_grid_seeded_partial.py` is currently df-correct
  Student-t (T95 at :34); historical `pairwise.tsv` stays a 1.96 artifact (split documented). ✓
- Shared helper `mean_ci95` (`build_mrp1_extra_tables.py:80–92`) byte-untouched; only the two
  authorized writers switched to the df-correct local `mean_ci95_t` (05a). ✓

## (ii) Complete \ref / \eqref / \cref scan

Scope: active source + `tables/*.tex` labels + `neurips_checklist.tex`.
**164 active labels; 167 active references; 0 dangling references.**

Disposition check against 02c-repair §7 (all confirmed):

- Retiring labels with zero refs: `sec:results-all-fine-control`, `sec:results-blur-capacity`,
  `sec:results-lca-task` ✓ (zero-ref confirmed). Floats moving with zero refs:
  `fig:lca-l4096-trajectories`, `fig:set-dictionary-architecture` ✓.
- `sec:results-claim-boundary`: refs at 1314 (sentence deleted under AD-1) and **3902** —
  re-pointed in the same edit pass to the new §5.2–§5.4 range (02c-repair R5). ✓ planned.
- `sec:results-lca-claim-boundary`: sole ref 1869 dies with the Future Work removal. ✓ planned.
- Labels kept on renamed sections to minimize re-pointing: `sec:results` → new §5
  (refs 1354, 1849, 3350, 3680); `sec:model-overview` + `sec:executed-model` → new §3
  (refs 170*, 244, 1910; *170 dies with D-1); `sec:main-theory` → new §4 (ref 2341);
  `sec:results-sd-grid-final` → §5.2 (refs 600, 3902 re-point); `sec:results-group-diagnostics`
  → §5.3 (ref 510); `sec:results-natural-ar` → §5.4 (refs 600, 896, 3202);
  `sec:results-lca-frontier` → §5.5 (refs 1396, 1889).
- `sec:background-primitives-tasks` retires (content redistributed); its App E.1 ref at 3786
  is re-pointed in the E.1 heading repair to §5.1/§3. ✓ planned.
- Float refs becoming appendix pointers (labels travel with the floats; refs resolve to
  appendix numbers): `fig:benchmark-lm-paths` (273, 622, 1356), `tab:mrp2-ar-hits` (975, 1024),
  `tab:mrp2-ar-hits-global-bridge` (1051), `fig:lca-blur-frontier` (1120),
  `fig:lca-topk-bandwidth` (1166). ✓ planned.
- Equation refs 407–408 (`eq:main-router-score`, `eq:main-routed-head`) disappear with the M-c
  sentence replacement; all other `eq:main-*` labels are unreferenced and travel with their
  units. ✓
- Checklist refs are appendix-only (`app:compute-resources`,
  `tab:current-experiment-record`, `app:assets-and-licenses`) ✓; its Limitations justification
  is re-pointed to §6 in the Phase-4 edit (04e A.6).

## Figure assets verified present

`out/final_paper_bundle/plots/main/fig_sd_matrix_delta.pdf` (79,106 B) and
`fig_model_overview.pdf` (33,668 B), produced and audited in 05b (APPROVE). Referenced from the
working copy as `../plots/main/…`, consistent with the other figures.

## Conclusion

Both mandatory rescans are complete and clean. Phase 4 editing is unblocked on the
verification side.
