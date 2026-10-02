# 05 — Build metrics after Phase 4 (first compiled working copy)

Date: 2026-09-16. Compiled per the 00-baseline Phase-5 note: the working copy
`.paper-edit/paper_9p.tex` was staged as a scratch file
`out/final_paper_bundle/overleaf_ready/__paperedit_wc.tex` and compiled with
`scripts/compile_and_count_main.py` (Docker `texlive/texlive:latest`, latexmk, 3 passes).
The frozen source was never overwritten.

## Results

- `compile_status=PASS`
- **`main_text_end_page=11`** — the compressed main text occupies **11 pages**
  (references start after page 11). Baseline was 21; target ≤9.0 hard / ≤8.7 safety.
  **Over the hard target by 2.0 pages** — reported to the author; the overage
  protocol (04e §A.1) is NOT applied yet, per the author's instruction.
- `total_pdf_pages=54` (host `pdfinfo`; in-container pdfinfo unavailable as before).
- Final pass: **0 LaTeX errors, 0 undefined references, 0 undefined citations,
  0 overfull boxes** (one 23.6pt overfull in the §3 bank display was repaired
  mechanically by moving the atom definitions to inline text; verified by recompile).
- Build artifacts: `out/final_paper_bundle/overleaf_ready/__paperedit_count_3351287_build/`
  (PDF + launcher log).

## Integrity at compile time

- Frozen source SHA-256 `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`
  (unchanged).
- Working copy SHA-256 after Phase 4: see the Phase-6 audit report header.
- Three `\iffalse` blocks intact and inactive (main-text legacy block re-inserted
  verbatim before §6; two appendix blocks byte-preserved).
- Abstract: 196 words (≤200 per AD-1).
- Four theorem environments byte-identical to source ranges 497–505, 515–524,
  535–562, 581–584 (script-verified diff: empty), literals `anchor\_span` and
  "candidate-gather" inside the environments.
- 153 active labels, 131 active refs, 0 dangling, 0 duplicate labels.
