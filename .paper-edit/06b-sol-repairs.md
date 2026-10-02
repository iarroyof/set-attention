# 06b — Sol repair directive and execution (post Phase-4 audit)

Date: 2026-09-16. Role: main agent acting as Sol per `.paper-edit/MODEL-POLICY-AMENDMENT.md`
(author directive of 2026-09-16: the main agent takes over all sol-max roles while
OpenAI credits are exhausted; k3-max remains the semantic auditor — the Phase-4 audit
`05-semantic-audit-kimi.md` was produced by k3-max before this repair pass).

Input: `05-semantic-audit-kimi.md` — verdict PASS-CLEAN (0 CRITICAL, 0 HIGH,
4 MEDIUM, 24 LOW). Working copy before repairs: SHA-256 `…` (see 05-build-metrics
header chain); after repairs below: `4e08f133e5dcd79075c5cfefa41afcf9a38845d34404617cd5fc2b0a723255aa`.

## Decisions

### Applied (all MEDIUM + the two mandated LOWs)

| Finding | Repair executed in `.paper-edit/paper_9p.tex` |
|---|---|
| M-1 (seed-`n` symbol violates R3) | §5.1 conventions clause rewritten in words: "every 95% interval computed over seeds uses Student-$t$ half-widths ($t_{0.975,4}=2.776$ at five seeds; $t_{0.975,2}=4.303$ at three)". No `$n$` as a seed-count symbol remains in the main text; Theorem 4's coarse-head `$n$` is untouched. |
| M-2 (single-seed label dropped) | "(both seed 0)" inserted after "for full routing" in the top-$k$ bandwidth sentence (§5.5). Numbers unchanged. |
| M-3 (N-F3 PPL-only qualifier not landed, R6/BC-7) | Clause appended to the Intro register: "; the paired register is a perplexity comparison --- at L512/B3 and L512/B4 b25's peak memory is slightly higher than token's (Figure~\ref{fig:sd-matrix-delta}b)". Matches the regenerated `paired_b25_token.tex` ΔVRAM +78/+98 MiB cells. |
| M-4 (S-5 row attribution) | "with the b25 row" inserted before "reached $0.936$" in the §5.5 calibration sentence, removing any b75 misattribution. |
| L-1 (BC-13 typo, appendix) | Duplicated "interval" deleted in App B proposition item 3: "…95% interval over the five seeds on L2048/B3…". |
| L-2 (A2 mapping sentence, 02c-repair resolution 2) | Added to App A §lm-head: "The main text writes $p_{\mathrm{next}}$ for the next-token distribution written $p$ in this appendix." |

### Also applied (zero-length, source-restoring)

- L-16 (partial): restored `\citep{dao2022flashattention}` on the "Chunked or fused
  dense scoring" sentence in §6 — the citation existed at the source's fused-kernel
  suggestion (O:1822–1823); this restores attribution, it does not invent a citation.
  The `vaswani2017attention`/`bengio2003neural` losses are accepted as authorized
  Related-Work compression and are NOT restored.

### Deferred (not applied; left for the author gate)

- L-3 (representative b25-vs-b0 numeric pair in §5.2, required by 02b): **deferred.**
  The working copy is ~2 pages over the 9.0 hard target; adding content now works
  against the pending overage decision. The claim (C-47) is unchanged and the evidence
  (F2 + appendix matrix) is intact.
- L-4…L-15, L-17…L-24: accepted as authorized compression-level losses (none change
  claim strength; the audit's claim-coverage table traces every one). No action.
- L-22/L-23 cosmetic register residuals: accepted.

## Page-count status and stop condition

The pre-repair compile (`05-build-metrics.md`) gave `main_text_end_page=11` —
**2.0 pages over the 9.0 hard target** (baseline 21). These repairs are
length-neutral to slightly additive; they do not address the overage.
Post-repair recompile (Docker, scratch `__paperedit_wc.tex`, SHA-256
`4e08f133…55aa`): `compile_status=PASS`, **`main_text_end_page=11`**,
`total_pdf_pages=54`, 0 errors, 0 overfull boxes, 0 undefined
references/citations in the final pass (`dao2022flashattention` resolves via
bibtex). Per 04f step 4
("vuelve a detenerse si al compilar el texto principal pasa de 9 páginas") the
workflow STOPS for the author here.
The overage protocol (04e §A.1) is NOT applied; A4 (appendix register pass) remains
out of scope pending its own checkpoint.

## Integrity

- Frozen source `example_paper_conference_flat.tex` SHA-256 unchanged:
  `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`.
- Forbidden files untouched; three `\iffalse` blocks untouched by these repairs.
- Compilation via Docker `texlive/texlive:latest` on a scratch copy
  (`__paperedit_wc.tex`); the frozen source is never overwritten.
