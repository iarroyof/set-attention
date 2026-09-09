# MRP-6D Theory Integration Audit

Status: PASS; amended after the completed MRP-1, natural-AR, MQAR, and LCA
results.

Updated: 2026-08-10.

## Scope

This audit covers the independent proof review and canonical TeX integration
for the current exact-dense multiresolution set-dictionary branch. No
experiments were launched.  The 2026-08-10 amendment also aligns the LCA table,
figure captions, and theoretical vocabulary with already completed evidence;
it does not alter any result value.

Canonical objects audited:

- strict-past endpoint banks with local and global candidate fibers;
- independent fine/coarse banks, poolers, set stacks, features, and routers;
- candidate-gather routing for the local recipe and dense scoring for the
  global LCA recipe, both with empty-fiber zero routes;
- `anchor_span` readout with token MLP and trained anchor disabled;
- exact dense set-attention score tensor materialization;
- conditional routed approximation and discrete allocation results.

## Proof Ledger

| Label or result | Tier | Code object | Assumptions | Status | Empirical dependency | Reviewer-facing claim |
|---|---|---|---|---|---|---|
| `prop:empty-strict-past-fibers`, `prop:interior-candidate-count` | A | `banks.py` strict-past endpoint bank | integer window/stride, group-local bank | Repaired | none | candidate counts are per group and boundary-aware |
| `thm:mrp6-causal-closure` | A | bank, feature, set stack, router, readout | deterministic forward path or fixed training randomness | Retained new | none | logits at `t` depend only on `x_<=t` |
| `thm:contextual-path-factorization` | A | `anchor_span` readout | same current token and position; token MLP/anchor disabled | Retained new | none | historical context factors through routed span |
| `thm:per-head-entropy`, `cor:normalized-head-entropy` | A | per-group router softmax | nonempty group fiber; fixed support for temperature monotonicity | Repaired | none | entropy/top-k bounds are group-local |
| `thm:aggregated-vs-head-entropy`, `rem:entropy-gap-interpretation` | A | group-local routing probabilities | common finite atom space inside one group | Repaired | none | aggregation valid only within group or tagged union |
| `prop:topk-support-entropy` | A | router top-k mask | top-k applied before softmax | Repaired | none | support bounded by `min(c_t^g,k)` |
| `thm:degenerate-topology`, `cor:stride-equals-window` | A | endpoint-window fibers | group-local singleton fiber | Repaired | none | singleton group fibers force deterministic routing |
| common-mixture / strict-inclusion / dimension / rank legacy labels | A | multigroup routing matrix | tagged disjoint union of group atoms | Replaced | none | direct-sum rank ceiling is `sum_g min(H_g,c_t^g)` |
| `thm:exact-dense-score-memory` | A | `DenseExactBackend.forward`; dense router score mode | exact dense set backend; named router score mode | Amended | none | blur changes set-score and dense-router-score coefficients separately inside quadratic families |
| `thm:boltzmann-maxent`, `rem:soft-trimmed-boltzmann` | A/C | pooling rule in `banks.py` | pure Gibbs only under feasible moment/fixed-energy constraint | Repaired | none | implemented pooling is soft-trimmed Gibbs reweighting |
| pooling-gradient labels | B | active full autograd graph | all branch paths would need to be named | Removed | none | no full-graph pooling-gradient theorem retained |
| raw/logged gradient ratio labels | C | diagnostic ratio definitions | variables match logged graph objects | Partially retained | diagnostics only | algebraic stabilizer identity only, no bottleneck causality |
| necessary feasible topology / stride-less-than-window | C | candidate count and routing capacity | group-local nondegeneracy | Repaired | empirical quality not implied | structural routing condition only |
| `thm:mechanistic-decomposition`, bound meaning | B | multigroup route and span | reference atoms, coupling, TV transport, norm bounds | Repaired | premises require diagnostics | conditional routed approximation and span bound |
| effective support / pooling concentration | C | pooling weights | finite probability law | Retained | quality implications empirical | exact identities only |
| `prop:jacobian-sandwich` | B | branch-isolated VJP, not active graph | all active graph paths named | Removed | none | not stated for active model |
| entropy feasible routing / capacity stability | C | routing diagnostics and ranks | structural thresholds only | Repaired | thresholds empirical | no quality threshold theorem |
| loss sensitivity to pooling | B | readout loss | local Lipschitz readout and reference assumptions | Repaired | constants empirical | conditional stability bound |
| topology collapse boundary | C | group-local singleton fibers | per-group condition | Repaired | none | collapse is per group |
| feasible region / joint design / what is proven | C | fixed control tuple | diagnostics and conditional constants | Rewritten | MRP-3 for specialization | diagnostic program definition and nonclaims |
| main-text four legacy statements | A/B/C | current model | see appendix proofs | Replaced | MRP-3 for allocation specialization | four allowed formal statements only |

## Required Defect Audit

- Single-stream/direct-residual model: removed from current formal claims;
  `anchor_span` equations now drive the main theory and appendix.
- Cross-group routing aggregation: rejected unless routed over tagged atoms.
- Finite-temperature Dirac realization: stated only as a limit.
- Boltzmann max-entropy: repaired as pure Gibbs/feasible-moment scope; trimming
  is a reweighting.
- Pooling gradients and Jacobian sandwich: removed for the active full graph.
- Mechanistic proof: replaced by multigroup coupling with explicit reference
  and loss-stability assumptions.
- Pooling collapse quality corollary: downgraded to exact probability
  identities plus conditional diagnostics.
- Empty-fiber proof: repaired with moving endpoint grid.
- Span ablation: described as removing historical-context paths, not unigram.
- Candidate gather and dense scoring: separated as the registered local and
  global router paths; top-k after dense scoring does not reduce the dense
  score allocation.
- b0/singleton/token attention: explicit nonclaim retained.

## TeX Integration

Changed canonical TeX:

- replaced the main theory section with four formal statements and later
  nested it under Model Overview:
  contextual-path factorization, direct-sum multigroup routing capacity,
  exact-dense set/router memory coefficients, and conditional interior
  allocation;
- replaced the detailed theory appendix with the current multiresolution
  definitions, Tier A/B/C results, full proofs, code correspondence,
  limitations, and legacy-label disposition;
- renamed legacy model-object labels to avoid duplicate references while
  preserving the appendix provenance text;
- added `longtable` for the disposition table.

## Validation Record

Commands run locally:

```text
python tests/theory/test_mrp6b_memory_frontier.py
python tests/theory/test_mrp6c_approximation_allocation.py
python tests/theory/test_mrp6a_formal_model.py
python -m py_compile tests/theory/test_mrp6a_formal_model.py tests/theory/test_mrp6b_memory_frontier.py tests/theory/test_mrp6c_approximation_allocation.py
pdflatex -interaction=nonstopmode -halt-on-error -jobname=mrp6d_build -output-directory=../checks/mrp6d_tex example_paper.tex
pdftotext out/final_paper_bundle/checks/mrp6d_tex/mrp6d_build.pdf out/final_paper_bundle/checks/mrp6d_tex/mrp6d_build.txt
scripts/compile_paper_bundle.sh
```

MRP-6A runtime test still depends on local `torch`; Blue-container pytest had
already passed for MRP-6A/B/C before this integration. The local MRP-6A runtime
attempt failed with `ImportError: cannot import name 'nn' from 'torch'`, matching
the earlier local-environment limitation.

Canonical TeX build status: PASS. The amended final PDF is
`out/final_paper_bundle/overleaf_ready/example_paper.pdf`; the archived build
is `out/final_paper_bundle/checks/compile_logs/run_QBwb2p/example_paper.pdf`.
The final log has no TeX error, undefined reference or citation, or overfull
box.  The source-directory build path matches Overleaf and avoids stale
BibTeX auxiliary reuse.

Forbidden/mis-scoped language audit:

- no unresolved `SD-audit` TODO remains;
- no unqualified `identifiable`, `receptive field`, or `token equivalent`
  language remains in the TeX;
- `subquadratic` appears only in explicit nonclaim sentences;
- `linear` appears as the existing landmark-backend family and linear-algebra
  terminology, not as a current subquadratic claim.

Remaining LaTeX warnings are underfull page-layout notices only; no content is
clipped or outside the page in the inspected Model Overview, Table 6, or LCA
figures.

## Known Limitations

The earlier model-object appendix still contains provenance for the older
single-resolution architecture. The current theory section explicitly
supersedes it for set-dictionary claims, and duplicate theorem labels were
renamed so reviewer-facing references resolve to the current proofs.

MQAR specialization remains unsupported after the MRP-3 null.  LCA supplies a
separate task-scoped global-aggregation result; it does not establish PPL
superiority, associative retrieval, or an OOM theorem.

## MRP-6E Amendment (2026-09-09): definitions normalized, theory expanded, new statements

Executed by the paper-closeout worker on blue-demon at the user's request;
no experiment launched.  Canonical TeX changes:

- Appendix A rewritten as "Implementation-Level Definitions for the Executed
  Model": group-local, 0-indexed, `H`/`H_g`/`d_a`/`d_{phi,g}`/`D_g`
  notation matching Section 3.3 and Appendix B; soft-trimmed pooling, set
  block with geometry/content/signature biases, candidate-gather vs dense
  score modes, `anchor_span` readout, and the logged diagnostics including
  the effective-range definition that matches
  `set_only_lm.py::_update_effective_range_probe`.  Removed: the
  `direct`/`empty_only`/`none` residual policies, the noncausal membership
  fiber, the landmark/sparse/Nystrom family equations, the gradient-flow
  ratios, and the duplicated `prop:legacy-*` fiber propositions (archived at
  `docs/archive/deprecated_paper_content/appendix_model_objects_legacy_20260909.tex`).
  No label of the old appendix was referenced from outside it.
- Appendix B rewritten didactically (reading guide, plain-language
  statement before each result, complete proofs).  Every existing theorem,
  lemma, proposition, corollary, definition, and remark keeps its label and
  its mathematical content; proofs of causal closure, entropy monotonicity,
  direct-sum capacity, the score coefficients, and the recovery boundary
  were expanded from sketches to full arguments.
- New statements (labels): `lem:center-distances` (Tier A),
  `prop:two-candidate-identities` (Tier A, pointwise identities plus
  aggregate range/top-1/entropy relations), `cor:dense-router-bandwidth-invariance`
  (Tier A), `prop:refined-memory-law` (Tier A count with the executed tensor
  inventory: softmax output, dropout output/mask `[B,H_g,M_g,M_g]` per block;
  geometry bias and signature mask `[M_g,M_g]` and content bias
  `[H_g,M_g,M_g]` shared across blocks, verified in
  `src/set_attention/backends/dense_exact.py` and `src/set_attention/core.py`),
  `prop:matrix-regularities` (Tier C, six measured items with their numbers),
  `rem:ar-decomposition` (Tier A identity), and `tab:vram-quadratic-law`
  (three-parameter fits; values hand-computed from `cells.tsv`, to be
  reproduced by the T7 generator).  `rem:what-is-proven` updated.
  Limitations gained the measured account of the LCA validation
  oscillation (class-bias swings on hard data stretches; not derived).
- Main text: one paragraph after each of the four Section 3.4 theorems
  stating the result in words and pointing to the appendix; one sentence in
  4.5 citing the quadratic-coefficient table; three sentences in 4.6 on the
  two-candidate identities and the inferred newest-atom masses; the 4.11
  oscillation clause replaced by the measured account.

Validation: `python3 tests/theory/test_mrp6e_observable_laws.py` -> 11/11
PASS (fiber counts and interval formula by enumeration, center distances,
pointwise identities, aggregate inequalities on random populations and on
all 53 `cells.tsv` rows, leading set-score coefficients, refined-law
correction size/ordering and bank-existence asymmetry, quadratic-coefficient
fit within 0.02 of `1-3p/4` on the registered matrix).  Full build via
`scripts/compile_paper_bundle.sh` (texlive docker): 61 pages, 0 undefined
citations/references, 0 overfull boxes, 0 TeX errors.  Pages 12, 46, 48, 51
inspected visually.

Ledger additions:

| Label or result | Tier | Code object | Assumptions | Status | Empirical dependency | Reviewer-facing claim |
|---|---|---|---|---|---|---|
| `lem:center-distances` | A | `banks.py` endpoints/centers | active `(2,1)`/`(4,2)` banks, interior `t` | New | none | fine distances 1/2, 3/2; coarse 3/2, 7/2 or 5/2, 9/2 by parity |
| `prop:two-candidate-identities` | A | router probs; effective-range probe | local fiber, two candidates, equal parity counts for the aggregate coarse relation | New | none (consistency check on logs) | the three diagnostics are functions of one mass per head; logged aggregates obey range identity and two Jensen inequalities |
| `cor:dense-router-bandwidth-invariance` | A | dense score mode | count before masking | New | none | top-k after dense scoring cannot reduce router score memory |
| `prop:refined-memory-law` | A (count) | `DenseExactBackend`, `core.apply_score_biases` | tensor inventory as executed | New | quadratic-fit comparison is Tier C | quadratic coefficient ratio `1-3p/4` plus an `O(1/(KB))` shared-tensor correction; bank-existence step asymmetry |
| `prop:matrix-regularities` | C | corrected matrix `cells.tsv`, `pairwise.tsv` | five-seed means | New | registered matrix | six measured regularities; co-occurrence only, no causal claim |
| `rem:ar-decomposition` | A | count-weighted NLL partition | none | New | MRP-2 aggregates | all-target difference is the weighted sum of subset differences |
