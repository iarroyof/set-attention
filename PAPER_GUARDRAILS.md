# Seed semantic guardrails for this manuscript

These are high-risk distinctions already visible in the current manuscript. They are
NOT exhaustive. Kimi K3 must derive a complete claim ledger from the actual source before
editing, and the source always overrides this seed if it changes.

These guardrails were written and cross-checked against this paper's own tables during
an earlier closeout pass (MRP-7); as of that pass they were verified accurate against the
manuscript, so treat them as a reliable starting seed rather than something to
re-derive from scratch — but still confirm each item against the live source_tex, since
the source is always authoritative if it has since changed.

Additional authoritative sources already present in `source_tex`, in preference order
over re-deriving terminology independently:
- Table 1 (Results Glossary and Comparison Rules) — the vocabulary contract for this
  paper. Every routing/architecture/task term Kimi's claim ledger uses should resolve to
  a row in this table; do not coin new synonyms for terms it already defines.
- The nine evidence tables added during the same closeout pass (covering routing
  diagnostics, operating-regime mapping, mechanism allocation, and the LCA/MQAR/natural-AR
  task-boundary results referenced in guardrails 18-25 below) are the primary numerical
  support for the corresponding claims; a MOVE of one of these tables to the appendix is
  only safe if the main text keeps enough of its content to interpret the headline claim
  without the appendix, per the scientific-reviewer's rejection criteria.

## Architecture and scaling

1. The active branch is a **causal exact-dense multiresolution set-dictionary**
   architecture.
2. Exact-dense set attention remains quadratic in the number of atoms. The paper does
   **not** claim a new subquadratic asymptotic class.
3. b0 is the all-fine set-mediated endpoint, **not token attention**.
4. b100 is the all-coarse set endpoint.
5. Interior blur allocations split routing heads across fine and coarse banks; blur is
   head allocation, not image filtering and not a statement that coarse atoms contain
   only low-frequency information.
6. The `anchor_span` residual is a thin token identity carrier; it must not be rewritten
   as a full contextual token-attention bypass.

## Routing terminology

7. **Candidate fiber**, **routing bandwidth**, and **score mode** are distinct:
   - candidate fiber controls which atoms are eligible to score;
   - routing bandwidth/top-k controls how many eligible atoms survive after scoring;
   - score mode controls score-tensor materialization / memory behavior.
8. The registered local recipe uses the endpoint-window candidate fiber and candidate
   gathering. For the executed fine/coarse banks, each group has at most two candidates,
   so configured top-k=16 is nonbinding.
9. The global recipe uses all-past reachability with dense scoring; routing bandwidth is
   stated separately. Opening the candidate fiber is not the same intervention as
   increasing top-k.
10. Local token-to-atom readback does not imply a local set stack. Recently sealed atoms
    may already contain information propagated causally through the set stack.

## WikiText-2 frontier

11. The positive result is a task- and island-dependent **mean quality-memory frontier**
    result, not universal dominance over token attention.
12. b25 is the best set row in most completed WikiText-2 islands and is a coherent
    interior operating point at larger tested islands, but short/batch islands can favor
    dense token attention.
13. Overlapping uncertainty intervals require cautious wording.
14. At L=4096/B4, token, b0, and b25 are censored under the registered exact-dense
    implementation while b50 is feasible. This is a **feasibility boundary result**, not
    a direct measured token-vs-b50 PPL victory.

## Mechanism diagnostics

15. Fine and coarse groups are separate routed streams and merge only after group routing.
16. Route-removal ablations measure dependence on an allocated group. They do not by
    themselves identify a dedicated retrieval circuit.
17. The main frontier must not be retroactively explained as coarse-head associative
    recall without direct evidence.

## Task boundaries

18. WikiText-2 language modeling, synthetic MQAR, natural repeated-bigram AR, and LCA
    supervise or evaluate different functions of history and are deliberately
    noninterchangeable.
19. MQAR is an exact key-value binding transport diagnostic.
20. Natural repeated-bigram AR is an evaluation slice of trained language-model
    checkpoints, not a separately trained task.
21. The registered MQAR result under the local routing recipe is null / below the
    prespecified success gate.
22. Natural repeated-bigram evaluation provides no demonstrated set-specific associative-
    recall advantage under the local recipe; the global-recipe bridge does not reverse
    the token advantage on AR targets.
23. LCA is a distributed long-context aggregation/counting diagnostic, not evidence of
    associative retrieval.
24. LCA deliberately changes routing and supervision controls. LCA rows must not be pooled
    or spoken of as if they were ordinary cells of the registered WikiText-2 matrix.
25. The initial local LCA calibration failing at chance and the repaired global recipe
    succeeding are evidence about reachability/supervision/routing controls, not a license
    to silently replace the registered local recipe everywhere.

## Claim boundaries

26. Positive LCA aggregation does not establish exact associative retrieval.
27. Null MQAR or repeated-bigram AR does not establish that the model cannot aggregate
    distributed evidence.
28. Negative results and explicit nonclaims are part of the scientific contribution and
    must survive compression where they bound headline claims.
29. Historical / deprecated branches are provenance unless the current manuscript
    explicitly promotes them to active evidence.
30. Main-text compression must preserve enough evidence that a reviewer can understand and
    evaluate the headline claims without relying on the appendix.
