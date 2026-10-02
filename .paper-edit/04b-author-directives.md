# 04b — Author directives after the phase 0–3 checkpoint (2026-09-14)

**Status of `04-approved-edit-manifest.md`: NOT approved as written.** Its claim-level
protections (§B–§D keep-lists, global invariants i–vi) remain in force. Its §A structure,
§E float list, §F variants R-1…R-4, §G gap policy, and §H decisions are superseded or
answered below. No manuscript prose may be rewritten until the revised plan described in
§9 has been reviewed and explicitly approved by the author.

Companion files: `04c-register-inventory-auto.md` (automated detection list with source
line numbers) and `04d-reply-to-orchestrator.md` (author message).

---

## 0. Hard constraint: no page overage at submission

The paper uses `neurips_2025.sty`. The submission is limited to 9 content pages (references,
appendix, and checklist excluded); an over-length submission is desk-rejected. The camera-ready
allows one additional page only after acceptance. Therefore:

- Option "accept ≈10.5–11.9 pages pending compile" (04 §H.6) is **rejected**.
- Hard target 9.0 pages, safety target 8.7 pages, measured by `scripts/compile_and_count_main.py`.
- Floats or detail moved to the appendix now may return in the camera-ready. Nothing
  may be added at camera-ready that changes claims.

## 1. Numeric decisions resolved by artifact verification

These were escalated as author decisions but are answered by files already in the repository.

| ID | Finding | Directive |
|---|---|---|
| N-F1 | **Not a contradiction.** 24910.2 MiB is the 30-update admission run. 24915.9 MiB (≈24916) is the Stage-B training run (`audit/LCA_followup_20260730.md:81–84`). The ledger missed this file, and 03 §6.1 ("no distinct experimental object") inherits that gap. | Main text uses **24916** (the `tab:lca-frontier` value) only. Drop the admission-run parenthetical. −26.2% is unchanged for either value. |
| N-F2 | **Two distinct objects.** 0.9412 is the best value of the seed-0 dropout-free probe at L=2048. 0.9358±0.0067 is the three-seed confirmation, whose per-seed bests range 0.928–0.941 (`audit/LCA_calibration_20260718.md:779–843`). The 0.880 with-dropout value is also seed 0. | Main text uses **0.936±0.007** only, and states that the 0.880 with-dropout comparison value is a single-seed control. The single-seed probe moves to the appendix with the oscillation diagnostics (§8 S-2). |
| D-9 | **The anchor exists** in `out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708/cells.tsv` (`early_freq`, `early_rare`, `late_freq`, `late_rare`). Verified over all rows and islands: rare/frequent loss ratio ≥2.64; early−late difference ≤0.075 (frequent) and ≤0.269 (rare); b25 < b0 in the frequent bucket at 10/10 islands in both halves; the rare-bucket sign is mixed (b25 is worse than token and b0 at L1024 and L3584). These are cell means with no bucket-level intervals. | Keep the control. Anchor it with one sentence carrying these numbers, or with a script-generated appendix table from `cells.tsv` (no hand typing). Wording stays descriptive: "does not appear to be driven by rare-token or late-context positions". |
| N-F4 (new) | **CI convention mismatch.** `tab:route-removal-nats` states 1.96·sd/√n. `fig:sd-mechanism-allocation` (`scripts/build_mrp1_paper_assets.py`, `collect_route_series`) uses t₀.₉₇₅,₄ = 2.776·sd/√n. Both are labeled "95%". | Author decision FD-6 (recommended: regenerate the table with t-intervals, consistent with the other "95% t-interval" figures; then re-verify the "several coarse-removal intervals contain zero" statement). |
| M-2 provenance | **Not blocked.** The numbers in `tab:mrp2-ar-hits-global-bridge` are in `audit/MRP_2_natural_ar_hits.md` (present on blue-demon and lizmark), which `scripts/build_mrp1_extra_tables.py` already parses (`parse_mrp2_ar_table`, bridge header). | Either generate this table with that script, or name the audit file in the App C.1 provenance sentence. |
| Diagram sources | `docs/set_dictionary_architecture_figure.tikz.tex` and `docs/benchmark_task_diagrams.tikz.tex` (built by `scripts/build_benchmark_task_diagrams.sh`) are editable sources. | Use them for F1 (§5). |

## 2. AD-1: Conference structure (replaces 04 §A)

The source skeleton mirrors the project's editing and experiment-control history, not a
NeurIPS paper. Examples: "Claim Boundary and Next Mechanism Tests", "Updated Claim Boundary",
"Background and Evaluation Tasks (Condensed)", "From Perplexity to Global Aggregation",
"All-Fine Control Is Not the Optimum", and a three-subsection Future Work section.

Target skeleton (Kimi may reorder with justification):

1. **Abstract.** One paragraph, ≤200 words (source: 336).
2. **1 Introduction.** Problem, idea, main findings in plain language, and a 3–4 item
   contributions list. It references F1.
3. **2 Related Work.** ≤0.45 page. The differentiation is stated once. Placement before
   §3 or before §6 is Kimi's choice by flow and cost.
4. **3 Multiresolution Set-Dictionary Attention.** Model definition and F1. Use
   `\paragraph{}` run-in headings, not subsections.
5. **4 Structural Properties.** Four results, each with a one-sentence interpretation;
   proofs in the appendix. It may merge into §3 as its final part if cheaper.
6. **5 Experiments.**
   - 5.1 Setup: tasks, protocol, metrics, row and island naming, statistical conventions,
     and what was fixed in advance.
   - 5.2 Quality–memory frontier on WikiText-2: matrix, all-fine comparison, blur sweep,
     feasibility boundary, and quadratic-coefficient fit.
   - 5.3 What the fine and coarse groups learn: routing diagnostics, route removal, and
     the rarity/position control.
   - 5.4 Associative-recall probes: MQAR, natural AR under the local recipe, and the
     global bridge.
   - 5.5 Long-context aggregation and task-dependent routing: LCA frontier, calibration
     register, and the WikiText-2 reverse bridge.
7. **6 Discussion and Limitations.** Consolidated scope statements (see AD-2 R3) and
   future directions in 2–4 sentences. There is no Future Work section.
8. **7 Conclusion.** A short paragraph. It may merge into §6 ("Discussion and
   Conclusion") under page pressure.

Rules:
- Create no subsection shorter than about one third of a page.
- Create no heading whose only function is claim control.
- When merging labels, update every `\ref` site. Re-verify that `neurips_checklist.tex`
  references survive; its Limitations answer must point to §6.

**Page budget.** This is a design allocation; the compiler decides. Title block and
abstract 0.6 · Intro 0.9 · Related 0.45 · Model incl. F1 1.4 · Theory 0.8 · Setup 0.45 ·
WikiText-2 incl. F2 matrix figure 1.5 · Groups 0.5 · Recall 0.5 · LCA incl. table 1.3 ·
Discussion/Conclusion 0.55 → **8.95 pages, which is over the 8.7 safety target.**
Kimi must propose cuts of about 0.3 pages inside this budget (candidates: Theory
interpretations, Related Work, the Setup/Model overlap).

## 3. AD-2: Reader register (new pass over all main-text prose)

The abstract, introduction, and much of the Results were written for the researcher or for
a context-loaded LLM, not for conference readers. Every hit in `04c` must receive a class
and an action. The categories are patterns; the listed lines are examples, not the scope.

- **R1 — Development and process narration.** Project state and chronology presented as
  scientific content.
  - Examples: "has now been run" (L891), "are also complete" (L893), "At that stage there
    was therefore no evidence" (L1096–1100), the endpoint-only → overfitting → "proved to
    be wrong" chronology (L1175–1188), "changes the picture again" (L1240), "final
    corrected matrix" (L618), "active branch/model" (12×), "archived provenance", "smoke
    rows", "strict endpoint scanner", "admission run", GPU hosts and host variance,
    "bitwise", "launcher timestamps", "MRP-5", "P3 oracle", "F8.5" in a caption.
  - Action: write in finished-study voice (what was done, what was found). Move
    reproducibility and provenance detail to the existing appendix sections (Compute,
    Experiment Record). Remove internal IDs.
  - "Registered" (33×): define once in §5.1 what was fixed before the runs (grid, MQAR
    gate, AR mechanism gate) as "prespecified", then stop using it as a recurring
    adjective. Host-variance caveats that affect a reported spread stay as one clause or
    a footnote.
- **R2 — Orientation negations.** Statements that kept a development agent on track.
  - Examples: L126–128 "The question is not whether … In the branch studied here it does
    not"; L300–301 "Candidate-fiber choice is a routing-recipe control, not a change to the
    modules…"; L356–357; L392–393; L219–220; L1107–1109; the hypothetical "If b0 were … If
    b100 were … neither" (L747–753).
  - Action: DELETE when the positive definition already carries the meaning; otherwise
    REPHRASE-POSITIVE.
- **R3 — Scope statements that bound claims** (genuine nonclaims, NC-xx; guardrails 2, 3,
  11, 14, 21–27).
  - Action: state them positively at the point of use. Examples: "b0, the all-fine set
    model"; "a feasibility result: at this island token, b0, and b25 exceed the memory
    limit while b50 trains".
  - Consolidate the residual nonclaims once in §6 Limitations.
  - Keep a literal negation only where it is the clearest guard against a likely misreading,
    and state it once (e.g., "exact dense set attention remains quadratic in the number of
    atoms").
  - **Contract amendment:** guardrails 3, 14, 28, and 30 are satisfied by semantically
    equivalent positive statements plus the Limitations paragraph. Auditors check meaning
    and strength, not negative wording.
- **R4 — Meta or defensive commentary** addressed to a reviewer or the author.
  - Examples: "informative rather than embarrassing" (L739), "keep the claim honest"
    (L698), "This distinction matters for reviewer interpretation" (L747), "The honest
    summary is" (L1254), "more specific and more interesting claim" (L704), the
    figure-roles paragraph (L710–721, already D-3).
  - Action: delete, or replace with the finding itself.
- **R5 — Code identifiers in prose.**
  - Examples: `SetOnlyLM`, `output_residual_mode=anchor_span`,
    `model.token_mlp.enabled=false`, `set_output_proj`, `router_topk=16`,
    `router.score_mode=candidate_gather`, `endpoint_window`, `all_past`.
  - Action: the main text uses glossary names (local/global candidate fiber, gathered/dense
    scoring, top-k). Code literals live in the appendix code-correspondence section.
  - The readout name is vocabulary decision V-1 (§7).
- **R6 — Abstract and introduction density.**
  - The abstract (336 words) carries (w,s) tuples, row keys b25/b50/b75, island tuples,
    "global-candidate-fiber routing recipe", AR/non-AR subset NLL detail, and a theory
    inventory.
  - Action: ≤200 words, no row keys, no island tuples, no code literals, and only the few
    numbers that carry the headline.
  - The introduction (475 words) uses L2048/B4, b0/b100, stride, `anchor_span`, candidate
    fiber, and "censored" before they are defined. Action: plain language plus a
    contributions list.
- **R7 — Term or key used before its definition.**
  - First uses in the source: (w,s) L87; b25 L95; "censored" L100; "best-of-trajectory"
    L105; "island" L150 (never defined in the main text — only in the appendix glossary,
    L3866); "candidate fiber" L159 (defined L247); "prefix supervision" L1115 (defined only
    in the appendix glossary).
  - Action: define every term, key, and code-derived name at first main-text use or in
    §3/§5.1. The vocabulary contract table sits in the appendix, so the main text must
    carry compact inline definitions of every term it uses. Do not move the whole table.

## 4. AD-3: Notation discipline

Rules:
- Every symbol is defined before use.
- Each symbol has one meaning.
- Name subscripts use `\mathrm{}`.
- A quantity used only once gets words, not a symbol.
- Renames must be mathematically identical. If a theorem statement is touched, either
  mirror the rename in the appendix proofs or add one mapping sentence.

Collisions and ad-hoc objects verified in the active main text:

| Symbol | Conflicting uses |
|---|---|
| `w` | window width `w_g` (eq. main-bank) vs AR target share "w=0.076" (L981) |
| `p` | coarse-head fraction (Theorem 3, L551) vs next-token probability `p(x_{t+1}\mid x_{\le t})` (L442). The same quantity is also called "blur fraction `H_c/H`" (L466) and percent `q` in b`q` (L252) |
| `h` | token state `h_t^{(0)}`; set-attention head index `(h,g)` (L379); binary entropy `h(\bar P_{new})` (L839, undefined); `H` = number of heads |
| `G` | marginal gains `G(n)` (Theorem 4) vs group set `\mathcal G` |
| `C` | candidate count `C` (L1809) vs candidate fiber `\mathcal C_t^g` |
| `T` / `L` | `[B,H,T,M]` (L1167) and glossary `[B,H_g,T,M_g]` vs `[B,H,L,M]` (L1806); `T` undefined in the main text |
| `r` | routed vector `r_t` vs trimming gate `r^{\mathrm{trim},g}_{j,m}` (L368) |
| ad hoc | `\bar P_{\mathrm{new}}` (L837), `\Delta_{\mathrm{all}}` (L981), `\Delta\mathrm{NLL}_{remove}` / `\Delta\mathrm{PPL}_{remove}` (L846, italic text subscripts), `\mathrm{GiB}_{token}-\mathrm{GiB}_{set}` (appendix caption) |

Kimi deliverable: a main-text notation table (symbol → meaning → defining line → uses)
plus rename proposals.

## 5. AD-4: Float policy (replaces 04 §E and variants R-1…R-4)

Main-text floats have two purposes only:
- **(a) Modeling.** Show how token attention and the set-dictionary variants process a
  sequence — fine/coarse banks, local vs global candidate fiber, and which task uses
  which recipe — introduced progressively with the narrative.
- **(b) Evidence.** The minimal numeric support for the headline claims.

Proposed main-text set:
- **F1 (new; needs approval FD-3).** One low-height `\textwidth` figure that replaces
  `fig:set-dictionary-architecture` and `fig:benchmark-lm-paths` in the main text.
  - Panel (a): token attention vs the set dictionary on the same token sequence,
    notation-free (tokens → atoms at two resolutions → contextualized atoms → routed back →
    next-token prediction).
  - Panel (b): local vs global candidate fiber for one query token.
  - Optional panel (c): what each task supervises or evaluates (next token; repeated-bigram
    target; count bucket).
  - It may use only symbols already defined where it is first referenced. The detailed
    architecture figure and the four task diagrams move to the appendix unchanged.
  - Derive F1 from the `docs/*.tikz.tex` sources. Sol reviews its faithfulness to the
    equations and code separately.
- **Computation-chain display** (L303–313): out of the main text (already D-2). Any trace
  of it appears only after its symbols are defined, or as worded stage labels in F1.
- **F2 (redesigned WikiText-2 matrix figure; replaces both `tab:sd-grid-final-matrix` and
  `fig:sd-blur-path-frontier` in the main text; author decision FD-2):**
  - **Basis:** the redesign of the appendix `fig:sd-operating-regime-map`
    (`write_operating_regime_map`). Every cell is relative to the matched token row of the
    same island, so **there is no token group**.
  - **Layout:**
    - Rows are context lengths L ∈ {512, 1024, 2048, 3584, 4096}.
    - Columns are grouped by blur allocation b0, b25, b50, b75, b100.
    - Each group is a pair of adjacent cells: **B3 left, B4 right**. Batch is never a
      separate row.
  - **Content:** two aligned panels with the identical grid:
    - (a) ΔPPL = PPL(set) − PPL(token), dimensionless;
    - (b) ΔGiB = peak GiB(set) − peak GiB(token), PyTorch maximum allocated training memory.
    - **Both panels use the same set-minus-token sign convention, so negative = favorable to
      the set row in both.** The current appendix map mixes conventions (ΔPPL set−token vs
      "GiB saved" token−set); F2 must not.
    - Each cell prints its five-seed mean difference.
  - **Color:** a diverging scale centered at 0 with the same favorable/unfavorable color
    roles in both panels.
    - **Within each panel, B3 and B4 share one scale.**
    - Use discrete bins symmetric around 0 near zero and saturated at the extremes, so that
      b100 (up to +508 PPL) does not wash out the −104…+46 range where the interior rows
      differ. The bin edges are stated in the legend.
  - **L=4096/B4** has no token control (token exceeds memory), so Δ is undefined there.
    - That row shows b50, b75, b100 absolute PPL and GiB in neutral gray, with an
      in-figure note.
    - b0 and b25 are marked as exceeding memory.
    - No cell is imputed or colored as a difference.
  - **B16** (L=512/B16) leaves the main figure. Its row goes to the appendix table, and
    the main text keeps one sentence on its main differences (token is the best-quality
    row and lies on the Pareto front there; b25 is still the best set row).
  - **Units and legend:**
    - Units appear once, in the panel titles or colorbar labels, and are repeated in the
      caption.
    - Colorbars and legends are placed so they add no asymmetric whitespace, e.g. a thin
      full-width horizontal colorbar under each panel, or panels stacked with a shared
      right-side colorbar column of equal height.
    - Reduce font size as needed; ≥6 pt when printed at the final width.
  - **Uncertainty:** the cells carry means only. The full numeric register with ±/CIs moves
    to the appendix (`tab:sd-grid-final-matrix`). The main text keeps the N-F3 statistical
    wording (paired b25-vs-token difference favors b25 on four of ten islands, token on
    one, the rest overlap zero) and at least one exact PPL/VRAM pair with uncertainty.
    Sol must check that guardrail 30 is still satisfied.
  - **Units in the main text** must match the figure (GiB). Unit conversions from the MiB
    values in the prose must be exact and are checked by the auditor.
  - **Generation:** add a new function in `scripts/build_mrp1_paper_assets.py` (TikZ, same
    style family as the existing figures) that reads `cells.tsv`. No hand-typed values.
    Compile with `texlive/texlive:latest`. The figure is produced only after the revised
    plan is approved; Phase 2b specifies it and Phase 3b reviews the specification.
- **Keep:** `tab:lca-frontier`.
- **Move:**
  - `tab:sd-grid-final-matrix` (numeric register, to the appendix; see F2)
  - `fig:sd-blur-path-frontier` (FD-2; superseded by F2)
  - `fig:lca-l4096-trajectories` (FD-1; reverses Sol R-3)
  - `tab:mrp2-ar-hits`, with its numbers carried in prose under the R-4 conditions of 04 §F
  - `tab:mrp2-ar-hits-global-bridge` (M-2)
  - `fig:lca-blur-frontier` (M-3)
  - `fig:lca-topk-bandwidth` (M-4)
- **Main text never narrates the axes or encodings of appendix figures** (e.g., L803–812,
  L862–876). It cites them for the finding only.

**Figure repair applied on 2026-09-14 (appendix figure `fig:sd-mechanism-allocation`,
bottom panels):**
- **Log y-axis rejected.** Coarse-removal means for b25 are negative (−0.09, −0.04) with
  intervals crossing zero. On the fine panel, log would compress the b0 range where islands
  differ most.
- **The overlap hid real differences.** Island pairs with non-overlapping intervals (table
  convention): coarse b25 25/36, b50 30/45, b75 32/45, b100 38/45; fine b0 27/36, b50
  21/45, b75 15/45. At fine b25 only 1/36 pairs separate, so there is no difference there.
- **Applied changes:** tight data-driven y-range, integer gridlines, a horizontal offset of
  islands within each coarse-head level in order of increasing L, and lighter connectors.
  - Top panels are unchanged.
  - Generator: `scripts/build_mrp1_paper_assets.py` (`write_mechanism_allocation`; only this
    figure regenerated, not `main()`). The PDF was recompiled with `texlive/texlive:latest`.
  - Originals are kept in `.paper-edit/fig_backup/`.
- **Required caption addition:** "Within each coarse-head level, islands are offset
  horizontally in order of increasing L."
- The visible systematic trend (fine removal at b0 grows with L; coarse removal grows with
  L) is **not** in the manuscript. Describing it would be a new observation (FD-5).

## 6. Scope moves adopted now (replace the deferred Phase-8 list)

- **S-1 Recall probes → about 0.5 page (§5.4).**
  - MQAR: 18 rows near chance including token; b25 0.000247 vs prespecified gate 0.90;
    one context length.
  - Local AR: token has the lowest AR NLL on every seed; b25's all-target gain decomposes
    exactly (−0.0155 = +0.0104 − 0.0259, AR share 7.6%); both gate DiD intervals; fine vs
    coarse ablation.
  - Global bridge: paired AR differences +0.146 to +0.233 with intervals excluding zero;
    the three DiDs; the complete routing recipe as the causal object.
  - Tables and gate formulas go to the appendix.
- **S-2 LCA oscillation-origin controls → appendix.**
  - Moves: class-boundary swings, loss correlations, cosine-LR control, seed-swap,
    single-seed dropout probe, second-epoch order sensitivity.
  - The main text keeps:
    - one sentence on why best-of-trajectory is reported next to the endpoint;
    - the with-dropout frontier numbers;
    - the dropout-free L=4096 result: endpoint parity, variance, token best-of-trajectory,
      −13.7%, and the −38.5% / −28.1% decomposition as one clause;
    - the ~7× wall-clock slowdown, moved into Limitations.
- **S-3 Future Work removed as a section.**
  - About 2–4 sentences go into §6: memory-efficient routing (chunked or fused scoring
    keeps the equations and the quadratic class); the aggregation-operator test (sum vs
    normalized average, with the oracle 0.985 stated once); a fixed-peak-VRAM comparison.
  - The unrun transfer protocol leaves the main text; appendix or deletion is decision FD-7.
  - The 0.68 / 0.44 / 0.54 accounting triple becomes one clause pointing to
    `tab:lca-quadratic-share`.
- **S-4 Reverse bridge** as a compact numeric register (about 8–10 lines) with every
  number group required by Sol 4.18 and complete-recipe causality only.
- **S-5 LCA calibration register** (04 §D.12 item ii) as one compact sentence.

## 7. Pending author decisions (the orchestrator must not assume them)

| ID | Decision | Author's current choice |
|---|---|---|
| FD-1 | Move `fig:lca-l4096-trajectories` to the appendix (reverses Sol R-3) | **Approved: move.** `tab:lca-frontier` keeps endpoint and best-of-trajectory. |
| FD-2 | Main-text WikiText-2 evidence | **F2 redesigned matrix figure** (§5) in the main text; `tab:sd-grid-final-matrix` and `fig:sd-blur-path-frontier` to the appendix; B16 to the appendix plus one main-text sentence. |
| FD-3 | Create F1 (new material outside compression-only scope) | **Approved.** Derived from `docs/*.tikz.tex`, with a separate Sol faithfulness review. |
| FD-4 | Guardrail amendment in AD-2 R3 (positive restatement + consolidated Limitations) | **Approved.** |
| FD-5 | Mention the L-ordered route-removal trend | **Rejected.** No new observations. |
| FD-6 | Regenerate `tab:route-removal-nats` with t-intervals | **Approved.** Re-verify the "intervals containing zero" statement. |
| FD-7 | Unrun transfer protocol | **Removed from the main text;** one appendix paragraph. |
| V-1 | Prose name for the `anchor_span` readout | **"anchor–span readout"**, defined once in §3 and added to the glossary; code literal only in the appendix. |
| FIG | Mechanism-allocation figure repair | **Keep,** with the required caption sentence. |

All other 04 manifest items not superseded by this file are accepted by the author.

## 8. Unchanged from 04

- Global invariants i–vi (vocabulary, N-F3 frontier wording, censored = missing, no strength
  change, no citation or bib changes, `\iffalse` blocks inactive).
- All §B DELETEs.
- §C MOVEs M-1…M-8 with their retained-evidence conditions. Under AD-2 R3, "retained"
  means semantically retained, not verbatim negative phrasing.
- §D keep-lists, including the Sol amendments.

## 9. Next phases (no prose rewriting)

1. **Phase 2b — `semantic-architect`, `k3-max`.**
   - Reads: the source, 01, 02, 03, 04, 04b, 04c, 04d.
   - Writes `.paper-edit/02b-revised-map.md` containing:
     1. the AD-1 skeleton with a page budget at or under 8.7;
     2. a paragraph-level map from every source unit to its new location, with actions
        KEEP / MERGE / MOVE / DELETE / CONDENSE / REGISTER-REWRITE;
     3. an R1–R7 class and action for every `04c` hit;
     4. the AD-3 notation table and renames;
     5. the float plan, including a panel-by-panel F1 specification and which symbols it
        may use;
     6. claim coverage: every C/NC id → new location → form (positive in place /
        Limitations / appendix plus main-text anchor);
     7. savings against the budget.
2. **Phase 3b — `scientific-reviewer`, `sol-max`.**
   - Writes `.paper-edit/03b-sol-review-revised-map.md`.
   - Criteria: Phase 3 criteria, plus register rewrites must not change claim strength,
     positive restatements must be equivalent to the nonclaims they replace, renames must
     be mathematically identical, and F1 must be faithful to the equations and code.
3. **Orchestrator.** Writes `.paper-edit/04e-approved-manifest-v2.md` and **stops for
   author approval.**
