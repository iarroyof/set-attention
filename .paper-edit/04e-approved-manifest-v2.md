# 04e — Approved Manifest v2 (AWAITING AUTHOR APPROVAL — not executable yet)

Date: 2026-09-15. Orchestrator integration of Kimi's revised map (`.paper-edit/02b-revised-map.md`)
through Sol's Phase-3b review (`.paper-edit/03b-sol-review-revised-map.md`, verdict
**APPROVE-WITH-CONDITIONS**: 22 APPROVE / 31 APPROVE-WITH-CONDITIONS / 5 REJECT over 58
determinations), under author directives `04b`/`04d` (authoritative) and the surviving parts of `04`.

**STATUS: this manifest awaits explicit author approval. No prose, figure, table, script, or
checklist change is authorized by this document. F1/F2 are specifications only; their production
is gated on approval of this manifest and a post-generation Sol faithfulness/visual audit.**

Authority order: `04d` > `04b` > this manifest (02b as amended by 03b) > residues of `04`
(global invariants i–vi; DELETEs D-1…D-4; MOVEs M-1…M-8 conditions; §D keep-lists with Sol's
Phase-3 amendments). Frozen source SHA-256
`93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`; the three `\iffalse` blocks
(1398–1766, 3398–3555, 3704–3761) stay untouched and inactive.

---

## A. What is approved (02b as conditioned by 03b)

### A.1 Structure and budget

- AD-1 skeleton (Abstract ≤200 words · 1 Introduction with 3–4 contributions · 2 Related Work ·
  3 Multiresolution Set-Dictionary Attention with `\paragraph` run-ins + F1 · 4 Structural
  Properties · 5 Experiments (5.1 Setup / 5.2 WikiText-2 frontier with F2 / 5.3 groups / 5.4
  recall probes ≈0.5 / 5.5 LCA with `tab:lca-frontier`) · 6 Discussion and Limitations ·
  7 Conclusion mergeable into §6). No claim-boundary sections; no Future Work section; no
  subsection shorter than ~1/3 page.
- Design allocation **8.60 ≤ 8.7** (0.60+0.90+0.35+1.35+0.65+0.40+1.50+0.50+0.50+1.30+0.55),
  approved as arithmetic (03b §2). Conditions: §3/§4/§6 allocations are at the edge — no theorem
  assumption, equation, kernel caveat, or named-tensor qualification may be dropped to fit §4; §6
  must not become an unparseable semicolon register nor silently omit NC items; readability is
  checked after compilation. **Compile is the arbiter; overage protocol steps 1–5 apply in order
  (03b §2 conditions: step 2 keeps full C-17/C-20 differentiation; step 3 keeps the two-candidate
  premise and 53/53 check intelligible; step 5 does not conflate additive-routing with fixed-VRAM);
  if still above 9.0 → stop and report to the author. No further deletion before a compile.**

### A.2 Deletions (approved)

D-1 (Intro organization ¶, 170–175) · D-2 (§3.2 roadmap display, 303–313; stage labels may appear
only as worded labels in F1) · D-3 (figure-roles meta-¶, 710–721) · D-4 (duplicate
sum-vs-normalized-average sentences, 1829–1836 + 1876–1883; unique copy = the C-83 sentence in §6
with oracle 0.985 stated once, no internal ID) · duplicate C-51 ¶ (789–797) · figure-axis
narrations (803–812, 862–876, 1355–1358) · reviewer hypotheticals (747–753) · meta openers per
02b §3 (M-category list) · claim-boundary/Future-Work headings (with §B.4's label repair).

### A.3 Moves (approved, with their retained-evidence conditions)

M-1 `fig:benchmark-lm-paths` → App E.1 (+ heading/intro repair at 3785–3788) ·
`fig:set-dictionary-architecture` → App A (zero refs) · `fig:sd-blur-path-frontier` → App E ·
`tab:sd-grid-final-matrix` → App C.1 (full ±/CI register; provenance repair §A.6) ·
`tab:mrp2-ar-hits` → App C.1 (four AR means + gate intervals + exact decomposition + proxy caveat
carried in §5.4 prose) · `tab:mrp2-ar-hits-global-bridge` → App C.1 (paired differences + DiDs in
prose; provenance repair) · `fig:lca-l4096-trajectories` → App E (**FD-1**, with the strengthened
H7 sentence §B.5) · `fig:lca-blur-frontier` / `fig:lca-topk-bandwidth` → App E (M-3/M-4
conditions) · MRP-5 transfer protocol → one appendix paragraph (FD-7; §6 keeps the
one-tokenizer/one-budget scope clause) · S-2 oscillation-origin controls (class-boundary swings,
loss correlations, cosine-LR, seed-swap, single-seed dropout probe 0.880→0.941 with seed-0 scope
per N-F2, second-epoch order) → appendix; the ~7× wall-clock (launcher qualifier) → §6
Limitations.

### A.4 Register rewrite rules (R1–R7, approved as conditioned)

- R1 finished-study voice; "registered" → "prespecified" defined once in §5.1 (grid, MQAR gate,
  AR mechanism gate, seeds, stopping rules), then dropped as a recurring adjective; host-variance
  caveats stay as one clause each; internal IDs removed from main text.
- R2 orientation negations: delete where the positive definition carries the meaning.
- R3 nonclaims → positive scope statements at point of use + one consolidated Limitations
  paragraph in §6 (FD-4). **03b correction (binding): the "single retained literal negation"
  formulation is removed.** Mandatory caveats remain at their points of use regardless: AR proxy
  caveat; no LCA/WikiText-2 pooling; internal-algorithm caveat; "consistent with" boundary;
  matched-quality-not-Pareto wording; with-dropout non-parity; additive-routing-not-a-predicted-
  repair; fiber/score-mode coupling caveat; and the one literal guard "exact dense set attention
  remains quadratic in the number of atoms" (§1).
- R4 meta/defensive commentary deleted or replaced by the finding itself.
- R5 code identifiers → glossary names in main text (local/global candidate fiber, gathered/dense
  scoring, routing bandwidth, anchor–span readout), each explicitly mapped in the appendix
  glossary/code correspondence; uncontracted synonyms remain banned.
- R6 abstract ≤200 words, plain-language findings, no row keys/island tuples/code literals;
  C-01/C-02/C-05/C-06/C-08 must remain recognizable (exact dense; constant-factor quadratic
  family; endpoint parity; token's higher best checkpoint; both-recipe AR null; task dependence).
- R7 every term defined before first main-text use (see §B.2/B.3 repairs).

### A.5 Notation (AD-3, approved renames with two mandated repairs in §B)

Approved as specified in 02b §4: AR share `w=0.076` → words · next-token probability →
`p_next` with the App A mapping sentence · set-attention head index `h` → `u` (App A mapping
sentence) · binary entropy → words · candidate count `C` → words · tensor shapes `T` → `L` ·
trimming gate symbol → words (formula stays in App A) · ad-hoc objects kept with first-use
definitions (`\bar P_new` as mean over **active token–head pairs**; `\Delta_all`;
`\Delta NLL_remove`/`\Delta PPL_remove` with `\mathrm{}` subscripts) · F2 legend writes
ΔPPL = PPL(set) − PPL(token) and ΔGiB = GiB(set) − GiB(token) in words.

### A.6 Float plan (approved as conditioned)

Main-text set = **F1 (new, spec §A.7) + F2 (new, spec §A.8) + `tab:lca-frontier` (KEEP)**.
Everything else moves per §A.3. Also:
- **FD-6 (local implementation only):** add a dedicated Student-t interval in the route-removal
  table writer (`t_{0.975,4}=2.776·sd/√n`, n=5); **do not touch the shared `mean_ci95` helper**;
  regenerate from raw per-seed values; update the caption; **report the exact post-regeneration
  zero-containing count** (current data suggest only b25 L1024/B4 and b25 L2048/B3 survive
  widening; if the count is two, write "some"/the exact count, not "several").
  `tab:paired-b25-token` stays on the 1.96 convention (FD-6 does not authorize changing it; the
  N-F3 register depends on it). §5.1's statistical-conventions sentence distinguishes: ± sample
  SD (primary tables); Student-t (routing figures + regenerated route-removal table); 1.96 normal
  paired intervals (`tab:paired-b25-token`); sequence-block bootstrap (AR analyses).
- **FIG:** the 2026-09-14 `fig:sd-mechanism-allocation` repair is kept; its caption gains exactly
  "Within each coarse-head level, islands are offset horizontally in order of increasing L."
  FD-5: the L-ordered route-removal trend is never mentioned.
- **App C.1 provenance repair:** the subsection grows to eleven tables; the provenance sentence
  must name heterogeneous sources — matrix from `cells.tsv` (via `build_mrp1_paper_assets.py`),
  AR tables supported by `audit/MRP_2_natural_ar_hits.md`; it must NOT claim all eleven are
  generated by `build_mrp1_extra_tables.py`.
- **Checklist:** `neurips_checklist.tex` Limitations justification (lines 25–27) re-pointed to
  §6, preserving its task-scope/quadratic-cost/censored-runs/host-effects/unsupported-mechanism
  references.

### A.7 F1 specification (approved with 03b §5 amendments)

One low-height `\textwidth` TikZ figure, derived from `docs/set_dictionary_architecture_figure.tikz.tex`
(lanes, anchor rail, fine/coarse styles) and `docs/benchmark_task_diagrams.tikz.tex` (page-1
amber/violet rails; loss nodes of pages 1/3/4). Notation-free (referenced from §1). Panel (a):
token attention reads the **causal prefix through position t** (not "strictly past tokens") vs the
set dictionary: two non-crossing resolution lanes, exact-dense within-bank contextualization,
group-local routing, probability-weighted readback, concatenation, and the thin rail carrying
**current-token + positional** state with no contextual token tower (must not resemble a
token-attention bypass). Panel (b): local fiber = **at most two recent endpoint atoms per
resolution group**; global = every sealed past atom eligible; eligibility ≠ surviving top-k or
receiving nonzero mass. Panel (c) (optional, height permitting): task cards that distinguish
**training supervision from post-hoc evaluation** (natural AR is an evaluation partition of
trained LM logits, not a separately supervised task). Caption: descriptive + the NC-29 clause
"'local' refers to token-to-atom readback; the set stacks are globally causal". Label
`fig:model-overview`. ≥6 pt at final width. **Post-generation Sol visual audit is required
(arrow topology and legibility cannot be verified from the spec).**

### A.8 F2 specification (approved with 03b §6 amendments)

As specified in 02b §5 (rows L∈{512,1024,2048,3584,4096}; column groups b0…b100 as B3-left/B4-right
pairs; no token column; two aligned panels ΔPPL and ΔGiB, **both set−token, negative favorable in
both**; five-seed mean printed per cell; one shared diverging binned scale per panel, symmetric
bins near 0, saturated extremes, bin edges in the legend; B16 → appendix + one main-text sentence;
units in panel titles/colorbars repeated in caption; no asymmetric whitespace; ≥6 pt; means only —
±/CI register lives in appendix `tab:sd-grid-final-matrix`; generated by a new function in
`scripts/build_mrp1_paper_assets.py` reading `cells.tsv`, no hand-typed values; produced only after
approval). Amendments: (i) the L4096/B4 row shows **absolute PPL only in panel (a) and absolute
GiB only in panel (b)**, in neutral gray, visibly outside the difference scale, with an in-figure
note naming the missing token control and the b0/b25 memory failures — never difference-colored,
never imputed; (ii) main text or caption names the **four larger headline configurations**
(L2048/B4, L3584/B3, L3584/B4, L4096/B3) rather than leaving readers to reconstruct them from 100
cells; (iii) ± denotes sample SD; (iv) the missing-comparator semantics stay explicit in prose;
(v) GiB conversions exact (18117→17.7, 18633→18.2, 41387→40.4, audited correct in 03b §6).
**Guardrail 30 adjudicated (03b §6): F2 + specified prose is sufficient for H1/H2 without the
appendix** under these conditions; the 4-of-10/1-of-10 N-F3 sentence remains mandatory.

---

## B. Blocking amendments (the five 03b REJECTs + strength defects, with their mandated repairs)

These must be folded into the editing spec before any execution. They are **conditions, not
executed changes**; nothing here has been applied to any file.

1. **Theorem-4 rename (03b §4, REJECT).** Kimi's Γ(n)=E(n−2)−E(n) is NOT a rename of
   G(n)=E(n−1)−E(n). Mandated repair: keep G(n)=E(n−1)−E(n) unchanged, **or** rename exactly
   Γ(n)=E(n−1)−E(n) mirrored in App B, with the empirical two-head-step difference
   E(n−2)−E(n) separately named. No theorem-statement alteration without re-proof.
2. **Notation completeness + definition order (03b §4, REJECT).** The 02b notation table is not
   exhaustive: retained displays still use D_set, D_g, d_a, d_{φ,g}, score variables/biases,
   router projections, \widehat\Pi_t, \Pi_t^g, etc. Editing spec must specify a definition site
   before first use for every retained symbol; **generic D, K, H must be defined before §3's
   equations use them** (their numerical values may stay in §5.1). p must remain unique with p_t
   present; the renamed `p_next` left-hand side must denote the full distribution when equated to
   softmax.
3. **S-5 calibration register (03b §8, REJECT).** 02b names the sentence but never specifies it.
   Mandated content (one compact register in §5.5): set rows 0.483–0.524 ≈ chance 0.5;
   all-past+dense top-k=16 → 0.498; full routing → 0.827; prefix supervision → 0.787 vs token
   0.903; combined 0.936 single-seed with the three-seed correction 0.8956±0.0407 vs token
   0.9443±0.0317 and top-k=16 0.8171±0.0114. Probes stay diagnostic, mostly single-seed, no
   universal causal decomposition.
4. **Label retirement (03b §7, REJECT).** `sec:results-claim-boundary` has an active appendix
   reference at source line 3902 in addition to 1314; 02b's "sole ref" claim was wrong. Repair:
   update line 3902 (or retain a compatible alias label); re-run a full `\ref` scan before
   retiring either claim-boundary label.
5. **R7/V-1 discipline (03b §3, REJECT).** "anchor–span readout" is reserved for its §3
   definition and later uses; Abstract/Introduction use ordinary description earlier; glossary
   gains the V-1 row mapping to the code literal.
6. **C-55 scope (strength defect).** "Coarse stream remains a minor predictive carrier through
   the mixed region" is too strong: at b75 coarse-removal often exceeds fine-removal. Repair:
   scope the low direct cost to b25 and retain the explicit rise toward b75/b100.
7. **C-79 variance comparators (strength defect).** Separate the ≈6-fold within-set reduction
   (±0.019 → ±0.003) from the ≈10-fold set-vs-token comparison (±0.0029 vs ±0.0315).
8. **D-9 precision (strength defect).** Exact maxima are 0.0753 and 0.2691 (not ≤0.075/≤0.269);
   use approximate wording or the rounded-up maxima; keep "cell means; no bucket-level
   intervals"; keep the mixed rare-bucket sign (b25 worse than token and b0 at L1024/L3584).
9. **C-64 gate definition (strength defect).** Main text must state the two-part gate verbally
   (lower paired AR NLL **and** favorable AR-minus-non-AR DiD both required); the formula itself
   may live in the appendix.
10. **C-81 vs C-79 (consistency).** §6 must not say the budget is generically "sufficient":
    trajectories were still rising at update 8000 and the budget is the binding constraint
    (source 1261–1263).

## C. Explicit exclusions (rejected items are NOT in the executable plan)

- No Γ(n)=E(n−2)−E(n) "rename" (item B.1) in its rejected form.
- No execution of the register pass under a "single literal negation" reading (item B.5/A.4-R3).
- No retirement of claim-boundary labels before the line-3902 repair + full ref scan (B.4).
- No S-5 sentence without its mandated numeric content (B.3).
- No weakening of evidence or dropping of qualifiers to fit the budget; no float production
  (F1/F2), no table regeneration (FD-6), no appendix edits before author approval.
- No reactivation of any `\iffalse` block; no citation-key or `.bib` changes.

## D. 2b/3b disagreements (14) and their resolution here

All 14 are resolved by adopting Sol's position (03b §9): (1) Theorem-4 rename — B.1; (2) notation
inventory incomplete — B.2; (3) V-1 order — B.5; (4) "single negation" false — A.4-R3;
(5) S-5 unspecified — B.3; (6) label ref at 3902 — B.4; (7) C-55 overstatement — B.6; (8) C-79
comparators — B.7; (9) D-9 rounding — B.8; (10) FD-6 zero-count presumption — A.6;
(11) F1 token path/anchor — A.7; (12) F1 panel (b)/(c) — A.7; (13) F2 boundary panels + four
named configurations — A.8; (14) 8.60 is allocation, not demonstrated fit — A.1 compile-first
rule. Kimi's accepted-as-author-resolved items (N-F1, N-F2, FD-1, FD-4, D-9 retention, M-2,
heading removal, no-overage policy) stand.

## E. Residual reviewer-facing risks (03b §11, abridged — full list in 03b)

F2 cells misread as significance tests; the two different "four islands" sets conflated; b50
feasibility misread as a measured win; b0 as token attention; local readback as a local set
stack; eligibility as full routing; reverse bridge as fiber isolation; calibration as factorial
causality; dropout-free endpoint parity as general parity; the tenfold/sixfold variance
confusion; moved trajectory evidence as post-hoc checkpoint selection; top-k null as universal;
AR targets as guaranteed retrieval; MQAR chance as incapacity; whole-group ablations as per-head
specialization; uncertainty conventions (t / 1.96 / bootstrap / SD) as interchangeable; memory
savings as speed savings (7× slowdown); score-tensor coefficient as total-VRAM or subquadratic
claim; one-tokenizer result as demonstrated transfer. Practical risk: 8.60 may be optimistic for
the retained mathematics — resolved by compilation, never by weakening evidence.

## F. Verification evidence (this run)

- sol-max binding: `model=gpt-5.6-sol`, `thinkingEffort=max` (agent-2 wire.jsonl, newest
  llm.request after the Phase-3b call). k3-max binding: `model=k3`, `thinkingEffort=max`
  (agent-1 wire.jsonl, Phase 2b).
- Source and working copy both SHA-256
  `93d353985b9ba4484c41b3a655eb8d21aa27e92b859376f0e19b89b894ae3155`; `cmp` byte-identical.
- No prose/figure/table/script/checklist file was modified or generated in this run.
- Pre-existing external git diffs unchanged and untouched (see `PHASE-3b-BLOCKED.md` inventory).

## G. Awaiting the author

Approval of this manifest authorizes Phase 4 (scientific-editor, sol-max) to execute §A with §B
folded in, followed by compile-and-measure (Phase 5), Kimi semantic audit (Phase 6), and the
standard loop. If any blocking amendment §B is rejected, the affected unit reverts to its source
form pending a new sub-plan.
