# MRP-7: Final Paper Synthesis, Legacy Purge, And Closeout Plan

Status: ACTIVE; FINAL CLOSEOUT PENDING (executable plan registered 2026-09-08)

Owner: paper-closeout worker (any capable agent; Sonnet-5-class is sufficient
for every task except the T5 cut decision, which is the user's)

Updated: 2026-09-08 after a full manuscript, figure, theory, and bundle audit
on blue-demon (HEAD `54328cd`, clean 60-page build, 0 undefined
citations/references, 0 overfull boxes).

This file supersedes the 2026-06-30 "BLOCKED" registration. All hard
dependencies except MRP-5 are closed; MRP-5 is a separately approval-gated
follow-up and is *not* a closeout blocker (see main plan, program graph).

## Mission

Turn the current 60-page manuscript into a submission-ready paper whose every
active sentence describes the executed exact-dense multiresolution
`anchor_span` model, whose figures are clean, whose appendix is internally
consistent with the main text, and whose reproducibility bundle is versioned
and hashed. No experiment is launched by any task below. No GPU is touched.

## Read Order For The Executing Agent

1. `docs/set_dictionary_research_main_plan.md` (program authority)
2. `audit/phase_sd_status.md` (live state; nothing is running)
3. this file
4. `docs/agent_plans/mrp7a_legacy_paper_content_deprecation.md` (T1 is its
   last open item)
5. `docs/archive/deprecated_paper_content/README.md` (deprecation rule + index)
6. `audit/PAPER_theory_results_update_20260810.md` (evidence map for every
   figure/table; use it as the number source of truth, together with the
   audits it names)
7. `audit/MRP_6D_theory_integration.md` (proof ledger; theorem statements are
   frozen unless returned to MRP-6D review)
8. `memory/blue-demon-access.md` (host access; Lizmark is key-auth from here)
9. `out/final_paper_bundle/overleaf_ready/example_paper.tex`

Do not read `docs/archive/`, the SKA revision plans, or Phase-A trackers for
current claims.

## Audit Findings (2026-09-08) That Drive The Tasks

### F1. Main-text length (strategic; user decision)

Content pages before References: **34** (Conclusion ends p.29, Future Work
p.30–34, References p.35, appendices p.36–53, checklist p.54–60). The
manuscript uses `\usepackage{neurips_2025}` in submission mode. NeurIPS
limits content to 9 pages (2025 rule; verify against the 2026 CFP). The
manuscript is therefore a long-form master, not a submittable conference PDF.
See T5.

### F2. Future Work is almost entirely legacy content (T1)

Lines 2296–2650 of `example_paper.tex` are pre-multiresolution material that
contradicts the active paper:

- §Set-Dictionary Span as a Diagnostic Branch (2296–2431): L=512 single-
  resolution `(16,8)`/`(4,2)` capacity ladder, trained-anchor auxiliary loss,
  "dense token baseline 781.1 PPL", `fig_sd_capacity_ladder`,
  `tab:sd-capacity-ladder`, `tab:sd-width-comparison`,
  `eq:set-dictionary-anchor-loss`. Calls itself "a publishable mechanism
  result" for a model that is not the active model.
- §Compressive-Memory Evaluation (2433–2489): "landmark-token baselines",
  "singleton limit carries both token and set states", proposes
  candidate-gather routing as *future* work although it is the registered
  current recipe.
- §Hybrid Token--Set Bridge Pilot (2491–2573; 96 tab-indented lines):
  A8/A7 sparse `empty_only` pilot, `tab:hybrid-token-set-pilot`, "validated
  A7 summary".
- §Long-Context Data and Memory Tasks (2576–2598): "30-epoch convergence
  panel", "dense, sparse, and landmark token baselines against matching SKA
  families".
- §Near-2 Compression Targets (2601–2650): `tab:near2-targets` from
  `a7_backend_family_empty_only_augmented_summary.tsv`, "Set Linear" rows,
  "L=8192 smoke", "SKA memory paths".
- Nothing in Future Work names the registered MRP-5 tokenizer-matched
  WT2/PG-19 transfer, which the main plan requires to be identified as the
  follow-up.

Conclusion (2224–2252) and §Routing Memory (2258–2294) are current and stay.

### F3. Appendix A "Formal Definitions Supporting the Model Overview" describes a different model (T2)

Lines 2663–3594 are the old single-resolution model-object appendix
(acknowledged as deferred provenance in the MRP-6D handoff). Concretely wrong
or contradictory for the current paper:

- 2932–2955 and 3300–3308: `direct` residual `z_t = X_t + r_t` is called "the
  architecture used by the main causal runs", with `empty_only` and `none`
  policies; the active readout is `anchor_span` (main text eq.
  `eq:main-anchor-span`).
- 3369–3385: the "Complete Architecture Summary" composition ends with
  `+X^(0)` (direct residual).
- 2760 and 3241: "the routing top-k value was not swept as an experimental
  control" — false since the LCA bandwidth sweep (Table `tab:lca-topk-bandwidth`).
- 3152–3171: landmark, sparse local-band, and Nystrom families described as
  "used in the experiments".
- 2897–2902: legacy noncausal membership candidate family.
- 2904–2977: `prop:legacy-empty-strict-past-fibers` /
  `prop:legacy-interior-candidate-count` duplicate (and are superseded by)
  the repaired group-local lemmas in Appendix B; the interior-count "proof" is
  a sketch ("on the order of w/s").
- Notation conflicts with the main text and Appendix B: 1-indexed positions
  (`a_m = 1+(m-1)s`) vs 0-indexed (`a_m^g = m s_g`); `H_r`, `H_a`, `d_r`
  vs `H`, `d_a`, `d_{\phi,g}`, `D_g`; single `(w,s)` vs group `(w_g,s_g)`.
- 3516–3578 gradient-flow ratios `rho_p, rho_a, rho_pa` are referenced only
  by `\iffalse` tables.

What Appendix A still uniquely supplies and must survive: the soft-trimmed
pooling gate (quantile threshold, sigmoid gate, `eps_0`), the set-attention
block equations (pre-norm, FFN, geometry/content bias), the routing
diagnostics definitions (per-head entropy, top-1 concentration, head
agreement, JS diversity), and the effective-support remark. Effective range
(used by Figure 8) is defined only in Results prose (line 1168) and should
join the diagnostics subsection.

### F4. Figure and table cleanliness (T3)

Inspected at 130 dpi from the 2026-09-07 build:

- Fig 6 `fig_sd_blur_path_frontier`: the marker legend row overlaps the
  x-axis tick labels of the L4096/B3 panel ("10.6 ● Token ■ b0 29.8 …").
  Generator: `scripts/build_mrp1_paper_assets.py` ~line 619 (`legend_y`).
- Fig 8 `fig_sd_group_routing_diagnostics`: legend entries collide
  ("coarse w4/s2" runs into the B3 marker); panels are very small. Generator
  lines ~1079–1093 (hard-coded x positions 1.55/3.35/4.65/5.95).
- Fig 9 `fig_sd_mechanism_allocation`: the `L=512 … L=4096` legend entries
  overlap each other; "fine route"/"coarse route" text labels sit on the
  y-axis labels. Generator lines ~866–879.
- Fig 5 architecture: the rotated "thin identity carrier: token MLP off"
  label runs through the fine-bank box edge. Source:
  `docs/set_dictionary_architecture_figure.tikz.tex`.
- Fig 1 diagram: gray `W_K^l, W_V^l` label hangs outside the dense-token
  panel frame. Source: `docs/benchmark_task_diagrams.tikz.tex`, page 1.
- Figs 10–12 (hand-rolled PDF canvas): no y-axis titles; otherwise clean.
- Table 7 `tables/lca_frontier.tex`: the `L` row labels of two-line
  `\shortstack` cells sit on the second line (rows 4096 and the dropout-free
  2048/4096) — misaligned.
- Fig 13 `fig_sd_capacity_ladder` is legacy and disappears with T1.
- Figs 2–4, 7, 11, 12 and Tables 1–6, 8 are clean.

### F5. Main-text correctness/normalization nits (T1c)

- Line 1076: "supports a more specific and more interesting: under …" —
  missing noun ("claim").
- Reverse-bridge paragraph (1806–1852): the L=512 rows are the **B16**
  island (matches Table 2: b25 861.6, b75 972.4) but the island is not
  named; the fiber-isolation control (1209.3 vs 1205.4) is the **L512/B4**
  island (`audit/WT2_recipe_regression_20260806.md`), so the paragraph
  silently switches islands. Label both.
- Same paragraph: "b75 from 1006.4 to 1120.5±28.7" — give the ± for 1006.4
  (Table 2: ±26.9).
- Preamble: `\usepackage[textsize=tiny]{todonotes}` is unused; remove.
- Bib: template entries `langley00`, `kearns89`, `anonymous` are dead
  (15 of 23 keys are cited; `dao2022flashattention` is cited and present).

### F6. Reproducibility bundle and versioning gaps (T4)

- Only four files under `out/final_paper_bundle/` are git-tracked
  (`example_paper.tex`, `tables/lca_*.tex`, `fig_lca_l4096_trajectories.pdf`).
  `example_paper.bib`, `neurips_2025.sty`, `neurips_checklist.tex`,
  `tables/sd_grid_final_matrix.tex`, and `tables/sd_grid_compact_frontier.tex`
  are **untracked** (`out/` is gitignored) — this is why they had to be
  restored by hand on 2026-09-07.
- The appendix cites `out/paper_integrated_evidence/checks/final_artifact_index.tsv`
  and `…/causal_experiment_report_index.tsv`: both are **missing** on
  blue-demon (`audit/A5_4_handoff.md`, `audit/A1_3_reconciliation.md`,
  `audit/causal_experiment_report.md` exist).
- No manifest with config/data/tokenizer/checkpoint/artifact digests exists
  for the *current* evidence (main plan DoD item 8).
- `audit/MRP_7_paper_synthesis.md` (this workstream's audit) does not exist.
- The Phase-B tracker files `out/final_paper_bundle/checks/current_plan.md`
  and `progress_log.md` do not exist on this host; closeout state should
  live in tracked files (this plan + the MRP-7 audit).
- Checklist: Q5 open access = No, Q8 compute resources = No, Q12 licenses =
  No, Q13 new assets = No. Q8 and Q12 can honestly become Yes with two short
  appendix paragraphs; Q5/Q13 depend on the user's release decision.
- Appendix "Complete Post-A1 Causal LM Experiment Record" indexes only
  A-series families (kept as provenance, by user decision) and has no
  counterpart for the current MRP-1/2/3/LCA/bridge families.

### F7. Theory state (no action beyond T2 boundaries)

Appendix B (lines 3595–4028) is consistent with the four main-text theorems;
spot-checked: `M_f = L-1`, `M_c = L/2-1` (even L), coefficients `1-3p/4` and
`1-p/2`, direct-sum ceilings 2/4/4/4/2 for b0/b25/b50/b75/b100, group-fiber
interval bounds. Proofs are complete for the statements made. Theorem
statements and labels are frozen; only definitions/prose in Appendix A may
change (T2), and `tests/theory/` must still pass.

### F8. Observable regularities not yet in the paper (verified 2026-09-08 on `cells.tsv`, `pairwise.tsv`, and the code) — new tables and formal statements (T7, T8)

All numbers below were computed from
`out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708/cells.tsv`
(five-seed means; peak VRAM is seed-invariant, `vram_sd = 0`) and are the
reference values the executing agent must reproduce.

F8.1 **Measured peak VRAM is an exact quadratic polynomial in L whose
quadratic coefficient realizes Theorem 3.3.** Fitting
`VRAM(L) = c + aL + bL^2` per row over the registered L's (B4: 512–3584, plus
4096 for b50/b75/b100; B3: 512–4096) gives max relative residual < 0.1% in
every row, `c ≈ 830–870 MiB` for all rows (parameters/optimizer), linear
ratio `a_row/a_token ≈ 1.05` for every set row (`0.98` for b100), and
quadratic ratios

| row | b/b_token (B4) | b/b_token (B3) | predicted 1−3p/4 |
|---|---|---|---|
| b0 | 1.009 | 1.008 | 1.0000 |
| b25 | 0.824 | 0.824 | 0.8125 |
| b50 | 0.639 | 0.642 | 0.6250 |
| b75 | 0.452 | 0.453 | 0.4375 |
| b100 | 0.251 | 0.253 | 0.2500 |

(A two-parameter fit without the constant is *not* adequate: residuals
10–15% and b100 drops to 0.13–0.17; the constant is essential.) This is the
strongest theory–data link available and is currently absent from the paper,
which argues the memory coefficient only qualitatively. The systematic
+0.01–0.015 excess in the mixed rows and +0.009 in b0 versus +0.001–0.003 in
b100 is exactly the signature of one or two **head- and batch-independent
`[M_g, M_g]` tensors per group per layer** (geometry bias, signature/causal
mask): with `ε` such tensors expressed in units of one head-batch score
tensor, `b_row/b_token = Σ_g (H_g + ε) M_g² / (H M_f²)`; ε ≈ 0.06–0.07 fits
all five rows (2 tensors / B = 2/32 = 0.0625 at B4). Code to verify before
stating: `src/set_attention/backends/dense_exact.py` (scores, `softmax`,
attention-probability `dropout` at line 52 — an `[B,H_g,M_g,M_g]` mask under
`attn_dropout: 0.1`), and the shapes of `geom_bias`, `content_bias`,
`sig_mask` built in `src/models/set_only/set_only_lm.py` (~lines 1099, 1318).
The token baseline (`src/models/baseline_token/attention.py` lines 98–167)
materializes scores, softmax, and a dropout mask the same way, so the ratio is
implementation-matched.

F8.2 **Bank-existence memory asymmetry.** Within every island the four
VRAM steps b0→b25→b50→b75→b100 are not equal: the first step (creating the
coarse bank) is *smaller* than the interior steps and the last step (removing
the fine bank) is *larger*, with last-excess/first-deficit ≈ 2.4–2.6 in all
eight islands with L ≥ 1024 (e.g. L4096/B3 steps 3.47/3.98/3.87/5.08 GiB;
L3584/B4 3.51/4.09/3.96/5.31). This is the same per-group head-independent
term as in F8.1 plus a linear per-bank part (pooled states, hashed-count
features, router keys), which is why the ratio is between 2 (linear-only)
and 4 (`M_f²/M_c²`, quadratic-only).

F8.3 **Theorem 3.4's premises are checkable and hold on 8/10 islands.**
With `E(n)` = mean PPL at n ∈ {0,2,4,6,8} coarse heads, the marginal gains
`G(n) = E(n−1) − E(n)` are nonincreasing with `G(first) > 0`, `G(last) < 0`
on L512/B3, L512/B4, L512/B16, L1024/B3, L2048/B4, L3584/B3, L3584/B4,
L4096/B3 (interior minimizer b25 as the theorem predicts); the premise fails
on L1024/B4 (`G = −27.5, +7.6, −93, −383`, argmin b0) and wobbles within seed
noise on L2048/B3 (`−71.7` then `−63.1`; argmin still b25). The last step
(b75→b100) is always −245 to −437 PPL, i.e. removing the fine bank entirely
is a cliff — the quality twin of F8.2, and the case where the direct-sum
capacity ceiling drops from 4 to 2 (Corollary B.13), which the paper never
connects to the b100 cliff.

F8.4 **Two-candidate routing identities make Figure 8's three diagnostics
functions of one scalar.** Under the local fiber the interior fiber has
exactly two candidates (Lemma B.1), so for each (t,u,g) with `P` = probability
on the newer atom: `H = h(P)`, `top1 = max(P, 1−P)`, and effective range
`= P d_new + (1−P) d_old` with center distances `(d_new, d_old) = (1/2, 3/2)`
for fine `(2,1)` and, for coarse `(4,2)` (0-indexed `e_m = 2m+3`,
center `2m+1.5`), `(3/2, 7/2)` at odd t and `(5/2, 9/2)` at even t — parity
mean `(2, 4)`. The code definition (`set_only_lm.py::_update_effective_range_probe`,
distance from token position to `(start+end)/2`, probability-weighted over
candidates, averaged over active token-heads) matches these formulas. Hence
the logged aggregates satisfy `range = d_old − (d_old − d_new)·P̄` exactly,
`mean top1 ≥ max(P̄, 1−P̄)`, and `mean entropy ≤ h(P̄)` (Jensen). Both
inequalities hold in all 53 cells of the matrix. Inferred `P̄_new`:

- fine group: 0.63–0.69 in b0 (falls slowly with L) but **0.83–0.88 in every
  mixed row** (b25/b50/b75, all islands);
- coarse group: **0.504–0.511 at b25 in every island** (mean entropy
  0.668–0.672 vs `ln 2 = 0.693`; top1 0.575–0.583), i.e. the coarse router at
  b25 is within 0.01 of the uniform two-atom average, rising to 0.51–0.53 at
  b50, 0.52–0.56 at b75, and 0.55–0.68 at b100.

So adding a two-head coarse group co-occurs with a *sharper* fine router
(0.65 → 0.85), while the coarse group itself barely selects. This explains
Figure 9's near-zero coarse-removal deltas at b25 more precisely than the
current prose ("standalone ablation delta is small"): `span_coarse_mean` in
`cells.tsv` is `ΔPPL = PPL_removed − PPL_original` and is **negative** at
L512/B3 (−79), L512/B4 (−36), L1024/B3 (−40) and between +9 and +126
elsewhere — removing the coarse route at evaluation time is harmless or
slightly helpful, so the b25-over-b0 gain is carried by the re-specialized
fine route, not by the coarse contribution at inference. Five-seed CIs on
these deltas must be computed from the raw CSVs before the sign is asserted.

F8.5 **Ablation deltas should be reported in nats.** Full-span ablation
(`b0` fine removal or `b100` coarse removal) costs `ΔNLL = ln(1 + ΔPPL/PPL)
≈ 3.9–4.2` nats (PPL ≈ 50k, above the 33k vocabulary: the anchor-only readout
is out-of-distribution for the LM head) — the empirical face of Theorem 3.1
(all context enters through the span). Fine-removal ΔNLL falls monotonically
with the fine head count (≈ 4.0 → 3.0 → 2.0 → 1.0 nats for 8/6/4/2 heads);
"thousands of PPL points" in Figure 9 obscures this.

F8.6 **Pareto fronts and paired intervals are computable but not tabulated.**
Per-island (PPL, VRAM) Pareto fronts over {token, b0, …, b100}:
`{b25,b50,b75,b100}` on 8 islands, `{token,b50,b75,b100}` on L512/B16 and
L1024/B4, `{b50,b75,b100}` on L4096/B4; **b0 is on no island's front**.
`pairwise.tsv` gives paired b25−token ΔPPL with 95% CI: excludes 0 in favor
of b25 on L512/B4 (−88.6 ± 35.8), L3584/B3 (−51.8 ± 38.8), L4096/B3
(−44.7 ± 31.1); in favor of token on L512/B16 (+46.1 ± 17.2); overlaps 0 on
L1024/B4, L2048/B3, L2048/B4, L3584/B4. `pairwise.tsv` lacks the L512/B3 and
L1024/B3 bridge islands and must be regenerated for all ten.

F8.7 **Natural-AR decomposition identity.** With AR share `w = 0.076`,
`Δ_all = w Δ_AR + (1−w) Δ_nonAR` exactly (token check: 0.076·5.4940 +
0.924·6.9544 = 6.8437 vs 6.8435). For b25−token under the local recipe:
`Δ_all = −0.0155 = (+0.0104 from AR) + (−0.0259 from non-AR)`, which makes
the "non-AR effect" sentence in 4.8 arithmetic rather than rhetoric.

F8.8 **LCA global-recipe rows carry more quadratic memory than the score
count predicts.** Two-parameter fits over L ∈ {1024, 2048, 4096} (dropout
rows) give a b75/token quadratic ratio of 0.68 versus 0.44 (set scores only)
or 0.54 (set scores + dense router `(1−p/2)/K`), i.e. the dense-router path
materializes additional O(L·M_g) tensors (probabilities, masks). This
quantifies the Future-Work "routing memory" target and should be stated next
to it.

### F9. The L4096/L2048 validation oscillation is not evidence-starved: the mechanism is recoverable from existing artifacts (verified 2026-09-08; T10)

Question asked: is the oscillation "recorded as open" because evidence is
missing? Answer: the *phenomenology and mechanism* are already in the
artifacts; only the causal data statistic and a time-resolved class split
are absent, and both are recoverable offline.

Inventory (2026-09-08): Lizmark held 91 LCA artifact files (per-update
`*_curve.csv` train losses, endpoint `*.csv`/`*.json`) that were never
pulled; all are now under `out/lca_cmp/` on blue-demon. No checkpoints exist
on either host (`find … -name '*.pt'` → 0), so nothing can be re-evaluated;
what follows uses only logged numbers.

F9.1 **Every validation example is near-threshold by construction, and the
two "near" buckets are exactly the two classes.** `src/data/lca_cmp.py`
draws counts in `[θ−jitter, θ−1]` (false) or `[θ, θ+jitter]` (true) with
`count_jitter = 8`; `src/train/lca_cmp.py` lines 205–206 define
`near_below = target==false`, `near_above = target==true`
(`1014 + 1034 = 2048 = num_val_examples`). So `val/bucket/near_*_accuracy`
are class-conditional accuracies on a fixed validation set
(`dataset_seed = 1729`, `validation_loader_seed = 30000+seed`, unshuffled).

F9.2 **Troughs are decision-bias swings, not representation loss.** Over
all 83 LCA endpoints with bucket columns: corr(accuracy, min class-acc) =
+0.74 and corr(accuracy, |acc_below − acc_above|) = −0.58. Trough endpoints
have one class at ≈1.00 and the other collapsed (token nodrop L4096 seed 2,
acc 0.911: below 0.548 / above 1.000; b75 tj seed 1, acc 0.889: 0.298 /
0.999; stage-B b75 8k, acc 0.757: 0.001 / 1.000); peak endpoints have both
classes high (token nodrop seed 0, 0.973: 0.998 / 0.842). The direction of
the bias flips between endpoints of the same family. Validation loss spikes
to 1.6 at troughs — confident errors on one class — which is what a shifted
decision boundary on a near-threshold task produces.

F9.3 **Troughs coincide with hard stretches of the training sequence.**
With the pulled train curves, the mean train loss over the 500 updates
preceding each validation point is strongly anticorrelated with validation
accuracy: r = −0.84/−0.89/−0.74 (b75 nodrop seeds 0–2), −0.87/−0.70/−0.61
(token nodrop), −0.41…−0.73 (dropout rows; dropout noise weakens it). Train
windows range 0.13–0.70 in loss, i.e. the sequence contains stretches where
the batches are much harder.

F9.4 **Token and b75 at the same seed do not share troughs.** No common
trough positions across the three seeds within a family, and corr(Δacc)
between token and b75 at the same seed is −0.51…+0.26. This is expected:
`scripts/run_lca_cmp.py` line 47 builds `DataLoader(…, shuffle=True)` with
no explicit generator, so the epoch permutation is drawn from the global
torch RNG *after* model construction consumed it; different parameter
counts ⇒ different batch orders even at equal `training.seed` (the audit's
"same batch order" statements hold only within one model family and
config). The epoch-2 reshuffle (update 5000) produces no special jump
(|Δ| at 4500→5000→5500 is within each curve's median |Δ|).

F9.5 What is genuinely missing: (i) class-conditional accuracy *per
validation point* (the periodic-eval sidecar logs only `val_loss,val_acc`);
(ii) the per-window label balance and count margin of the training batches
actually seen. (ii) is reconstructible offline on CPU (T10 step 1); (i)
requires either the same reconstruction plus a logged-margin proxy or a
one-seed rerun with an extended sidecar (gated).

## Execution Rules

- Work on branch `mrp-lca-cmp-sd`; `git fetch && git status -sb` first.
- Never launch experiments, never touch a GPU, never start MRP-5.
- Never edit a theorem/lemma/proposition statement or label in Appendix B or
  Section 3.4 without returning the change to MRP-6D review.
- Every deleted legacy block gets a row in
  `docs/archive/deprecated_paper_content/README.md` (old label, reason,
  replacement). Large extracts may be saved next to it as `.tex` files.
- Every task ends with a clean full rebuild (recipe below), a
  `grep -c undefined example_paper.log` of 0, and — for figure tasks — a
  `pdftoppm -r 130` render of the affected pages that you actually look at.
- Numbers come only from the audits named in
  `audit/PAPER_theory_results_update_20260810.md` and the tables under
  `overleaf_ready/tables/`; never from memory.
- Commit per task with the user's approval; do not push.
- End every session with the Durable Handoff block below filled in, and a
  handoff note to the tracker owner (`audit/phase_sd_status.md` is not
  edited by this worker).

### Build recipe on blue-demon (no host TeX; docker texlive image)

```bash
cd ~/set-attention
mkdir -p .build_bin .build_tmp
for t in pdflatex latexmk; do cat > .build_bin/$t <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec docker run --rm -v "\$HOME/set-attention:\$HOME/set-attention" -w "\$PWD" \\
  --user "\$(id -u):\$(id -g)" texlive/texlive:latest $t "\$@"
EOF
chmod +x .build_bin/$t; done
export TMPDIR="$PWD/.build_tmp" PATH="$PWD/.build_bin:$PATH"
python3 scripts/plot_lca_blur_frontier.py
python3 scripts/plot_lca_l4096_trajectories.py   # needs the 12 evalcurve CSVs (present since 2026-09-07)
python3 scripts/plot_lca_topk_bandwidth.py
python3 scripts/build_mrp1_paper_assets.py
( cd out/final_paper_bundle/plots/main && for f in fig_sd_blur_path_frontier fig_sd_operating_regime_map \
    fig_sd_group_routing_diagnostics fig_sd_mechanism_allocation; do pdflatex -interaction=nonstopmode -halt-on-error $f.tex >/dev/null; done )
bash scripts/compile_paper_bundle.sh "$PWD" example_paper.tex   # absolute root path is required
grep -ci "undefined" out/final_paper_bundle/overleaf_ready/example_paper.log   # must print 0
rm -rf .build_bin .build_tmp
```

The `.dev-tools/pdflatex-docker.sh` wrapper is equivalent for single files.
Optional T0 deliverable: commit this recipe as `scripts/latex_docker_env.sh`
so it stops living in chat.

## Ordered Tasks

Sizes: S ≤ 1 h, M ≈ half day, L ≈ 1–2 days of agent time. "Model" is the
cheapest agent class that can do it safely.

### T0 — Preflight and versioning of the Overleaf bundle — T0.1/T0.3/T0.4/T0.5 DONE 2026-09-09 (Sonnet 5); T0.2 was already done 2026-09-08

(S, Sonnet)

1. Run the build recipe; confirm 60 pages, 0 undefined, 0 overfull.
2. `git add -f` the untracked Overleaf-ready sources so they can never be
   lost again: `overleaf_ready/example_paper.bib`, `neurips_2025.sty`,
   `neurips_checklist.tex`, `tables/sd_grid_final_matrix.tex`,
   `tables/sd_grid_compact_frontier.tex`. Do **not** track PDFs or `.aux`.
3. Delete the dead bib entries `langley00`, `kearns89`, `anonymous`.
4. Remove `\usepackage[textsize=tiny]{todonotes}`.
5. Create `audit/MRP_7_paper_synthesis.md` with a Findings/Task log skeleton.

DoD: clean build; `git status` shows the five sources staged; audit file
exists.

### T1 — MRP-7A legacy-wording purge — DONE 2026-09-09 (Sonnet 5); record in `audit/MRP_7_paper_synthesis.md` ("T1 (MRP-7A legacy-wording purge)") and `docs/agent_plans/mrp7a_legacy_paper_content_deprecation.md` (now DONE)

(M, Sonnet)

This closes the last open MRP-7A item ("Future Work, Conclusion, and
appendices").

1a. **Future Work rewrite** (replace lines 2256–2650 wholesale with ≤ 1 page):
   - keep §Routing Memory and Task-Dependent Routing (2258–2294) as is;
   - new short subsection "Tokenizer-matched transfer (registered
     follow-up)": the frozen MRP-5 protocol from
     `docs/agent_plans/mrp5_pg19_transfer.md` — one fixed public byte-level
     subword tokenizer, exactly four rows (token, b0, frozen b25, b100), no
     blur retuning on PG-19, training budget = ten tokenizer-matched WT2
     passes, bits-per-byte alongside PPL, compared within dataset only.
     State that it is approval-gated and not run;
   - new short subsection "Aggregation operator and fixed-VRAM long-context
     protocol": additive-routing LCA probe (already motivated in 4.12),
     fixed-peak-VRAM evaluation at larger L with compressed-memory /
     sliding-window token baselines, and the hybrid linear+sparse-retrieval
     branch as a *separately accounted new architecture* (reuse the two
     sentences already in 4.12). No SKA, landmark, sparse-family, `(16,8)`,
     `empty_only`, A7/A8, near-2, L=8192 wording anywhere;
   - delete §Set-Dictionary Span as a Diagnostic Branch, §Compressive-Memory
     Evaluation, §Hybrid Token--Set Bridge Pilot, §Long-Context Data and
     Memory Tasks, §Near-2 Compression Targets, including
     `fig_sd_capacity_ladder`, `tab:sd-capacity-ladder`,
     `tab:sd-width-comparison`, `tab:hybrid-token-set-pilot`,
     `tab:near2-targets`, `eq:set-dictionary-anchor-loss`, and the labels
     `sec:future-set-dictionary`, `sec:future-compressive-memory`,
     `sec:hybrid-token-set-pilot`, `sec:future-long-context-memory-tasks`,
     `sec:near2-targets`. Grep the whole file for `\ref{` to each deleted
     label before deleting (none are referenced elsewhere as of 2026-09-08,
     but verify).
   - add one README row per deleted block; save the deleted TeX as
     `docs/archive/deprecated_paper_content/future_work_legacy_20260908.tex`.
   - `scripts/plot_sd_capacity_ladder.py` becomes unused; leave it (it is
     provenance) but note it in the README row.

1b. **Appendix C/D legacy framing** (lines 4029–4336):
   - "Legacy Evidence Exclusion": keep, but replace "A1 strict-past causal LM
     correction" phrasing with "the strict-past causal correction that
     preceded the current matrix" and keep the artifact-root exclusion list;
   - "LR-Normalized Matched-Grid Provenance": keep one sentence; the two
     missing TSVs are handled in T4 (either restored or the sentence
     rewritten to point at `audit/causal_experiment_report.md`);
   - "Complete Post-A1 Causal LM Experiment Record": keep the A-series table
     as provenance (user decision 2026-09-07), retitle the subsection
     "Historical experiment record (pre-multiresolution)" and add the
     current-record table from T4 immediately after it;
   - "Implementation Notes": in §Pre-Pooling Token MLP drop "topology,
     temperature, pooling, dense, sparse, or linear family sweeps" → "the
     registered matrix and diagnostics"; delete §Dropped Historical Parity
     Slice (A1_3 reconciliation) and index it in the README.

1c. **Main-text nits** (F5): fix line 1076; name islands in the reverse-
   bridge paragraph (L512/**B16** rows; L512/**B4** fiber-isolation control)
   and add ±26.9; confirm the paragraph's numbers against
   `audit/WT2_recipe_regression_20260806.md`.

1d. Re-run the live-text legacy grep (below) and paste the residual hits into
   the audit with a one-line justification each (the intended survivors are
   the Related-Work citations, the explicit "archived provenance" sentences
   at 195/653, the historical A-series index table, and the legacy-disposition
   ledger).

```bash
python3 - <<'EOF'
import re; src=open('out/final_paper_bundle/overleaf_ready/example_paper.tex').read().split('\n')
live=[];d=0
for l in src:
    s=l.strip()
    if s.startswith('\\iffalse'): d+=1; live.append(False); continue
    if s=='\\fi' and d>0: d-=1; live.append(False); continue
    live.append(d==0)
for t in ['landmark','sparse','Nystr','A7','A-series','empty\\_only','single-stream','direct residual','SKA','near-2','L=8192','(16,8)','30-epoch','singleton','hybrid']:
    hits=[(i+1,l.strip()[:100]) for i,(l,lv) in enumerate(zip(src,live)) if lv and t in l]
    print(f'== {t}: {len(hits)}'); [print(' ',h) for h in hits]
EOF
```

DoD: Future Work ≤ 1 page; grep shows no `empty\_only`/A7/A8/SKA/near-2/
`(16,8)`/hybrid-pilot hits outside the two provenance tables and the
disposition ledger; deprecation README updated; MRP-7A subplan status set to
DONE with its handoff block filled; clean build; page count recorded.

### T2 — Appendix A refactor to the executed model — DONE 2026-09-09 (Fable 5.1; record in `audit/MRP_6D_theory_integration.md`, "MRP-6E Amendment"; the specification below is kept as the acceptance record)

Goal: Appendix A becomes "Implementation-level definitions for the executed
multiresolution model", consistent with Section 3.3 and Appendix B, with no
statement that is false for the active branch. Theorem statements in
Appendix B are not touched.

Do:
- Rename the section to "Implementation-Level Definitions for the Executed
  Model"; open with one paragraph stating group-local scope
  (`g ∈ {f,c}`, `(w_g,s_g)`, 0-indexed positions `t = 0..L-1`, `a_m^g = m s_g`,
  `e_m^g = a_m^g + w_g − 1`), and that inactive backends are described only
  in the code-correspondence table.
- Basic Notation: unify with the main text — `H` routing heads split as
  `H_g`, `d_a` set-attention head width, `d_{\phi,g}` router projection width,
  `D_g = D_set H_g / H`, `K` blocks, `tau_pool`, `q`, `alpha`, `tau_r`,
  `tau_min`, `k`. Remove `H_r`, `H_a`, `d_r` and `rem:head-notation`.
  Delete the sentence "The routing top-k value was not swept" (2760) and its
  twin at 3241; replace with "top-k is nonbinding under the local fiber and
  is swept only in the LCA bandwidth control (Table
  `tab:lca-topk-bandwidth`)".
- Bank Topology: keep the hypergraph/incidence definition per group; keep
  only the endpoint-window and all-past fibers; delete the noncausal
  membership family (2897–2902), the "Residual policy for calibration"
  paragraph (2932–2955), and the two `prop:legacy-*` propositions
  (2904–2977) — Appendix B's `prop:empty-strict-past-fibers` /
  `prop:interior-candidate-count` supersede them (the disposition ledger
  already says so). Cross-reference those instead.
- Pooling Operator: keep verbatim, indexed per group (`S_m^g`, `omega^g`).
- Set-Processing Stack: keep the block equations per group; replace the
  "Functional set-attention families" paragraph (3152–3171) with two
  sentences: the active backend is exact dense; landmark/sparse/Nystrom code
  paths exist for provenance and are not used by any reported row.
- Multi-Head Routing Operator: rewrite per group (`u ∈ U_g`, candidates
  `C_t^g`, slice of `z_m^{K,g}`); delete the direct/`empty_only`/`none`
  residual policies (3300–3308) and end with the `anchor_span` readout
  `f_t = h_t^(0) + W_o Concat_g r_t^g` (cite `eq:main-anchor-span`); keep
  the within-group head-aggregated law `\bar\pi^g` and note it is defined
  only inside a group (matches `thm:aggregated-vs-head-entropy`).
- Language Model Head: keep; loss indexed 0..L−1.
- Complete Architecture Summary: rewrite the composition as
  `x → h^(0) → {z^{0,g}} → {z^{K,g}} → r → span → f → logits`, i.e. the
  chain already displayed at 564–574; keep the "no post-routing token MLP"
  parity fact.
- Observable Routing Diagnostics: keep entropy, normalized entropy, top-1
  concentration, head agreement, JS diversity — all per group; **add**
  effective range `range_t^{u,g} = sum_m pi_{t,m}^{u,g} |t − center(S_m^g)|`
  (the quantity plotted in Figure 8; confirm the exact formula in
  `src/models/set_only/router.py` / the diagnostics logger and cite the file
  in the code-correspondence table).
- Gradient Flow Diagnostics: delete (only `\iffalse` tables use them); add
  one sentence to the disposition ledger row "Raw/logged gradient ratio
  labels" saying the definitions were removed from the active appendix.
- Update `tab:mrp6-code-correspondence` if any file path changed.

Validation: `python tests/theory/test_mrp6b_memory_frontier.py`,
`test_mrp6c_approximation_allocation.py` (CPU); `test_mrp6a_formal_model.py`
inside the `set-attention` container (`UID=$(id -u) GID=$(id -g) docker compose
up -d && docker compose exec -T set-attention python tests/theory/...`, then
`docker compose down`); clean build; every `\ref{eq:…}` from Appendix B into
Appendix A still resolves; the live-text grep for `empty\_only`, `direct
residual`, `H_r`, `noncausal` returns only the disposition ledger.

DoD: Appendix A contains no sentence that is false for the executed model;
notation matches Section 3.3/Appendix B; theory tests pass; MRP-6D audit gets
a dated "Appendix A definitions normalized; theorem statements unchanged"
entry.

### T3a — Section 3.2 task diagrams and the architecture figure — DONE 2026-09-09 (Opus 5, vision-assisted)

Both hand-authored TikZ sources were audited page by page against the
executed code and rebuilt.  `docs/benchmark_task_diagrams.tikz.tex`:
completed the per-step causal chains in every atom row of all four pages
(the last fine and last coarse edge were missing, so the rows read as
truncated stacks); separated the colliding $\Phi_{\rm f}$/$\Phi_{\rm c}$ arc
labels by moving them to different arc positions; rerouted every
token-column query into the top of the attention box instead of curving
into its right side; moved the $W_K^\ell,W_V^\ell$ label off the path (a
`node[pos=…]` on a `|-` path attaches to the *last* segment, which put it
inside the MHA box) to a free coordinate; drew the full pale pooling fan on
the MQAR page and kept the two binding edges darker, so that page uses the
same grammar as the others; de-overlapped the four LCA token boxes and
lifted the LCA input strip so the brace label clears the panels; labelled
the floating $h_t^0$ box as "thin anchor" on pages 3 and 4; enlarged the
smallest font tier (`\tiny`→`\scriptsize`, `label`/`note`→`\footnotesize`)
for print legibility and then wrapped the two bottom captions of page 4 that
this widened into collision.  `docs/set_dictionary_architecture_figure.tikz.tex`:
moved the anchor rail and its rotated label clear of the fine-bank frame.
Rebuilt via `scripts/build_benchmark_task_diagrams.sh` (copies to
`overleaf_ready/`) and a manual `pdflatex` + copy for the architecture
figure; all four diagram pages and paper pages 6 and 12 inspected at
110–200 dpi.  Paper rebuild: 61 pages, 0 undefined, 0 overfull, 0 errors.

### T3b — Generated-plot and table cleanliness — DONE 2026-09-09 (Sonnet 5); record in `audit/MRP_7_paper_synthesis.md` ("T3b (generated-plot and table cleanliness)")

(S–M, Sonnet)

Edit generators, never the emitted `.tex`/`.pdf`:
- `scripts/build_mrp1_paper_assets.py`
  - Fig 6: lower the legend (`legend_y` ~line 619) by ≥ 0.45 so it clears
    the L4096/B3 tick labels; keep the explanatory gray line below it.
  - Fig 8: rebuild the legend (lines ~1079–1093) with computed x-advances
    (≥ 2.3 units between entries) or two rows; consider `panel_h` ×1.3 so
    the tick labels are legible at print size.
  - Fig 9: space the `L=` legend entries (lines ~866–877) with measured
    advances; move the "fine route"/"coarse route" annotations inside the
    panels (top-left) so they do not sit on the y-axis titles.
- `scripts/plot_lca_l4096_trajectories.py`, `plot_lca_blur_frontier.py`,
  `plot_lca_topk_bandwidth.py`: add y-axis titles ("validation accuracy",
  "peak training VRAM (MiB)") using the existing `Canvas.text` helper.
- `tables/lca_frontier.tex`: put the `L` label on the first line of each
  two-line cell (e.g. `\shortstack{4096\\ }` or `\multirow`), and do the same
  for the dropout-free rows; keep values unchanged.

DoD: re-render pages 16, 20, 21, 25, 27–29 at 130 dpi and inspect; no
overlapping text; `plots/main/*.pdf` regenerated by the scripts; clean
build.  (Pages 6–9 and 12, the hand-authored diagrams, are closed by T3a and
must not be re-edited without re-inspecting them visually.)

### T4 — Reproducibility record and manifest — DONE 2026-09-09 (Sonnet 5); record in `audit/MRP_7_paper_synthesis.md` ("T4 (reproducibility record and manifest)")

(M, Sonnet)

1. `scripts/build_paper_manifest.py` → `out/paper_integrated_evidence/checks/paper_manifest_<YYYYMMDD>.tsv`
   (`path, sha256, bytes, role, audit`) covering every evidence input
   named in `audit/PAPER_theory_results_update_20260810.md` plus:
   `out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708/*.tsv`,
   `out/lca_cmp/**/*.tsv`, the 12 L4096 `*_evalcurve.csv`, the MRP-2
   aggregates and bootstrap outputs named in `audit/MRP_2_natural_ar_hits.md`,
   `out/mqar_primary_B4_lr0p001_u12500/summary.tsv`, and the active configs
   under `configs/set_dictionary/`, `configs/lca_cmp/`, `configs/eval/ar_hits/`,
   `configs/mqar/`, `configs/paper_lr_norm/baseline_dense_exact.yaml`.
   Include the dataset/tokenizer fingerprints already logged in the run CSVs
   (columns exist per the MRP-0 contract) by reading one CSV per family.
   Copy the manifest into `docs/paper_manifest_<date>.tsv` so it is tracked.
2. Appendix table "Current set-dictionary experiment record": one row per
   family (registered WT2 matrix 255 rows; short-B3 bridge 60; MRP-2 local 12
   + global bridge 12; MQAR 18; LCA calibration 36, probe series, prefixblur
   12, topksweep 21, l2048 pilot/budget/nodrop, l4096 stage-B/trajectory/
   nodrop; WT2 reverse bridge + fiber-isolation rows) with row count, host,
   and audit path. Numbers from `audit/phase_sd_status.md` entries and the
   named audits.
3. Resolve the two missing TSVs: search the Windows workspace copy
   (`/mnt/d/UserFolders/Documents/GitHub/set-attention` from WSL, or ask the
   user) for `final_artifact_index.tsv` and `causal_experiment_report_index.tsv`;
   if found, copy in and track under `docs/`; if not, rewrite the two
   appendix sentences to cite `audit/causal_experiment_report.md` and
   `audit/A5_4_handoff.md` only.
4. Appendix paragraph "Compute resources": blue-demon 2× RTX 4090 24 GB,
   Lizmark 2× RTX 6000 Ada 48 GB, per-family row counts, the launcher
   wall-times already quoted (42 min token / 4.9 h b75 per 4000 updates at
   L=4096), and a total-run tally from the record table → checklist Q8 = Yes.
5. Appendix paragraph "Assets and licenses": WikiText-2 (CC BY-SA 3.0, cite
   Merity et al.), PyTorch/HF datasets versions from the container image,
   our reimplemented MQAR generator (Zoology-inspired), LCA generator (ours)
   → checklist Q12 = Yes. Q5/Q13 stay No unless the user decides to release
   an anonymized repository (record the decision in the audit).

DoD: manifest exists and is tracked; record table compiles; checklist Q8/Q12
updated with justifications; clean build.

### T7 — Additional evidence tables from existing artifacts — DONE 2026-09-09 (Sonnet 5); record in `audit/MRP_7_paper_synthesis.md` ("T7 (additional evidence tables from existing artifacts)")

(M, Sonnet; no experiments)

Implement as one new generator `scripts/build_mrp1_extra_tables.py` that
reads `cells.tsv`, `pairwise.tsv`, and — for seed-level intervals — the raw
per-run CSVs under `out/paper_mechanisms/sd_grid_seeded_v1/{set,token}/L*/`
(column names: reuse the loader in `scripts/build_mrp1_paper_assets.py` /
`scripts/sd_grid_status.py`; the ablation columns are the per-run
counterparts of `span_mean`, `span_fine_mean`, `span_coarse_mean`, which are
**ΔPPL = PPL_removed − PPL_original**, not absolute PPL). Emit
`overleaf_ready/tables/*.tex`, wire each into `example_paper.tex` with a
`\input`, and add every emitted TSV to the T4 manifest. Reference values are
in F8; a table whose numbers disagree with F8 by more than rounding is a bug
in the generator, not new science.

1. `tab:vram-quadratic-law` (**main text**, next to Theorem 3.3's empirical
   paragraph in 4.5): per row and batch island family (B3, B4): fitted
   `c` (MiB), `a` (MiB/token), `b` (MiB/token²), `b/b_token`, predicted
   `1−3p/4`, max relative residual. Three-parameter least squares over the
   registered L's; state that peak VRAM is seed-invariant. Two sentences in
   4.5 replace "b50, b75, and b100 are generally progressively cheaper".
2. `tab:vram-bank-steps` (appendix): per island the four blur steps in GiB,
   interior mean, first-deficit, last-excess, ratio (F8.2).
3. `tab:allocation-premise` (appendix; cite from 4.4 and after Theorem 3.4):
   per island `E(n)` for n = 0,2,4,6,8, `G(n)`, nonincreasing? premise
   holds? argmin — with a footnote that `G` uses five-seed means and the
   L2048/B3 violation is inside one CI.
4. `tab:pareto-fronts` (appendix; one sentence in 4.4: "b0 is Pareto-
   dominated in every island; token is on the front only at L512/B16 and
   L1024/B4"): per island the Pareto set over {token, b0…b100} in (PPL, VRAM).
5. `tab:paired-b25-token` (appendix; cite in 4.3 where "many intervals
   overlap" is claimed): paired b25−token ΔPPL and ΔVRAM with 95% CI for all
   ten token-comparable islands; regenerate `pairwise.tsv` to include
   L512/B3 and L1024/B3 (the current file has eight islands). Check that the
   pairing is by applied seed and say so in the caption.
6. `tab:two-candidate-routing` (appendix; two sentences in 4.6): per island
   and row, `P̄_new` inferred from effective range for fine and coarse,
   logged entropy vs `h(P̄)`, logged top-1 vs `max(P̄,1−P̄)`, and the two
   consistency inequalities (F8.4). Caption states the parity-averaged
   coarse distances and that `P̄` is a mean over active token-heads.
7. `tab:route-removal-nats` (appendix; Figure 9 bottom row should switch its
   y-axis to nats, generator lines ~880–944 of `build_mrp1_paper_assets.py`):
   per island and row, fine-removal and coarse-removal `ΔNLL = ln(1 +
   ΔPPL/PPL)` with five-seed 95% t-intervals from the raw CSVs; mark cells
   whose interval contains 0 (expected: coarse removal at b25/b50).
8. `tab:ar-decomposition` (appendix; one sentence in 4.8): for each set row
   under both recipes, `Δ_all`, `w·Δ_AR`, `(1−w)·Δ_nonAR` versus token, with
   `w` = AR share (0.076 for the local recipe; take the bridge's share from
   `audit/MRP_2_natural_ar_hits.md`).
9. `tab:lca-quadratic-share` (appendix; cite from Future Work "Routing
   Memory"): two-parameter fits over the three LCA context lengths for token
   and b75 (dropout rows), the measured quadratic ratio 0.68, and the
   predicted 0.44 / 0.54, with the accounting gap named.

DoD: nine tables compile, every number matches F8 within rounding, each
table is cited from exactly one place in the prose, the manifest lists the
emitted TSVs, and Figure 9's bottom row is in nats.

### T8 — New formal statements from F8 — DONE 2026-09-09 (Fable 5.1). Integrated directly into Appendix B with full proofs and a didactic reading guide; tests at `tests/theory/test_mrp6e_observable_laws.py` (11/11 pass); ledger rows in the MRP-6D audit. `tab:vram-quadratic-law` is hand-computed and lives in Appendix B; T7.1 must regenerate it from `cells.tsv` and may move it to the main text under T5. The specification below is kept as the acceptance record.

Route: write `docs/theory/mrp6e_observable_laws_memo.md` (statement, proof,
code object, tier, empirical dependency) and
`tests/theory/test_mrp6e_observable_laws.py` (pure Python; must pass on the
host), then integrate into Appendix B and update the ledger in
`audit/MRP_6D_theory_integration.md` with a dated "MRP-6E" block. Theorem
numbering of existing statements must not change; append new ones at the end
of the relevant tier. Statements:

- **Lemma (Tier A, two-candidate center distances).** For the interior of
  the local fiber, the fine group's two candidates have center distances
  `1/2` and `3/2`; the coarse group's have `3/2, 7/2` at odd `t` and
  `5/2, 9/2` at even `t`. Proof by the bank formulas of Appendix B.1 (a
  one-line enumeration; the test checks it against `banks.py` for
  L ∈ {512, 4096}).
- **Proposition (Tier A, two-candidate routing identities).** For a
  two-point routing law with mass `P` on the newer atom: entropy `h(P)`,
  top-1 `max(P,1−P)`, effective range `P d_new + (1−P) d_old`. For the
  logged token-head averages: range is affine in `P̄` (exact), mean top-1
  ≥ `max(P̄,1−P̄)`, mean entropy ≤ `h(P̄)` (Jensen). Test: identities on
  random two-point laws; inequalities on all 53 `cells.tsv` rows.
- **Proposition (Tier A count + Tier C fit, refined exact-dense peak-memory
  law).** Under the executed dense backend the per-layer, per-group
  quadratic tensors are the `[B,H_g,M_g,M_g]` scores, probabilities, and
  attention-dropout mask, plus `n_b` head- and batch-independent `[M_g,M_g]`
  bias/mask tensors (verify `n_b` from the code; expected 2). Hence
  `b_row/b_token = Σ_g (H_g + n_b/B) M_g² / (H M_f²) + O(1/L)` and the
  measured quadratic coefficients of Table `tab:vram-quadratic-law` are
  predicted within 0.015 for every row and both batch islands. Corollary:
  the bank-creation/removal asymmetry of `tab:vram-bank-steps` (the first
  blur step saves `n_b M_c²/B` less and the last step saves `n_b M_f²/B`
  more than an interior step, up to linear per-bank terms). Test: count
  tensors from the backend's forward on tiny shapes with `torch` inside the
  container, or symbolically from the documented shapes if `torch` is
  unavailable on the host.
- **Corollary (Tier A, dense-router bandwidth invariance).** `A_route^dense`
  in Theorem 3.3 does not depend on `k`; top-k after dense scoring cannot
  reduce it. (One line; it formalizes the nonclaim confirmed by Table 8.)
- **Remark (Tier A, AR decomposition identity).** `Δ_all = w Δ_AR + (1−w)
  Δ_nonAR` for a count-weighted NLL partition; placed in Appendix B's
  limitations/diagnostics area and cited from 4.8.
- **Proposition (Tier C, empirical; stated as an observation, not a
  theorem).** On the registered matrix: (i) PPL is discretely convex in the
  coarse-head count on 8 of 10 islands and Theorem 3.4's premises hold
  there; (ii) the fine router's newest-atom mass rises from 0.63–0.69 (b0) to
  0.83–0.88 in every mixed row while the coarse router at b25 stays within
  0.011 of uniform in every island; (iii) coarse-route removal at b25 changes
  PPL by less than 130 points in every island (five-seed CI to be added) while
  b25 beats b0 by 18–96 points. Wording must say "co-occurs", never "causes".
  Add a two-sentence interpretation in 4.6: the coarse group at b25 acts as
  a near-fixed two-atom average during training and the fine route
  re-specializes; this is also why the global fiber, not more coarse heads,
  is what makes coarse routing selective on LCA.

Not to be formalized (explicitly): the L=4096 validation oscillation
(data-order-locked troughs) — record it as an open empirical phenomenon in
Appendix B's limitations.

DoD: memo + passing test file; Appendix B gains the four Tier A items and one
Tier C proposition with proofs; `rem:what-is-proven` and the checklist Q3
justification updated; MRP-6D audit amended; clean build; no existing label
renumbered.

### T9 — Prose revision pass — CLOSED 2026-09-09 by user decision (Sonnet 5); record in `audit/MRP_7_paper_synthesis.md` ("T9 narrative half: sampled, no edits made, user decided to skip")

Status note (2026-09-09, closeout): the narrative half was sampled (Abstract,
Introduction, Related Work, Model Overview background, Research History 4.2,
Conclusion, Appendix A) against the brief below and against a live-text grep
for LLM-writing tells; essentially no violations were found in any sampled
section. Reported this to the user rather than performing a full rewrite
pass (the DoD's page-count-within-±1/zero-meaning-drift constraints make a
wall-to-wall edit on already-high-quality prose pure risk for negligible
benefit). The user chose to close T9 and proceed to T5 without further
narrative edits. Results 4.9–4.12 and Appendix C/D prose were not sampled;
if DoD-literal full coverage is wanted later, start there.

Status note (2026-09-09, theory half): the brief below has already been applied to the
theory --- Appendix A (definitions), Appendix B (statements, intuition
paragraphs, proofs), and the "In words" paragraphs after the four Section
3.4 theorems --- with explicit emphasis on didactic exposition and on
avoiding over-compressed sentences and uncommon terminology.  The user's
instruction is that the brief applies to the theory and to everything added
later as much as to the narrative, and with more weight on didactic
exposition in the long-form master.  The remaining scope is the narrative
prose; when touching the theory appendices again, keep the mathematical
content of every statement fixed.

Scope: every live prose paragraph of `example_paper.tex` (abstract through
Future Work, appendix prose, captions, checklist justifications). Out of
scope and frozen: theorem/lemma/proposition/corollary statements and proofs
(Section 3.4, Appendix B), every number, every table, every equation, every
label, every citation key, and the `\iffalse` blocks. Work section by
section, compile after each, and keep a diff log in
`audit/MRP_7_paper_synthesis.md` listing any sentence whose *meaning* (not
wording) changed — there should be none. The user's brief for this pass is
reproduced verbatim below and is the mandate:

> You are an expert scientific editor specializing in machine learning
> research writing. Your task is to thoroughly revise the provided draft of a
> machine learning research paper to eliminate typical LLM-generated writing
> issues and produce a clear, precise, and human-sounding scientific
> manuscript.
>
> **Objectives**
>
> - Improve clarity, readability, and logical flow throughout the document.
> - Replace informal, ambiguous, or undefined terminology with standard
>   ML/LLM research vocabulary.
> - Define technical terms inline at first use, with brief, didactic
>   explanations and appropriate discourse connectors.
> - Eliminate repetition, over-summarization, and fragmented exposition of
>   ideas.
> - Ensure consistent depth of explanation: avoid introducing topics only
>   briefly early on and then re-explaining them later with slightly more
>   detail but no real added value.
>
> **Specific Instructions**
>
> 1. **Terminology and Style**
>    - Use formal scientific phraseology consistent with top-tier ML venues
>      (NeurIPS, ICML, ICLR, JMLR, etc.).
>    - Identify any slang, informal expressions, or jargon from forums or
>      non-scientific sources; replace them with standard terminology.
>    - At first occurrence of each technical term, provide a concise inline
>      definition and, where helpful, a short intuitive explanation.
>    - Avoid undefined acronyms and abbreviations; spell out on first use.
>
> 2. **Clarity and Exposition**
>    - Break up long, dense paragraphs into logically structured, readable
>      units.
>    - Replace overly compressed or synthetic sentences with fully developed
>      explanations that connect ideas using appropriate discourse markers
>      (e.g., "therefore," "in contrast," "consequently," "more
>      specifically").
>    - Ensure each paragraph has a clear topic sentence and develops a single
>      coherent idea.
>    - Where ideas are currently introduced briefly and then revisited later
>      with only marginally more detail, consolidate: either explain fully at
>      first mention or clearly signal the progression (e.g., "We first
>      outline X intuitively; Section Y provides the formal treatment.").
>
> 3. **Repetition and Redundancy**
>    - Identify and remove unnecessary repetition of definitions, phrases, or
>      ideas.
>    - If a concept must be revisited, do so to add new insight, formalism,
>      or experimental context—not merely to restate earlier content in
>      slightly different words.
>
> 4. **Flow and Structure**
>    - Add or improve transitional sentences between sections and
>      subsections to guide the reader.
>    - Ensure the narrative builds logically: motivation → background →
>      method → experiments → discussion.
>    - Check that the level of detail is appropriate for each section (e.g.,
>      intuitive overview in Introduction, rigorous detail in Methods).
>
> 5. **Voice and Tone**
>    - Use active voice where possible.
>    - Maintain an authoritative yet accessible academic tone; avoid robotic
>      or formulaic phrasing typical of LLM output (e.g., "It is important to
>      note that…", "In today's fast-paced…", excessive
>      "furthermore/moreover").
>    - Vary sentence length and structure to sound natural and engaging.
>
> 6. **Final Checks**
>    - Verify all mathematical notation is consistent and defined.
>    - Ensure all claims are precise and supported (or appropriately
>      qualified).
>    - Confirm citations are correctly formatted and referenced.
>
> **Output**
>
> Return the fully revised manuscript in LaTeX (or plain text, as provided),
> preserving all original content, equations, figures, and references, but
> with all text rewritten to meet the above standards. Do not summarize or
> omit any substantive content; your goal is to improve expression, not to
> shorten the paper.

Project-specific constraints that override the brief where they conflict:
the vocabulary contract of Table `tab:results-glossary` and
`audit/PAPER_theory_results_update_20260810.md` ("Vocabulary Contract") is
the standard terminology (routing recipe, candidate fiber, routing
bandwidth, score mode, blur allocation, island, replicate, endpoint vs
best-of-trajectory, Pareto-better vs matched-quality tradeoff); "set-mediated
token-level causal prediction" and "causal dictionary atoms" are the
required framings; never introduce "linear", "subquadratic", "token
equivalent", "identifiable", or "receptive field" outside the existing
nonclaim sentences; the Research-History subsection (4.2) may be tightened
but its chronology and its retraction of the overfitting verdict must stay.

DoD: clean build; page count within ±1 of the pre-pass count (this pass does
not shorten); diff log shows no meaning change; the live-text legacy grep
of T1 still returns only the allowed survivors.

### T10 — Oscillation: close the open item from existing artifacts (S–M, Sonnet, CPU/container only; steps 1–2 are appendix material, not a closeout blocker)

Reviewer-relevance assessment (2026-09-09, answering the user's question):
what reviewers need is (a) a justified estimator for the L4096 numbers and
(b) assurance that the swings are not hidden instability or overfitting.
Both are now met from existing artifacts: step 3 is DONE (the measured
account --- class-bias swings on hard data stretches, both families, dropout
amplifies --- is in Section 4.11 and in Appendix B's limitations, with the
correlations).  Steps 1–2 (offline batch-order reconstruction and the
per-window label-balance/margin regression) would turn "coincides with hard
stretches" into "predicted by a statistic of the data sequence"; that is a
nice appendix table, ordinary to leave for the appendix or for a later
version, and not required for closeout.  Step 4 (a rerun) is not needed for
reviewers and stays user-gated.

1. **Offline reconstruction of the training batch sequence** (no GPU).
   In the `set-attention` container, for each of the 12 L4096 runs and the
   6 L2048 nodrop runs: call the runner's own setup path in order —
   `apply_training_seed(seed)`, `build_lca_cmp_datasets(cfg)`, model
   construction (the exact family/config, on CPU), optimizer — then create
   `iter(DataLoader(train_ds, batch_size=4, shuffle=True))` per epoch and
   record the example indices per update. Validate the reconstruction
   against `tests/test_mrp0_ordered_data.py` and by checking that the
   epoch-1 order is identical for runs that the audit says share it
   (`l2048lr_b75const`, `l2048lr_b75cosine`, `l2048osc_b75nodrop`). If the
   RNG consumption before the first shuffle cannot be matched exactly, stop
   and report; do not approximate.
2. For each update window `(u−500, u]`: fraction of true targets, mean
   count margin `|count − θ|`, and mean train loss; regress `val_acc(u)`
   and `acc_below − acc_above` (endpoints only) on them. Deliverable:
   `tab:lca-oscillation-drivers` (appendix) with per-run correlations and a
   pooled model, plus `tab:lca-class-split` listing endpoint class-conditional
   accuracies for the 12 L4096 rows (F9.2).
3. Add a "Validation oscillation" paragraph to 4.11 and a Tier C item to
   Appendix B limitations: near-threshold binary task + constant LR ⇒ the
   decision boundary drifts with the difficulty/label mix of recent
   batches; both families oscillate; dropout amplifies; best-of-trajectory
   and endpoint are both reported for that reason. Replace "the
   oscillation itself is only partly explained" with the measured account,
   keeping the sentence that the causal data statistic is offline-derived.
4. Only if step 2 is inconclusive: propose (do not launch) a one-seed
   L2048 nodrop b75 + token rerun, 4000 updates, with the periodic sidecar
   extended to log the two class accuracies (`src/train/lca_cmp.py`
   evaluation already computes them; add them to the `_evalcurve.csv`
   writer) — ≈1 GPU-hour on blue-demon, explicitly user-gated.

DoD: reconstruction validated or its failure documented; two tables; the
4.11 paragraph; no experiment launched.

### T5 — Submission-length version — INFRASTRUCTURE DONE 2026-09-09 (Sonnet 5); literal 9-page target NOT reached, awaiting user decision on further cuts; record in `audit/MRP_7_paper_synthesis.md` ("T5 (submission-length version): infrastructure built and verified; literal 9-page target not reached")

User decision (2026-09-08): keep this manuscript as the long-form master
and derive the 9-page conference version from the same sources.

Implementation actually used (2026-09-09; deviates from "split into
`sections/*.tex`" — see the audit entry for why): one shared
`paper_body.tex` (the full document body, `\begin{document}` through
`\end{document}`) input by both `example_paper.tex` (`\confcutfalse`,
unchanged master) and a new `example_paper_conference.tex`
(`\confcuttrue`). Movable/shortenable content lives in `\newcommand` macros
inside `paper_body.tex`, invoked once via `\ifconfcut` at the main-text
position and, for moved items, again from a new conference-only appendix
section. The cut map itself was implemented as specified: Research History
(4.2), Figures 2–4 (kept Figure 1), the glossary table, Figures 8–9 (kept
Figure 6, moved Figure 7), the LCA calibration cascade (4.10 + Table 6),
Table 8, and the MQAR table (replaced with two sentences in the conference
main text) all move to a new "Additional Results (Conference-Length
Appendix)" section; Model Overview 3.1–3.2 was rewritten as a condensed
~1-page version for the conference build; `tab:vram-quadratic-law` was
confirmed already in the main text as required, no change needed.

Verified: the master rebuilds byte-identical (62 pages, same PDF byte
count) to before this refactor. The conference build compiles cleanly (0
undefined, 0 overfull, 0 TeX errors) at **59 total pages, ~21 content
pages before References** (down from the master's ~32) — short of the
literal 9-page target. This is a structural consequence of the cut map
being figure/table-only: the prose introducing and interpreting each moved
figure/table was not shortened (out of scope for the cuts as specified,
and T9 closed without a rewrite pass), so it remains at full length in the
conference main text. Reaching 9 pages needs a follow-on decision — which
Results subsections or prose blocks to further cut or summarize — that is
new editorial scope beyond this task's specified list and was not
attempted unilaterally. **Next atomic action for whoever picks this up:
get the user's decision on further cuts (or acceptance of the current
~21-page state as the conference derivative), then either extend the
`\ifconfcut` macros already in place or close T5 as "infrastructure
delivered, further compression deferred."**

### T6 — Final claim/evidence audit and closeout (M, Sonnet)

1. Build the claim→evidence map in `audit/MRP_7_paper_synthesis.md`: every
   quantitative sentence in Abstract, Introduction, 4.7, 4.12, Conclusion →
   table/figure/audit line. Spot-checked 2026-09-08: all Table 2 numbers
   quoted in 4.3–4.5 match `tables/sd_grid_final_matrix.tex`; keep it that
   way after T1/T5.
2. Verify the nonclaims list (no subquadratic, no b0≡token, no universal
   superiority, no AR specialization, no sparse top-k benefit, MRP-5 not run)
   appears in Abstract/Intro, 4.12, Conclusion, Appendix B limitations, and
   the checklist.
3. Final build from a clean directory (`latexmk -C` first), record page
   count, PDF sha256, and the compile log path in the audit; regenerate the
   Overleaf-ready folder listing.
4. Optional for the upload copy only: strip `\iffalse … \fi` blocks with a
   script into `out/final_paper_bundle/overleaf_upload/`; the tracked master
   keeps them.
5. Update the status blocks of this file and
   `docs/agent_plans/mrp7a_legacy_paper_content_deprecation.md`; write the
   tracker handoff (program state: MRP-7A DONE, MRP-7 DONE or DONE-pending-
   MRP-5); ask the user before committing/pushing.

## Definition Of Done (program-level, from the main plan)

1–4 closed by MRP-1/2/3/LCA (MRP-5 explicitly labeled follow-up);
5 (claims ↔ evidence) by T6; 6 (appendix defines the executed model, complete
proofs) by T2 + existing Appendix B; 7 (legacy removed/historical) by T1;
8 (clean compile + manifest with digests) by T0/T4/T6. Length compliance (F1)
is an additional submission requirement resolved by T5. T7/T8 are not in the
program DoD but are the cheapest available strengthening of item 5: they
turn the memory theorem and the allocation theorem from qualitative
paragraphs into measured tables, using only artifacts that already exist.

Original order: T0 → T1 → T3 → T7 → T2 → T8 → T10 → T4 → T9 → T5 → T6.
As of 2026-09-09, T0, T1, T2, T3a, T3b, T4, T7, T8, T9, T10.3 are done (T9
closed by user decision after sampling found the narrative already close to
the brief's target; see its status note); T5's `\ifconfcut` infrastructure
and its specified cut map are DONE and verified, but the derived
conference build is ~21 content pages, not literally 9 (see T5's status
note) pending a user decision on further cuts. Remaining: **T6**, plus
T5's optional further-compression follow-on and T10.1–2 at any point.

## Durable Handoff

Status: ACTIVE.  Executed so far: T0, T1, T3b, T7, T4 (committed), T9
(narrative half closed by user decision, no edits), and T5 (infrastructure
+ specified cut map, uncommitted) — all 2026-09-09, Sonnet 5; T2, T8,
T10.3 and the theory half of T9 (2026-09-09, Fable 5.1); T3a, the Section
3.2 task diagrams and the architecture figure (2026-09-09, Opus 5).
Remaining: **T6** (final claim/evidence audit and closeout), a pending
user decision on whether/how to compress the T5 conference build further
toward the literal 9-page target, and optionally T10.1–2.

Build state: master (`example_paper.tex`) — 62 pages, 0 undefined
citations/references, 0 overfull boxes, 0 TeX errors, byte-identical to
the pre-T5 build.  Conference (`example_paper_conference.tex`, new) — 59
total pages, ~21 content pages before References, 0 undefined, 0 overfull,
0 TeX errors.  `tests/theory/test_mrp6e_observable_laws.py` 11/11 and
`tests/theory/test_mrp6b_memory_frontier.py` pass (re-verified after T4;
T5 touched no theory content, only moved existing floats/tables, so not
re-run after T5, but the master's byte-identical rebuild is itself
evidence nothing broke).

Last completed action (2026-09-09, Sonnet 5): T4 committed as `9c334d8`;
T9 committed as `9322e07` (no manuscript edits — see its status note); T5
is this session's work, uncommitted (see below).  T5 summary: built the
`\ifconfcut` infrastructure using one shared `paper_body.tex` input by both
`example_paper.tex` (`\confcutfalse`) and a new
`example_paper_conference.tex` (`\confcuttrue`), rather than the plan's
literal "split into `sections/*.tex`" (documented as a deliberate,
lower-risk substitute in the T5 audit entry); implemented the full cut map
as specified (Research History, Figures 2–4/7/8–9, the glossary table, the
LCA calibration cascade + Table 6, Table 8, the MQAR table replaced by two
sentences) into a new conference-only appendix, and wrote a condensed
~1-page Model Overview 3.1–3.2 for the conference main text; mapped the
plan's stale 2026-09-08 figure/table numbers to their current numbers via
the `.aux` file's `\newlabel` entries rather than guessing. Caught and
fixed two real bugs via direct build/render inspection: a duplicate-label
risk from the appendix calling the whole `\ModelOverviewFull` macro
(which would have re-defined Figure 1's label already used in the
conference main text) and three redundant `\subsection` wrapper headers in
the appendix (the moved macros already carry their own headers, so the
first attempt rendered doubled/empty headings like "E.2 Results Glossary"
immediately followed by "E.3 Results Glossary and Comparison Rules").
**Honest finding, not resolved unilaterally**: even after the full
specified cut map, the conference build is ~21 content pages, not 9 — the
cut list is figure/table-only, and the prose introducing/interpreting each
moved item was not shortened (out of scope for this task as specified, and
T9 closed without a rewrite pass). Reaching 9 pages needs new
editorial-scope decisions (which additional Results subsections or prose
to cut/summarize) that were not authorized and were not attempted; this is
reported to the user rather than improvised.

Files changed (T5, uncommitted): `out/final_paper_bundle/overleaf_ready/example_paper.tex`
(rewritten as a thin preamble+toggle wrapper, force-add already tracked),
`out/final_paper_bundle/overleaf_ready/paper_body.tex` (new, the shared
document body, force-added), `out/final_paper_bundle/overleaf_ready/example_paper_conference.tex`
(new, force-added), plus `audit/MRP_7_paper_synthesis.md` and this file.

Commands/tests and outcomes: extracted and sanity-checked every movable
content range with a Python script before touching the live file; rebuilt
the master immediately after the mechanical (no-content-change) split to
confirm byte-identical output before proceeding to content cuts; built the
conference version, found and fixed the two bugs above via direct
rendering, rebuilt both: master `bash scripts/compile_paper_bundle.sh
"$PWD" example_paper.tex` — BUILD SUCCEEDED, 62 pages, 0/0/0, byte-count
unchanged; conference `bash scripts/compile_paper_bundle.sh "$PWD"
example_paper_conference.tex` — BUILD SUCCEEDED, 59 pages, 0/0/0. Rendered
and visually inspected: the condensed Model Overview page, the appendix's
first several subsections (headers now correct, single, sequential), the
main-text page discussing Figures 8/9 (confirming `\ref` correctly follows
a figure to wherever it renders in that build), and the conference-mode
MQAR two-sentence replacement (correctly cross-references the renumbered
appendix table).

Artifacts and digests: master compile log
`out/final_paper_bundle/checks/compile_logs/run_S4vTG5/`; conference
compile log `out/final_paper_bundle/checks/compile_logs/run_d2GEgg/`.

Host/PID/log/ETA: no host work; Lizmark reachable as `ssh lizmark` from
blue-demon (key auth).

Decision or gate result: closeout is unblocked for T6; the T5
long-form/conference split exists and both build cleanly, but reaching the
literal 9-page conference target needs a user decision on further cuts
(open, not gating T6); T10 step 4 (any rerun) remains user-gated; the
anonymized-repository release decision behind checklist Q5/Q13 has still
not been made (both remain `\answerNo{}`).  T5's changes are uncommitted
pending user approval; T0/T1/T3b/T4/T7/T9 are already committed
(`88f7f0e`, `47237a0`, `19f743e`, `9c334d8`, `9322e07`).

Known incident or limitation: `out/` is gitignored, so the restored T4
provenance files under `out/` remain reproducible-but-untracked (only
their `docs/` copies are tracked). F8.2's "eight islands with L≥1024"
claim in the T7 audit log appears to be an off-by-one in that frozen
finding's prose (not corrected there, since F8 is a historical record).
Plan/audit page-number references pinned to the 2026-09-08 build are stale
after T1/T7/T4/T5's page-count changes; always relocate a figure/table by
caption-text search or the `.aux` file's `\newlabel` entries rather than
trusting an old page/figure number. The conference build's ~21
content-page count is itself a durable fact to carry forward, not a bug to
silently "fix" by improvised further cutting.

Next atomic action: T6 (final claim/evidence audit and closeout) can
proceed now; separately, ask the user whether to (a) accept the ~21-page
conference derivative as delivered, (b) authorize a follow-on session to
draft additional prose cuts toward literally 9 pages (a new editorial-scope
decision), or (c) drop the literal page target and keep the conference
build as an appendix-trimmed "extended abstract plus full appendix"
artifact.

Inputs required for that action: user approval before each commit; a
decision on T5's further-compression question above before any more work
is done on the conference build specifically (T6 does not depend on this).
