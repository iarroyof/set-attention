# 05b — Figure Audit (F2 and F1) — faithfulness + visual review

**Authorship:** main agent, `sol-max` reviewer role under
`.paper-edit/MODEL-POLICY-AMENDMENT.md` (author directive 2026-09-16; OpenAI credits
exhausted; explicit recorded substitution). Producers: `k3-max` coder subagent
(write_matrix_delta_figure; fig_model_overview.tex), compiled with Docker
`texlive/texlive:latest` (pdflatex, exit 0, 0 overfull boxes, 1 page each).

**Verdict: APPROVE (both figures), after one repaired defect.**

## F2 — `fig_sd_matrix_delta.pdf` (from `write_matrix_delta_figure`, cells.tsv only)

**APPROVE.** Verified against the AD-4/FD-2 spec (04b §5, 04e §A.8, A5 amendment) and
against the data:

- Grid: rows L ∈ {512,1024,2048,3584,4096}; column groups b0…b100 as B3-left/B4-right
  pairs; no token column; no B16 row; batch never a row. ✓
- Sign convention: both panels set−token ("ΔPPL = PPL(set) − PPL(token)",
  "ΔGiB = peak GiB(set) − peak GiB(token)"); negative/teal = favors set in both. ✓
  (Repairs the old operating-regime map's mixed convention.)
- Spot-checked cells against `tab_paired_b25_token.tsv` and cells.tsv: b25 ΔPPL −104
  (L512/B3), −89 (L512/B4), −45 (L4096/B3), −52 (L3584/B3) ✓; b25 ΔGiB +0.08 (L512/B3,
  memory slightly higher than token — consistent with the PPL-only qualification of the
  paired register), −0.50 (L2048/B4), −2.53 (L4096/B3) ✓; b100 saturates at +508 PPL
  without washing out the interior range ✓.
- L4096/B4 row: b50/b75/b100 absolute values on neutral gray (PPL only in panel (a):
  893/977/1268; peak GiB only in panel (b): 40.4/35.3/28.5 — 41387/1024 = 40.42 exact
  conversion ✓); b0/b25 marked "exceeds memory"; in-figure note names the missing token
  control; nothing imputed or difference-colored. ✓
- Color: one shared binned diverging scale per panel (B3/B4 share), symmetric bins near
  zero (±15 PPL / ±0.25 GiB), saturated extremes, bin edges declared on horizontal
  full-width colorbars; no asymmetric whitespace. ✓
- Units in panel titles; fonts `\scriptsize` (≈6.8 pt at \textwidth) ≥ 6 pt. ✓
- Means only in cells; the N-F3 register (3/10–1/10–6, post-A5) and the four headline
  configurations are caption/prose material for Phase 4 — correctly absent from the
  figure per spec.

## F1 — `fig_model_overview.pdf` (derived from docs/*.tikz.tex; originals untouched)

**APPROVE after repair.** Initial audit found one faithfulness defect; repaired and
re-audited.

- Panel (a): token attention "reads the prefix through position t (current token
  included)" ✓ (03b §5 condition); two non-crossing fine/coarse lanes; "exact dense
  contextualization within each bank"; "group-local routing; probability-weighted
  readback"; "concatenated"; thin rail labeled "current token + position only" entering
  the final sum — does not resemble a contextual token-attention bypass ✓.
- Panel (b): local = "up to two recent endpoints per resolution group" (per group ✓,
  old atom shown with dotted exclusion stub); global = "every sealed past atom is
  eligible"; note "eligibility is neither surviving top-k nor nonzero routing mass" ✓.
- Panel (c): distinguishes "supervised during training" (next token / synthetic
  key–value recall (MQAR) / count bucket) from "post-hoc evaluation only" (natural
  repeated-bigram AR = NLL partition of trained LM logits, not a separately trained
  task) ✓.
- **Defect found and repaired (2026-09-16):** the supervised card was initially titled
  "repeated-bigram target" while describing the synthetic key–value recall task
  (MQAR) — under the "supervised during training" heading that title conflated the
  post-hoc repeated-bigram evaluation with a supervised task (03b §5 condition).
  Repaired to "synthetic key–value recall (MQAR)"; re-audited visually: no new
  overlaps, panel (c) post-hoc card untouched, identical natural dimensions, fonts ≥6 pt
  at print scale. ✓
- No mathematical notation in the figure (notation-free per spec); the NC-29 clause
  ("'local' refers to token-to-atom readback; the set stacks are globally causal") and
  the label `fig:model-overview` belong to the Phase-4 caption, not the asset. ✓
- Residual note (accepted): printed height ≈5.1 cm vs the 4–5 cm band; fonts stay ≥6 pt
  and legibility is preserved; the authorized fallback (drop panel (c)) remains
  available if page pressure requires it.

## Gate

04f step 5 complete: both figures produced and audited; the single rejection looped
through one repair + re-audit and closed. Phase 4 (04f step 6) is unblocked on the
figure side. Pre-Phase-4 mandatory verifications remain: complete interval rescan and
complete `\ref` scan (03c-repair §5.3).
