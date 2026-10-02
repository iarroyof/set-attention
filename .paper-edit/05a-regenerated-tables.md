# 05a — Regenerated tables (FD-6 / amendment A5): Student-t 95% CIs over seeds

Date: 2026-09-16. Executed under 04f step 4 as authorized by
`.paper-edit/04g-approved-manifest-v3.md` (APPROVED, post-repair) and repair conditions
9–13 of 03c-repair §5. Regeneration performed from the raw per-seed CSVs
(`out/paper_mechanisms/sd_grid_seeded_v1/`) via the existing `load_seed_rows` path —
no half-width was rescaled from rounded values.

## Convention and critical values

- Old convention (cells under regeneration): normal approximation `1.96·sd/√n`
  (shared helper `mean_ci95`, `scripts/build_mrp1_extra_tables.py:80–92` — **byte-untouched**).
- New convention: Student-t, half-width = `t_{0.975,n−1}·sd/√n`, sd = sample SD (n−1
  denominator), n = number of applied seeds (n=5 in every regenerated cell).
- New local helper `mean_ci95_t` (`scripts/build_mrp1_extra_tables.py`, added directly
  after `mean_ci95`) with df-correct critical values tabulated in `T95_BY_N`:

  | n | df=n−1 | t_{0.975,n−1} |
  |---|--------|----------------|
  | 2 | 1 | 12.706 |
  | 3 | 2 | 4.303 |
  | 4 | 3 | 3.182 |
  | 5 | 4 | 2.776 |
  | 6 | 5 | 2.571 |
  | 7 | 6 | 2.447 |
  | 8 | 7 | 2.365 |
  | 9 | 8 | 2.306 |
  | 10 | 9 | 2.262 |

  n=2..5 match the repo precedent `T95` in
  `scripts/summarize_sd_grid_seeded_partial.py:34`. scipy is not installed for
  `/usr/bin/python3`, and the script is intentionally stdlib-only, so the table is
  explicit; `mean_ci95_t` raises `ValueError` for n>10 (never triggered: all cells
  here have n=5).
- Only the two authorized writers switched helpers: `table_paired_b25_token`
  (ΔPPL and ΔVRAM calls) and `table_route_removal_nats` (fine and coarse calls).
  No other writer uses `mean_ci95`/`mean_ci95_t` (grep-verified).

## Files modified

1. `scripts/build_mrp1_extra_tables.py` — new local `mean_ci95_t` + `T95_BY_N`;
   four call sites switched in the two authorized writers; three caption updates.
2. `out/final_paper_bundle/overleaf_ready/tables/paired_b25_token.tex` — regenerated.
3. `out/final_paper_bundle/overleaf_ready/tables/route_removal_nats.tex` — regenerated.
4. `out/final_paper_bundle/overleaf_ready/tables/allocation_premise.tex` — caption-only
   (condition 13: "one confidence interval" → "one Student-t 95\% interval over the
   five seeds" for the L2048/B3 near-violation). No numbers recomputed (table has no CIs);
   its TSV is byte-identical.
5. `out/paper_integrated_evidence/checks/tab_paired_b25_token.tsv` — regenerated.
6. `out/paper_integrated_evidence/checks/tab_route_removal_nats.tsv` — regenerated.

Byte-identity check (sha256 before/after over all 13 `tables/*.tex` + all 9
`checks/tab_*.tsv` the script family owns): every other output is **unchanged**
(`vram_quadratic_law`, `vram_bank_steps`, `pareto_fronts`, `two_candidate_routing`,
`ar_decomposition`, `lca_quadratic_share`, plus the non-script `lca_frontier`,
`lca_calibration_probes`, `sd_grid_compact_frontier`, `sd_grid_final_matrix`, and
`tab_allocation_premise.tsv`). Untouched per instructions:
`example_paper*.tex`, `paper_body.tex`, `.paper-edit/paper_9p.tex` (source and
paper_9p both still SHA-256 `93d35398…3155`). No git commits made.

## Table 1 — `tab:paired-b25-token` (paired b25−token, ΔPPL), old vs new

n=5 shared applied seeds in every row; means unchanged (same raw data); half-width
old = 1.96·sd/√n, new = 2.776·sd/√n. "favors" recomputed from the new interval.

| L/B | n | old mean | old hw (1.96) | new mean | new hw (t) | old favors | new favors |
|-----|---|----------|---------------|----------|------------|------------|------------|
| 512/3 | 5 | −104.35 | 20.57 | −104.35 | 29.14 | b25 | b25 |
| 512/4 | 5 | −88.60 | 35.79 | −88.60 | 50.70 | b25 | b25 |
| 512/16 | 5 | +46.07 | 17.22 | +46.07 | 24.39 | token | token |
| 1024/3 | 5 | −18.87 | 42.63 | −18.87 | 60.38 | neither | neither |
| 1024/4 | 5 | +39.42 | 60.02 | +39.42 | 85.01 | neither | neither |
| 2048/3 | 5 | −2.34 | 33.11 | −2.34 | 46.90 | neither | neither |
| 2048/4 | 5 | −26.47 | 33.97 | −26.47 | 48.11 | neither | neither |
| 3584/3 | 5 | −51.81 | 38.80 | −51.81 | 54.95 | b25 | **neither** (authorized N-F3 weakening) |
| 3584/4 | 5 | −20.92 | 31.25 | −20.92 | 44.27 | neither | neither |
| 4096/3 | 5 | −44.67 | 31.06 | −44.67 | 43.99 | b25 | b25 |

ΔVRAM half-widths are 0 in all rows (seed-invariant peaks); convention switch has no
effect there. Caption now states the Student-t convention
(`t_{0.975,4}=2.776·sd/√n` over the five shared seeds) and no longer claims to match
the `ci95`/1.96 convention of `cells.tsv`/`pairwise.tsv`.

Zero-crossing register — old: 5/10 exclude (b25: 512/3, 512/4, 3584/3, 4096/3;
token: 512/16), 5/10 overlap. New: **3/10 b25 (512/3, 512/4,
4096/3), 1/10 token (512/16), 6/10 overlap** — the authorized N-F3 state; the only
classification change is L3584/B3 (excludes→overlaps).

## Table 2 — `tab:route-removal-nats`, old vs new

n=5 per cell; means unchanged; old hw = 1.96·sd/√n, new hw = 2.776·sd/√n
(fine = fine-removal nats, coarse = coarse-removal nats). excl = interval excludes
zero; zero = interval contains zero.

| L/B | row | dir | n | old mean | old hw | new mean | new hw | old class | new class | change |
|-----|-----|-----|---|----------|--------|----------|--------|-----------|-----------|--------|
| 512/3 | b0 | fine | 5 | +3.902 | 0.054 | +3.902 | 0.077 | excl | excl | same |
| 512/3 | b25 | fine | 5 | +3.075 | 0.118 | +3.075 | 0.167 | excl | excl | same |
| 512/3 | b25 | coarse | 5 | −0.089 | 0.054 | −0.089 | 0.076 | excl | excl | same |
| 512/3 | b50 | fine | 5 | +2.413 | 0.104 | +2.413 | 0.147 | excl | excl | same |
| 512/3 | b50 | coarse | 5 | +0.205 | 0.067 | +0.205 | 0.094 | excl | excl | same |
| 512/3 | b75 | fine | 5 | +1.235 | 0.041 | +1.235 | 0.058 | excl | excl | same |
| 512/3 | b75 | coarse | 5 | +1.148 | 0.041 | +1.148 | 0.059 | excl | excl | same |
| 512/3 | b100 | coarse | 5 | +3.275 | 0.057 | +3.275 | 0.080 | excl | excl | same |
| 512/4 | b0 | fine | 5 | +3.957 | 0.058 | +3.957 | 0.081 | excl | excl | same |
| 512/4 | b25 | fine | 5 | +2.969 | 0.152 | +2.969 | 0.215 | excl | excl | same |
| 512/4 | b25 | coarse | 5 | −0.040 | 0.010 | −0.040 | 0.015 | excl | excl | same |
| 512/4 | b50 | fine | 5 | +2.317 | 0.070 | +2.317 | 0.100 | excl | excl | same |
| 512/4 | b50 | coarse | 5 | +0.194 | 0.070 | +0.194 | 0.099 | excl | excl | same |
| 512/4 | b75 | fine | 5 | +1.156 | 0.032 | +1.156 | 0.045 | excl | excl | same |
| 512/4 | b75 | coarse | 5 | +1.101 | 0.044 | +1.101 | 0.062 | excl | excl | same |
| 512/4 | b100 | coarse | 5 | +3.313 | 0.046 | +3.313 | 0.065 | excl | excl | same |
| 512/16 | b0 | fine | 5 | +4.225 | 0.033 | +4.225 | 0.047 | excl | excl | same |
| 512/16 | b25 | fine | 5 | +3.166 | 0.211 | +3.166 | 0.298 | excl | excl | same |
| 512/16 | b25 | coarse | 5 | +0.134 | 0.066 | +0.134 | 0.094 | excl | excl | same |
| 512/16 | b50 | fine | 5 | +2.355 | 0.064 | +2.355 | 0.091 | excl | excl | same |
| 512/16 | b50 | coarse | 5 | +0.570 | 0.035 | +0.570 | 0.049 | excl | excl | same |
| 512/16 | b75 | fine | 5 | +1.333 | 0.051 | +1.333 | 0.072 | excl | excl | same |
| 512/16 | b75 | coarse | 5 | +1.459 | 0.077 | +1.459 | 0.110 | excl | excl | same |
| 512/16 | b100 | coarse | 5 | +3.630 | 0.011 | +3.630 | 0.015 | excl | excl | same |
| 1024/3 | b0 | fine | 5 | +4.008 | 0.040 | +4.008 | 0.057 | excl | excl | same |
| 1024/3 | b25 | fine | 5 | +3.136 | 0.123 | +3.136 | 0.174 | excl | excl | same |
| 1024/3 | b25 | coarse | 5 | −0.042 | 0.019 | −0.042 | 0.026 | excl | excl | same |
| 1024/3 | b50 | fine | 5 | +2.144 | 0.067 | +2.144 | 0.095 | excl | excl | same |
| 1024/3 | b50 | coarse | 5 | +0.417 | 0.052 | +0.417 | 0.074 | excl | excl | same |
| 1024/3 | b75 | fine | 5 | +1.260 | 0.088 | +1.260 | 0.124 | excl | excl | same |
| 1024/3 | b75 | coarse | 5 | +1.217 | 0.137 | +1.217 | 0.194 | excl | excl | same |
| 1024/3 | b100 | coarse | 5 | +3.410 | 0.042 | +3.410 | 0.059 | excl | excl | same |
| 1024/4 | b0 | fine | 5 | +4.087 | 0.036 | +4.087 | 0.051 | excl | excl | same |
| 1024/4 | b25 | fine | 5 | +3.209 | 0.147 | +3.209 | 0.208 | excl | excl | same |
| 1024/4 | b25 | coarse | 5 | +0.009 | 0.020 | +0.009 | 0.029 | zero | zero | same |
| 1024/4 | b50 | fine | 5 | +2.188 | 0.106 | +2.188 | 0.150 | excl | excl | same |
| 1024/4 | b50 | coarse | 5 | +0.544 | 0.072 | +0.544 | 0.102 | excl | excl | same |
| 1024/4 | b75 | fine | 5 | +1.311 | 0.056 | +1.311 | 0.079 | excl | excl | same |
| 1024/4 | b75 | coarse | 5 | +1.383 | 0.109 | +1.383 | 0.155 | excl | excl | same |
| 1024/4 | b100 | coarse | 5 | +3.473 | 0.023 | +3.473 | 0.033 | excl | excl | same |
| 2048/3 | b0 | fine | 5 | +4.106 | 0.025 | +4.106 | 0.035 | excl | excl | same |
| 2048/3 | b25 | fine | 5 | +3.181 | 0.223 | +3.181 | 0.315 | excl | excl | same |
| 2048/3 | b25 | coarse | 5 | +0.020 | 0.090 | +0.020 | 0.127 | zero | zero | same |
| 2048/3 | b50 | fine | 5 | +1.944 | 0.084 | +1.944 | 0.118 | excl | excl | same |
| 2048/3 | b50 | coarse | 5 | +0.682 | 0.144 | +0.682 | 0.205 | excl | excl | same |
| 2048/3 | b75 | fine | 5 | +1.164 | 0.068 | +1.164 | 0.097 | excl | excl | same |
| 2048/3 | b75 | coarse | 5 | +1.477 | 0.104 | +1.477 | 0.148 | excl | excl | same |
| 2048/3 | b100 | coarse | 5 | +3.562 | 0.048 | +3.562 | 0.068 | excl | excl | same |
| 2048/4 | b0 | fine | 5 | +4.147 | 0.031 | +4.147 | 0.044 | excl | excl | same |
| 2048/4 | b25 | fine | 5 | +3.158 | 0.207 | +3.158 | 0.294 | excl | excl | same |
| 2048/4 | b25 | coarse | 5 | +0.113 | 0.072 | +0.113 | 0.102 | excl | excl | same |
| 2048/4 | b50 | fine | 5 | +1.999 | 0.097 | +1.999 | 0.138 | excl | excl | same |
| 2048/4 | b50 | coarse | 5 | +0.814 | 0.133 | +0.814 | 0.188 | excl | excl | same |
| 2048/4 | b75 | fine | 5 | +1.222 | 0.063 | +1.222 | 0.089 | excl | excl | same |
| 2048/4 | b75 | coarse | 5 | +1.556 | 0.103 | +1.556 | 0.145 | excl | excl | same |
| 2048/4 | b100 | coarse | 5 | +3.598 | 0.042 | +3.598 | 0.060 | excl | excl | same |
| 3584/3 | b0 | fine | 5 | +4.205 | 0.038 | +4.205 | 0.053 | excl | excl | same |
| 3584/3 | b25 | fine | 5 | +2.933 | 0.137 | +2.933 | 0.194 | excl | excl | same |
| 3584/3 | b25 | coarse | 5 | +0.269 | 0.085 | +0.269 | 0.120 | excl | excl | same |
| 3584/3 | b50 | fine | 5 | +2.098 | 0.075 | +2.098 | 0.106 | excl | excl | same |
| 3584/3 | b50 | coarse | 5 | +0.789 | 0.081 | +0.789 | 0.115 | excl | excl | same |
| 3584/3 | b75 | fine | 5 | +1.124 | 0.060 | +1.124 | 0.085 | excl | excl | same |
| 3584/3 | b75 | coarse | 5 | +1.819 | 0.092 | +1.819 | 0.130 | excl | excl | same |
| 3584/3 | b100 | coarse | 5 | +3.671 | 0.038 | +3.671 | 0.054 | excl | excl | same |
| 3584/4 | b0 | fine | 5 | +4.248 | 0.041 | +4.248 | 0.058 | excl | excl | same |
| 3584/4 | b25 | fine | 5 | +2.917 | 0.114 | +2.917 | 0.161 | excl | excl | same |
| 3584/4 | b25 | coarse | 5 | +0.300 | 0.077 | +0.300 | 0.109 | excl | excl | same |
| 3584/4 | b50 | fine | 5 | +2.064 | 0.055 | +2.064 | 0.077 | excl | excl | same |
| 3584/4 | b50 | coarse | 5 | +0.859 | 0.044 | +0.859 | 0.063 | excl | excl | same |
| 3584/4 | b75 | fine | 5 | +1.083 | 0.051 | +1.083 | 0.072 | excl | excl | same |
| 3584/4 | b75 | coarse | 5 | +1.895 | 0.089 | +1.895 | 0.126 | excl | excl | same |
| 3584/4 | b100 | coarse | 5 | +3.726 | 0.037 | +3.726 | 0.053 | excl | excl | same |
| 4096/3 | b0 | fine | 5 | +4.244 | 0.033 | +4.244 | 0.047 | excl | excl | same |
| 4096/3 | b25 | fine | 5 | +3.035 | 0.091 | +3.035 | 0.128 | excl | excl | same |
| 4096/3 | b25 | coarse | 5 | +0.242 | 0.038 | +0.242 | 0.054 | excl | excl | same |
| 4096/3 | b50 | fine | 5 | +2.067 | 0.026 | +2.067 | 0.037 | excl | excl | same |
| 4096/3 | b50 | coarse | 5 | +0.849 | 0.066 | +0.849 | 0.094 | excl | excl | same |
| 4096/3 | b75 | fine | 5 | +1.116 | 0.069 | +1.116 | 0.097 | excl | excl | same |
| 4096/3 | b75 | coarse | 5 | +1.835 | 0.091 | +1.835 | 0.129 | excl | excl | same |
| 4096/3 | b100 | coarse | 5 | +3.686 | 0.022 | +3.686 | 0.031 | excl | excl | same |
| 4096/4 | b50 | fine | 5 | +2.029 | 0.028 | +2.029 | 0.039 | excl | excl | same |
| 4096/4 | b50 | coarse | 5 | +0.935 | 0.060 | +0.935 | 0.086 | excl | excl | same |
| 4096/4 | b75 | fine | 5 | +1.068 | 0.058 | +1.068 | 0.083 | excl | excl | same |
| 4096/4 | b75 | coarse | 5 | +1.919 | 0.098 | +1.919 | 0.139 | excl | excl | same |
| 4096/4 | b100 | coarse | 5 | +3.726 | 0.023 | +3.726 | 0.033 | excl | excl | same |

Zero-crossing register — old: exactly 2 cells contain zero (b25 coarse L1024/B4,
L2048/B3). New: **exactly the same 2 cells** (computed dynamically into the caption:
"Exactly 2 cells have an interval containing zero (1024/4 b25 coarse-removal; 2048/3
b25 coarse-removal)"). No cell changed classification.

## Gate (mandatory, 04f step 4 / 03c-repair §5) — **PASS**

All gate values below recomputed at full precision from the raw per-seed CSVs with
the new helper (n=5, t_{0.975,4}=2.776).

**(a) paired b25−token register — PASS.**
- Exactly 3/10 exclude zero favoring b25: L512/B3 [−133.4838, −75.2063],
  L512/B4 [−139.3006, −37.9076], L4096/B3 [−88.6561, **−0.6838**] — the L4096/B3
  margin over zero is 0.68 PPL, upper endpoint −0.6838 (gate: ≈−0.68). ✓
- Exactly 1/10 favors token: L512/B16 [+21.6804, +70.4588]. ✓
- Exactly 6/10 overlap: L1024/B3, L1024/B4, L2048/B3, L2048/B4, L3584/B3, L3584/B4. ✓
- L3584/B3 overlaps with [−106.7601, +3.1371] (gate: ≈[−106.76, +3.14]). ✓

**(b) route-removal — PASS.**
- Zero-containing cells: exactly b25 coarse at L1024/B4 ([−0.019172, +0.037966])
  and L2048/B3 ([−0.107222, +0.146471]) — count 2, matches caption. ✓
- Borderline b25 coarse L512/B3 still excludes from above: upper endpoint
  **−0.012498** (gate: ≈−0.0125). ✓
- Borderline b25 coarse L2048/B4 still excludes from below: lower endpoint
  **+0.010263** (gate: ≈+0.0110; third decimal moved by raw recomputation, sign of
  exclusion unchanged, as the gate allows). ✓
- No flips anywhere in the 96-cell table. ✓

**(c) no other conclusion change — PASS.** The only classification change in either
table is L3584/B3 paired (excludes→overlaps), which is precisely the authorized
N-F3 weakening named in the manifest gate. All other 9 paired rows and all 96
route-removal cells keep their old sign/zero-crossing class.

## Structural verification

`git diff` on the three regenerated `.tex` files shows identical LaTeX structure
(same `table` environments, `tabular` column specs, `\label`s, headers): only CI
half-width numbers, the paired `favors` entry for L3584/B3, and caption text
changed. Old convention phrases removed from both regenerated captions; the
allocation-premise caption now names the Student-t 95% interval over the five seeds.
Script syntax validated with `ast.parse`; regeneration ran cleanly with
`/usr/bin/python3` (stdlib only; no CLI args — `main()` rebuilds all nine tables,
and all non-target outputs verified byte-identical via sha256 before/after).
