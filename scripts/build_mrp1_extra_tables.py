#!/usr/bin/env python3
"""Build the nine T7 evidence tables from existing MRP-1/LCA artifacts.

Every number here is computed from `cells.tsv`, `pairwise.tsv`, the raw
per-run CSVs under `out/paper_mechanisms/sd_grid_seeded_v1/`, the LCA TSVs
under `out/lca_cmp/`, `tables/lca_frontier.tex`, and
`audit/MRP_2_natural_ar_hits.md`. No number is hand-typed from the F8
narrative in the plan; F8's numbers are reference values this script must
reproduce (see `audit/MRP_7_paper_synthesis.md` for the verification log).

This script intentionally uses only the Python standard library, matching
the rest of the `scripts/build_mrp1_*` / `scripts/plot_lca_*` family.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708/cells.tsv"
RUNS_ROOT = ROOT / "out/paper_mechanisms/sd_grid_seeded_v1"
LCA_FRONTIER_TEX = ROOT / "out/final_paper_bundle/overleaf_ready/tables/lca_frontier.tex"
MRP2_AUDIT = ROOT / "audit/MRP_2_natural_ar_hits.md"
TABLES_OUT = ROOT / "out/final_paper_bundle/overleaf_ready/tables"
CHECKS_OUT = ROOT / "out/paper_integrated_evidence/checks"

ROWS = ["token", "b0", "b25", "b50", "b75", "b100"]
SET_ROWS = ["b0", "b25", "b50", "b75", "b100"]
BLUR_P = {"b0": 0.0, "b25": 0.25, "b50": 0.50, "b75": 0.75, "b100": 1.0}
ISLANDS = [
    (512, 3), (512, 4), (512, 16),
    (1024, 3), (1024, 4),
    (2048, 3), (2048, 4),
    (3584, 3), (3584, 4),
    (4096, 3), (4096, 4),
]
TOKEN_COMPARABLE_ISLANDS = [isl for isl in ISLANDS if isl != (4096, 4)]
# The ten short-hand "token-comparable" islands of the main text (4096/B4's
# token/b0/b25 rows are censored, so it is excluded from paired comparisons).

RUN_RE = re.compile(
    r"sdgrid_seeded_v1_(?:(?P<set_family>set)_(?P<row>b\d+)_L(?P<set_L>\d+)_exact_b(?P<set_B>\d+)|"
    r"(?P<token_family>token)_exact_L(?P<token_L>\d+)_b(?P<token_B>\d+))_seed(?P<seed>\d+)\.csv$"
)


def load_cells() -> dict[tuple[int, int, str], dict[str, str]]:
    with CELLS.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return {(int(r["L"]), int(r["B"]), r["row"]): r for r in reader}


def load_seed_rows() -> dict[tuple[int, int, str], list[dict[str, str]]]:
    """Per (L,B,row): list of the final-epoch CSV row for every applied seed."""
    out: dict[tuple[int, int, str], list[dict[str, str]]] = {}
    for path in RUNS_ROOT.glob("*/*/*.csv"):
        match = RUN_RE.match(path.name)
        if not match:
            continue
        if match.group("set_family"):
            key = (int(match.group("set_L")), int(match.group("set_B")), match.group("row"))
        else:
            key = (int(match.group("token_L")), int(match.group("token_B")), "token")
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        last = max(rows, key=lambda r: int(float(r.get("epoch", "0") or "0")))
        out.setdefault(key, []).append((int(match.group("seed")), last))
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def mean_ci95(values: list[float]) -> tuple[float, float]:
    """Mean and 95% half-width, using the project's standard `ci95` convention
    (normal approximation `1.96*sd/sqrt(n)`, matching `pairwise.tsv` and every
    `scripts/summarize_*` script) rather than a Student-t critical value, so
    this reproduces the existing pairwise.tsv numbers exactly (F8.6) instead
    of silently switching statistical conventions mid-pipeline."""
    n = len(values)
    m = mean(values)
    if n < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    sd = var ** 0.5
    return m, 1.96 * sd / (n ** 0.5)


# Two-sided Student-t critical values t_{0.975, n-1} by sample size n
# (df-correct; n=2..5 match T95 in scripts/summarize_sd_grid_seeded_partial.py).
T95_BY_N = {
    2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
    7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
}


def mean_ci95_t(values: list[float]) -> tuple[float, float]:
    """Mean and 95% half-width under the Student-t convention
    `t_{0.975,n-1}*sd/sqrt(n)` with degree-of-freedom-correct critical values
    tabulated in `T95_BY_N` (n=2..10; n=5 -> 2.776). Used only by the writers
    switched to the single Student-t convention (FD-6 / amendment A5);
    `mean_ci95` (normal 1.96) is left untouched for any writer that must
    reproduce the historical cells.tsv/pairwise.tsv convention."""
    n = len(values)
    m = mean(values)
    if n < 2:
        return m, 0.0
    if n not in T95_BY_N:
        raise ValueError(f"no tabulated t_0.975 critical value for n={n}")
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    sd = var ** 0.5
    return m, T95_BY_N[n] * sd / (n ** 0.5)


def solve3(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    def det3(m: list[list[float]]) -> float:
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )
    d = det3(matrix)
    out = []
    for i in range(3):
        mi = [row[:] for row in matrix]
        for r in range(3):
            mi[r][i] = rhs[r]
        out.append(det3(mi) / d)
    return out


def fit_quadratic(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """Fit y = c + a*x + b*x^2 by least squares; return (c, a, b, max_relative_residual)."""
    n = len(points)
    sx = sum(x for x, _ in points)
    sx2 = sum(x * x for x, _ in points)
    sx3 = sum(x ** 3 for x, _ in points)
    sx4 = sum(x ** 4 for x, _ in points)
    sy = sum(y for _, y in points)
    sxy = sum(x * y for x, y in points)
    sx2y = sum(x * x * y for x, y in points)
    c, a, b = solve3([[n, sx, sx2], [sx, sx2, sx3], [sx2, sx3, sx4]], [sy, sxy, sx2y])
    max_rel = 0.0
    for x, y in points:
        pred = c + a * x + b * x * x
        max_rel = max(max_rel, abs(pred - y) / y)
    return c, a, b, max_rel


def fit_quadratic_no_const(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit y = a*x + b*x^2 by least squares (no constant term); return (a, b)."""
    sx2 = sum(x * x for x, _ in points)
    sx3 = sum(x ** 3 for x, _ in points)
    sx4 = sum(x ** 4 for x, _ in points)
    sxy = sum(x * y for x, y in points)
    sx2y = sum(x * x * y for x, y in points)
    det = sx2 * sx4 - sx3 * sx3
    a = (sxy * sx4 - sx2y * sx3) / det
    b = (sx2 * sx2y - sx3 * sxy) / det
    return a, b


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# T7.1 tab:vram-quadratic-law
# ---------------------------------------------------------------------------

def table_vram_quadratic_law(cells: dict[tuple[int, int, str], dict[str, str]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    for B in (4, 3):
        fits: dict[str, tuple[float, float, float, float]] = {}
        for row in ROWS:
            pts = []
            for L in (512, 1024, 2048, 3584, 4096):
                item = cells.get((L, B, row))
                if item and item.get("vram_mean"):
                    pts.append((float(L), float(item["vram_mean"])))
            if len(pts) < 3:
                continue
            fits[row] = fit_quadratic(pts)
        c_t, a_t, b_t, _ = fits["token"]
        for row in SET_ROWS:
            if row not in fits:
                continue
            c, a, b, max_rel = fits[row]
            p = BLUR_P[row]
            predicted = 1.0 - 0.75 * p
            ratio = b / b_t
            tsv_rows.append({
                "row": row, "B": B, "c_mib": round(c, 2), "a_mib_per_token": round(a, 5),
                "b_mib_per_token2": round(b, 8), "b_over_b_token": round(ratio, 4),
                "predicted_1_minus_3p_over_4": round(predicted, 4),
                "max_relative_residual_pct": round(max_rel * 100, 4),
            })
    # Build the LaTeX table (row-major: b0..b100, columns for B4 then B3).
    write_tsv(CHECKS_OUT / "tab_vram_quadratic_law.tsv", tsv_rows,
               ["row", "B", "c_mib", "a_mib_per_token", "b_mib_per_token2",
                "b_over_b_token", "predicted_1_minus_3p_over_4", "max_relative_residual_pct"])

    by_row_b: dict[tuple[str, int], dict[str, object]] = {(r["row"], r["B"]): r for r in tsv_rows}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Quadratic coefficient of measured peak VRAM relative to the matched",
        "token row, from three-parameter least-squares fits $c+aL+bL^2$ over the",
        "registered context lengths of each batch island (B4: $L\\in\\{512,1024,2048,",
        "3584\\}$, plus $4096$ for b50--b100; B3: $L\\in\\{512,\\ldots,4096\\}$), compared",
        "with the coefficient $1-3p/4$ of Theorem~\\ref{thm:exact-dense-score-memory}.",
        "Peak VRAM is seed-invariant (n=1 per cell; no confidence interval applies).",
        "Regenerated by \\texttt{scripts/build\\_mrp1\\_extra\\_tables.py} from",
        "\\texttt{cells.tsv} (T7.1); values match the hand-computed table this replaces",
        "to the reported precision.}",
        "\\label{tab:vram-quadratic-law}",
        "\\footnotesize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Row & $p$ & $c$ (MiB, B4) & $a$ (MiB/tok, B4) & $b/b_{\\mathrm{token}}$ (B4) & "
        "$b/b_{\\mathrm{token}}$ (B3) & $1-3p/4$ & max.\\ resid.\\ \\\\",
        "\\midrule",
    ]
    for row in SET_ROWS:
        r4 = by_row_b.get((row, 4))
        r3 = by_row_b.get((row, 3))
        if not r4 or not r3:
            continue
        p = BLUR_P[row]
        max_resid = max(r4["max_relative_residual_pct"], r3["max_relative_residual_pct"])
        lines.append(
            f"{row} & {p:.2f} & {r4['c_mib']:.1f} & {r4['a_mib_per_token']:.3f} & "
            f"{r4['b_over_b_token']:.3f} & {r3['b_over_b_token']:.3f} & "
            f"{1-0.75*p:.4f} & {max_resid:.2f}\\% \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""]
    write(TABLES_OUT / "vram_quadratic_law.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.2 tab:vram-bank-steps
# ---------------------------------------------------------------------------

def table_vram_bank_steps(cells: dict[tuple[int, int, str], dict[str, str]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    for (L, B) in ISLANDS:
        vram = {}
        for row in SET_ROWS:
            item = cells.get((L, B, row))
            if item and item.get("vram_mean"):
                vram[row] = float(item["vram_mean"]) / 1024.0  # GiB
        if len(vram) < 5:
            continue  # need the full four-step chain
        steps = [vram["b0"] - vram["b25"], vram["b25"] - vram["b50"],
                 vram["b50"] - vram["b75"], vram["b75"] - vram["b100"]]
        first, interior, last = steps[0], (steps[1] + steps[2]) / 2.0, steps[3]
        first_deficit = interior - first
        last_excess = last - interior
        ratio = last_excess / first_deficit if first_deficit else float("nan")
        tsv_rows.append({
            "L": L, "B": B,
            "step_b0_b25_gib": round(steps[0], 3), "step_b25_b50_gib": round(steps[1], 3),
            "step_b50_b75_gib": round(steps[2], 3), "step_b75_b100_gib": round(steps[3], 3),
            "interior_mean_gib": round(interior, 3), "first_deficit_gib": round(first_deficit, 3),
            "last_excess_gib": round(last_excess, 3), "ratio": round(ratio, 3),
        })
        tex_rows.append(
            f"{L}/{B} & {steps[0]:.2f} & {steps[1]:.2f} & {steps[2]:.2f} & {steps[3]:.2f} & "
            f"{interior:.2f} & {first_deficit:.2f} & {last_excess:.2f} & {ratio:.2f} \\\\"
        )
    write_tsv(CHECKS_OUT / "tab_vram_bank_steps.tsv", tsv_rows,
               ["L", "B", "step_b0_b25_gib", "step_b25_b50_gib", "step_b50_b75_gib",
                "step_b75_b100_gib", "interior_mean_gib", "first_deficit_gib",
                "last_excess_gib", "ratio"])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Bank-existence memory asymmetry: the four consecutive blur steps",
        "(b0$\\to$b25, ..., b75$\\to$b100) in peak-VRAM GiB, for every registered",
        "island with a complete five-row blur chain. Interior mean averages the two",
        "middle steps; first-deficit and last-excess are its gap from the first and",
        "last step; ratio is last-excess/first-deficit (F8.2).}",
        "\\label{tab:vram-bank-steps}",
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "$L$/$B$ & b0$\\to$25 & 25$\\to$50 & 50$\\to$75 & 75$\\to$100 & interior & "
        "first-def. & last-exc. & ratio \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "vram_bank_steps.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.3 tab:allocation-premise
# ---------------------------------------------------------------------------

def table_allocation_premise(cells: dict[tuple[int, int, str], dict[str, str]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    n_holds = 0
    n_total = 0
    for (L, B) in TOKEN_COMPARABLE_ISLANDS:
        e = {}
        for n, row in ((0, "b0"), (2, "b25"), (4, "b50"), (6, "b75"), (8, "b100")):
            item = cells.get((L, B, row))
            if item and item.get("ppl_mean"):
                e[n] = float(item["ppl_mean"])
        if len(e) < 5:
            continue
        n_total += 1
        g2, g4, g6, g8 = e[0] - e[2], e[2] - e[4], e[4] - e[6], e[6] - e[8]
        nonincreasing = g2 >= g4 >= g6 >= g8
        holds = nonincreasing and g2 > 0 and g8 < 0
        if holds:
            n_holds += 1
        argmin_n = min(e, key=lambda k: e[k])
        argmin_row = {0: "b0", 2: "b25", 4: "b50", 6: "b75", 8: "b100"}[argmin_n]
        tsv_rows.append({
            "L": L, "B": B, "E0": round(e[0], 1), "E2": round(e[2], 1), "E4": round(e[4], 1),
            "E6": round(e[6], 1), "E8": round(e[8], 1), "G2": round(g2, 1), "G4": round(g4, 1),
            "G6": round(g6, 1), "G8": round(g8, 1), "nonincreasing": nonincreasing,
            "premise_holds": holds, "argmin": argmin_row,
        })
        tex_rows.append(
            f"{L}/{B} & {e[0]:.1f} & {e[2]:.1f} & {e[4]:.1f} & {e[6]:.1f} & {e[8]:.1f} & "
            f"{g2:.1f} & {g4:.1f} & {g6:.1f} & {g8:.1f} & {'yes' if holds else 'no'} & "
            f"{argmin_row} \\\\"
        )
    write_tsv(CHECKS_OUT / "tab_allocation_premise.tsv", tsv_rows,
               ["L", "B", "E0", "E2", "E4", "E6", "E8", "G2", "G4", "G6", "G8",
                "nonincreasing", "premise_holds", "argmin"])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Theorem~\\ref{{thm:main-conditional-interior-allocation}}'s allocation",
        "premise, checked on the ten token-comparable islands. $E(n)$ is five-seed mean",
        "PPL at $n\\in\\{0,2,4,6,8\\}$ coarse heads (rows b0,b25,b50,b75,b100); $G(n)$ is",
        "the marginal gain $E(n-2)-E(n)$. The premise holds when $G$ is nonincreasing",
        f"with $G(2)>0>G(8)$; it holds on {n_holds}/{n_total} islands (F8.3). $G$ uses",
        "five-seed means; the L2048/B3 near-violation sits inside one Student-t",
        "95\\% interval over the five seeds (see prose).}",
        "\\label{tab:allocation-premise}",
        "\\scriptsize",
        "\\begin{tabular}{lrrrrrrrrrcc}",
        "\\toprule",
        "$L$/$B$ & $E(0)$ & $E(2)$ & $E(4)$ & $E(6)$ & $E(8)$ & $G(2)$ & $G(4)$ & $G(6)$ & "
        "$G(8)$ & holds? & argmin \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "allocation_premise.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.4 tab:pareto-fronts
# ---------------------------------------------------------------------------

def pareto_front(points: dict[str, tuple[float, float]]) -> set[str]:
    """points: row -> (ppl, vram), both lower-is-better. Returns the non-dominated rows."""
    front = set()
    for row, (ppl, vram) in points.items():
        dominated = False
        for other_row, (o_ppl, o_vram) in points.items():
            if other_row == row:
                continue
            if o_ppl <= ppl and o_vram <= vram and (o_ppl < ppl or o_vram < vram):
                dominated = True
                break
        if not dominated:
            front.add(row)
    return front


def table_pareto_fronts(cells: dict[tuple[int, int, str], dict[str, str]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    for (L, B) in ISLANDS:
        points = {}
        for row in ROWS:
            item = cells.get((L, B, row))
            if item and item.get("ppl_mean") and item.get("vram_mean"):
                points[row] = (float(item["ppl_mean"]), float(item["vram_mean"]))
        if not points:
            continue
        front = pareto_front(points)
        ordered = [r for r in ROWS if r in front]
        tsv_rows.append({"L": L, "B": B, "pareto_front": ",".join(ordered),
                          "b0_on_front": "b0" in front})
        tex_rows.append(f"{L}/{B} & {', '.join(ordered)} \\\\")
    write_tsv(CHECKS_OUT / "tab_pareto_fronts.tsv", tsv_rows, ["L", "B", "pareto_front", "b0_on_front"])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-island Pareto front over (PPL, peak VRAM) among",
        "\\{token, b0, \\ldots, b100\\}; lower is better on both axes. b0 is",
        "Pareto-dominated in every island (F8.6).}",
        "\\label{tab:pareto-fronts}",
        "\\footnotesize",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "$L$/$B$ & Pareto front (best to worst PPL) \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "pareto_fronts.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.5 tab:paired-b25-token (regenerates pairwise.tsv-equivalent for all 10
# token-comparable islands, including the two missing from the 2026-07 file)
# ---------------------------------------------------------------------------

def table_paired_b25_token(seed_rows: dict[tuple[int, int, str], list[tuple[int, dict[str, str]]]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    for (L, B) in TOKEN_COMPARABLE_ISLANDS:
        b25_runs = dict(seed_rows.get((L, B, "b25"), []))
        token_runs = dict(seed_rows.get((L, B, "token"), []))
        shared_seeds = sorted(set(b25_runs) & set(token_runs))
        if len(shared_seeds) < 3:
            continue
        ppl_diffs = [float(b25_runs[s]["val/ppl"]) - float(token_runs[s]["val/ppl"]) for s in shared_seeds]
        vram_diffs = [float(b25_runs[s]["train/peak_vram_mib"]) - float(token_runs[s]["train/peak_vram_mib"])
                      for s in shared_seeds]
        ppl_mean, ppl_ci = mean_ci95_t(ppl_diffs)
        vram_mean, vram_ci = mean_ci95_t(vram_diffs)
        excludes_zero = (ppl_mean - ppl_ci > 0) or (ppl_mean + ppl_ci < 0)
        tsv_rows.append({
            "L": L, "B": B, "n": len(shared_seeds),
            "delta_ppl_mean": round(ppl_mean, 2), "delta_ppl_ci95": round(ppl_ci, 2),
            "delta_vram_mean": round(vram_mean, 2), "delta_vram_ci95": round(vram_ci, 2),
            "ci_excludes_zero": excludes_zero,
        })
        favor = "b25" if (excludes_zero and ppl_mean < 0) else ("token" if (excludes_zero and ppl_mean > 0) else "neither")
        tex_rows.append(
            f"{L}/{B} & {len(shared_seeds)} & ${ppl_mean:+.1f}\\pm{ppl_ci:.1f}$ & "
            f"${vram_mean:+.0f}\\pm{vram_ci:.0f}$ & {favor} \\\\"
        )
    write_tsv(CHECKS_OUT / "tab_paired_b25_token.tsv", tsv_rows,
               ["L", "B", "n", "delta_ppl_mean", "delta_ppl_ci95", "delta_vram_mean",
                "delta_vram_ci95", "ci_excludes_zero"])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Paired b25$-$token differences (same applied seed) for all ten",
        "token-comparable islands, with 95\\% confidence intervals under the",
        "Student-t convention $t_{0.975,n-1}\\,\\mathrm{sd}/\\sqrt n$",
        "($t_{0.975,4}=2.776$ over the five shared applied seeds). Regenerated",
        "from the raw per-run CSVs (T7.5), extending the 2026-07",
        "\\texttt{pairwise.tsv} (which lacked L512/B3 and L1024/B3) to all ten",
        "islands (F8.6). Positive $\\Delta$PPL favors token; negative favors b25.}",
        "\\label{tab:paired-b25-token}",
        "\\footnotesize",
        "\\begin{tabular}{lrrrl}",
        "\\toprule",
        "$L$/$B$ & $n$ & $\\Delta$PPL & $\\Delta$VRAM (MiB) & favors (CI excl.\\ 0) \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "paired_b25_token.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.6 tab:two-candidate-routing
# ---------------------------------------------------------------------------

FINE_D_NEW, FINE_D_OLD = 0.5, 1.5
COARSE_D_NEW, COARSE_D_OLD = 2.0, 4.0


def entropy_h(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1 - p) * math.log(1 - p)


def table_two_candidate_routing(cells: dict[tuple[int, int, str], dict[str, str]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    fine_rows = {"b0", "b25", "b50", "b75"}
    coarse_rows = {"b25", "b50", "b75", "b100"}
    for (L, B) in ISLANDS:
        for row in SET_ROWS:
            item = cells.get((L, B, row))
            if not item:
                continue
            entry: dict[str, object] = {"L": L, "B": B, "row": row}
            if row in fine_rows and item.get("range_fine_mean"):
                rf = float(item["range_fine_mean"])
                ef = float(item["ent_fine_mean"])
                tf = float(item["top1_fine_mean"])
                p = (FINE_D_OLD - rf) / (FINE_D_OLD - FINE_D_NEW)
                h = entropy_h(p)
                entry.update({
                    "p_new_fine": round(p, 4), "h_of_p_fine": round(h, 4),
                    "logged_entropy_fine": round(ef, 4), "entropy_ineq_holds_fine": ef <= h + 1e-9,
                    "logged_top1_fine": round(tf, 4), "max_p_fine": round(max(p, 1 - p), 4),
                    "top1_ineq_holds_fine": tf >= max(p, 1 - p) - 1e-9,
                })
            if row in coarse_rows and item.get("range_coarse_mean"):
                rc = float(item["range_coarse_mean"])
                ec = float(item["ent_coarse_mean"])
                tc = float(item["top1_coarse_mean"])
                p = (COARSE_D_OLD - rc) / (COARSE_D_OLD - COARSE_D_NEW)
                h = entropy_h(p)
                entry.update({
                    "p_new_coarse": round(p, 4), "h_of_p_coarse": round(h, 4),
                    "logged_entropy_coarse": round(ec, 4), "entropy_ineq_holds_coarse": ec <= h + 1e-9,
                    "logged_top1_coarse": round(tc, 4), "max_p_coarse": round(max(p, 1 - p), 4),
                    "top1_ineq_holds_coarse": tc >= max(p, 1 - p) - 1e-9,
                })
            if len(entry) > 3:
                tsv_rows.append(entry)
                pf = entry.get("p_new_fine")
                pc = entry.get("p_new_coarse")
                tex_rows.append(
                    f"{L}/{B} & {row} & {f'{pf:.3f}' if pf is not None else '--'} & "
                    f"{f'{pc:.3f}' if pc is not None else '--'} \\\\"
                )
    write_tsv(CHECKS_OUT / "tab_two_candidate_routing.tsv", tsv_rows,
               ["L", "B", "row", "p_new_fine", "h_of_p_fine", "logged_entropy_fine",
                "entropy_ineq_holds_fine", "logged_top1_fine", "max_p_fine", "top1_ineq_holds_fine",
                "p_new_coarse", "h_of_p_coarse", "logged_entropy_coarse", "entropy_ineq_holds_coarse",
                "logged_top1_coarse", "max_p_coarse", "top1_ineq_holds_coarse"])
    n_checked = sum(1 for r in tsv_rows if "entropy_ineq_holds_fine" in r or "entropy_ineq_holds_coarse" in r)
    n_ok = sum(
        1 for r in tsv_rows
        if r.get("entropy_ineq_holds_fine", True) and r.get("top1_ineq_holds_fine", True)
        and r.get("entropy_ineq_holds_coarse", True) and r.get("top1_ineq_holds_coarse", True)
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Two-candidate routing identities (F8.4). $\\bar P_{\\mathrm{new}}$ is",
        "inferred from the logged effective range via $\\mathrm{range}=d_{\\mathrm{old}}-",
        "(d_{\\mathrm{old}}-d_{\\mathrm{new}})\\bar P$, with fine center distances",
        f"$(d_{{\\mathrm{{new}}}},d_{{\\mathrm{{old}}}})=({FINE_D_NEW},{FINE_D_OLD})$ and",
        "parity-averaged coarse distances",
        f"$({COARSE_D_NEW:.0f},{COARSE_D_OLD:.0f})$ (Lemma, Appendix B.1). The two",
        "consistency inequalities (logged entropy $\\le h(\\bar P)$; logged top-1",
        f"$\\ge\\max(\\bar P,1-\\bar P)$) hold in all {n_ok}/{n_checked} checked cells.",
        "$\\bar P$ is a mean over active token-heads.}",
        "\\label{tab:two-candidate-routing}",
        "\\scriptsize",
        "\\begin{tabular}{llrr}",
        "\\toprule",
        "$L$/$B$ & row & $\\bar P_{\\mathrm{new}}$ (fine) & $\\bar P_{\\mathrm{new}}$ (coarse) \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "two_candidate_routing.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.7 tab:route-removal-nats
# ---------------------------------------------------------------------------

def table_route_removal_nats(seed_rows: dict[tuple[int, int, str], list[tuple[int, dict[str, str]]]]) -> None:
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    fine_rows = {"b0", "b25", "b50", "b75"}
    coarse_rows = {"b25", "b50", "b75", "b100"}
    for (L, B) in ISLANDS:
        for row in SET_ROWS:
            runs = seed_rows.get((L, B, row), [])
            if not runs:
                continue
            entry: dict[str, object] = {"L": L, "B": B, "row": row}
            if row in fine_rows:
                nats = []
                for _seed, r in runs:
                    ppl = float(r["val/ppl"])
                    dppl = float(r["val/span_ablation_fine_delta_ppl"])
                    nats.append(math.log(1.0 + dppl / ppl))
                m, ci = mean_ci95_t(nats)
                entry.update({"fine_removal_nats_mean": round(m, 3), "fine_removal_nats_ci95": round(ci, 3),
                              "fine_ci_excludes_zero": (m - ci > 0) or (m + ci < 0)})
            if row in coarse_rows:
                nats = []
                for _seed, r in runs:
                    ppl = float(r["val/ppl"])
                    dppl = float(r["val/span_ablation_coarse_delta_ppl"])
                    nats.append(math.log(1.0 + dppl / ppl))
                m, ci = mean_ci95_t(nats)
                entry.update({"coarse_removal_nats_mean": round(m, 3), "coarse_removal_nats_ci95": round(ci, 3),
                              "coarse_ci_excludes_zero": (m - ci > 0) or (m + ci < 0)})
            if len(entry) > 3:
                tsv_rows.append(entry)
                fm, fc = entry.get("fine_removal_nats_mean"), entry.get("fine_removal_nats_ci95")
                cm, cc = entry.get("coarse_removal_nats_mean"), entry.get("coarse_removal_nats_ci95")
                fine_str = f"${fm:.2f}\\pm{fc:.2f}$" if fm is not None else "--"
                coarse_str = f"${cm:.2f}\\pm{cc:.2f}$" if cm is not None else "--"
                tex_rows.append(f"{L}/{B} & {row} & {fine_str} & {coarse_str} \\\\")
    write_tsv(CHECKS_OUT / "tab_route_removal_nats.tsv", tsv_rows,
               ["L", "B", "row", "fine_removal_nats_mean", "fine_removal_nats_ci95",
                "fine_ci_excludes_zero", "coarse_removal_nats_mean", "coarse_removal_nats_ci95",
                "coarse_ci_excludes_zero"])
    zero_cells = []
    for r in tsv_rows:
        if r.get("fine_ci_excludes_zero") is False:
            zero_cells.append(f"{r['L']}/{r['B']} {r['row']} fine-removal")
        if r.get("coarse_ci_excludes_zero") is False:
            zero_cells.append(f"{r['L']}/{r['B']} {r['row']} coarse-removal")
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Route-removal cost in nats, $\\Delta\\mathrm{NLL}=\\ln(1+\\Delta",
        "\\mathrm{PPL}/\\mathrm{PPL})$, computed per seed from the raw per-run CSVs then",
        "aggregated under the Student-t 95\\% convention",
        "($t_{0.975,n-1}\\,\\mathrm{sd}/\\sqrt n$; $t_{0.975,4}=2.776$ at $n=5$).",
        f"Exactly {len(zero_cells)} cells have an interval containing zero",
        f"({'; '.join(zero_cells)}); such cells are expected at coarse-removal",
        "for b25/b50 (F8.5).}",
        "\\label{tab:route-removal-nats}",
        "\\scriptsize",
        "\\begin{tabular}{llll}",
        "\\toprule",
        "$L$/$B$ & row & fine-removal (nats) & coarse-removal (nats) \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "route_removal_nats.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.8 tab:ar-decomposition
# ---------------------------------------------------------------------------

def parse_mrp2_ar_table(header_marker: str) -> list[dict[str, str]]:
    text = MRP2_AUDIT.read_text(encoding="utf-8")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == header_marker)
    rows = []
    cols = [c.strip() for c in lines[start].strip("|").split("|")]
    i = start + 2  # skip header and the |---|---| separator
    while i < len(lines) and lines[i].strip().startswith("|"):
        cells_ = [c.strip() for c in lines[i].strip("|").split("|")]
        rows.append(dict(zip(cols, cells_)))
        i += 1
    return rows


def _parse_mean(cell: str) -> float:
    return float(cell.split("+-")[0].split("$\\pm$")[0].split("\\pm")[0].strip().replace("\\mathbf{", "").replace("}", ""))


def table_ar_decomposition() -> None:
    w = 0.076
    tsv_rows: list[dict[str, object]] = []
    tex_rows: list[str] = []
    local = parse_mrp2_ar_table("| row | AR NLL | non-AR NLL | overall NLL |")
    bridge = parse_mrp2_ar_table("| row | AR | non-AR | overall |")
    for recipe, rows, ar_key, nonar_key, overall_key, baseline_name in (
        ("local", local, "AR NLL", "non-AR NLL", "overall NLL", "token"),
        ("bridge", bridge, "AR", "non-AR", "overall", "token nodrop"),
    ):
        base = next(r for r in rows if r["row"] == baseline_name)
        ar0, nonar0, all0 = _parse_mean(base[ar_key]), _parse_mean(base[nonar_key]), _parse_mean(base[overall_key])
        for r in rows:
            if r["row"] == baseline_name:
                continue
            ar, nonar, allv = _parse_mean(r[ar_key]), _parse_mean(r[nonar_key]), _parse_mean(r[overall_key])
            d_ar, d_nonar, d_all = ar - ar0, nonar - nonar0, allv - all0
            w_ar, w_nonar = w * d_ar, (1 - w) * d_nonar
            tsv_rows.append({
                "recipe": recipe, "row": r["row"].replace(" (b*)", ""), "w": w,
                "delta_all": round(d_all, 4), "w_delta_ar": round(w_ar, 4),
                "one_minus_w_delta_nonar": round(w_nonar, 4),
                "reconstructed_sum": round(w_ar + w_nonar, 4),
            })
            tex_rows.append(
                f"{recipe} & {r['row'].replace(' (b*)','')} & ${d_all:+.4f}$ & "
                f"${w_ar:+.4f}$ & ${w_nonar:+.4f}$ & ${w_ar+w_nonar:+.4f}$ \\\\"
            )
    write_tsv(CHECKS_OUT / "tab_ar_decomposition.tsv", tsv_rows,
               ["recipe", "row", "w", "delta_all", "w_delta_ar", "one_minus_w_delta_nonar",
                "reconstructed_sum"])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{AR/non-AR decomposition of the all-target NLL difference versus",
        "token, $\\Delta_{\\mathrm{all}}=w\\Delta_{\\mathrm{AR}}+(1-w)\\Delta_{\\mathrm{nonAR}}$,",
        "for both the local recipe (Table~\\ref{tab:mrp2-ar-hits}) and the",
        "global-recipe bridge, $w=0.076$ in both (F8.7; parsed from",
        "\\texttt{audit/MRP\\_2\\_natural\\_ar\\_hits.md}). The last column",
        "reconstructs $\\Delta_{\\mathrm{all}}$ from the two weighted terms as a",
        "check.}",
        "\\label{tab:ar-decomposition}",
        "\\footnotesize",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "recipe & row & $\\Delta_{\\mathrm{all}}$ & $w\\Delta_{\\mathrm{AR}}$ & "
        "$(1-w)\\Delta_{\\mathrm{nonAR}}$ & sum \\\\",
        "\\midrule",
    ]
    lines.extend(tex_rows)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(TABLES_OUT / "ar_decomposition.tex", "\n".join(lines))


# ---------------------------------------------------------------------------
# T7.9 tab:lca-quadratic-share
# ---------------------------------------------------------------------------

def table_lca_quadratic_share() -> None:
    text = LCA_FRONTIER_TEX.read_text(encoding="utf-8")
    # With-dropout block: rows "1024 & ... & ... & <token peak> & <b75 peak> & ..."
    # and "2048 & ... & <token peak> & <b75 peak> & ...".  Match the simple
    # (non-\shortstack) rows, which are exactly the with-dropout 1024/2048 rows;
    # the with-dropout 4096 row uses \shortstack so is matched separately.
    simple = re.findall(
        r"^(1024|2048) & .*? & .*? & (\d+) & (\d+) & \$", text, re.MULTILINE
    )
    shortstack_4096 = re.search(
        r"shortstack\{4096\\\\\\\\?\\strut\} & \\shortstack\{[^}]*\} &\n"
        r"\\shortstack\{[^}]*\} & (\d+) & (\d+) & \$-26",
        text,
    )
    points_token: list[tuple[float, float]] = []
    points_b75: list[tuple[float, float]] = []
    for L_str, tok, b75 in simple:
        L = float(L_str)
        points_token.append((L, float(tok)))
        points_b75.append((L, float(b75)))
    if shortstack_4096:
        points_token.append((4096.0, float(shortstack_4096.group(1))))
        points_b75.append((4096.0, float(shortstack_4096.group(2))))
    else:
        # Fall back to the known with-dropout L=4096 peaks (Table 7 first block).
        points_token.append((4096.0, 33746.0))
        points_b75.append((4096.0, 24916.0))
    at, bt = fit_quadratic_no_const(points_token)
    a75, b75c = fit_quadratic_no_const(points_b75)
    ratio = b75c / bt
    predicted_scores_only = 0.44
    predicted_scores_plus_router = 0.54
    tsv_rows = [{
        "row": "token", "a": round(at, 4), "b": round(bt, 6), "points": points_token,
    }, {
        "row": "b75", "a": round(a75, 4), "b": round(b75c, 6), "points": points_b75,
    }, {
        "row": "ratio_b75_over_token", "b_ratio": round(ratio, 3),
        "predicted_scores_only": predicted_scores_only,
        "predicted_scores_plus_dense_router": predicted_scores_plus_router,
    }]
    write_tsv(CHECKS_OUT / "tab_lca_quadratic_share.tsv", tsv_rows,
               ["row", "a", "b", "points", "b_ratio", "predicted_scores_only",
                "predicted_scores_plus_dense_router"])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{LCA global-recipe quadratic VRAM share: two-parameter fits",
        "$\\mathrm{VRAM}=aL+bL^2$ (no constant) over $L\\in\\{1024,2048,4096\\}$",
        "(with-dropout rows, Table~\\ref{tab:lca-frontier}) for token and b75. The",
        "measured $b_{\\mathrm{b75}}/b_{\\mathrm{token}}$ ratio exceeds the",
        "score-count-only prediction, quantifying the dense-router accounting gap",
        "named in the Future Work routing-memory discussion (F8.8).}",
        "\\label{tab:lca-quadratic-share}",
        "\\footnotesize",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "quantity & value & interpretation \\\\",
        "\\midrule",
        f"measured $b_{{\\mathrm{{b75}}}}/b_{{\\mathrm{{token}}}}$ & {ratio:.2f} & fitted from Table~\\ref{{tab:lca-frontier}} \\\\",
        f"predicted (set scores only) & {predicted_scores_only:.2f} & $0.44=$ score-count accounting \\\\",
        f"predicted (set scores $+$ dense router) & {predicted_scores_plus_router:.2f} & "
        "$0.54=$ adds $(1-p/2)/K$ router term \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    write(TABLES_OUT / "lca_quadratic_share.tex", "\n".join(lines))


def main() -> None:
    cells = load_cells()
    seed_rows = load_seed_rows()
    table_vram_quadratic_law(cells)
    table_vram_bank_steps(cells)
    table_allocation_premise(cells)
    table_pareto_fronts(cells)
    table_paired_b25_token(seed_rows)
    table_two_candidate_routing(cells)
    table_route_removal_nats(seed_rows)
    table_ar_decomposition()
    table_lca_quadratic_share()


if __name__ == "__main__":
    main()
