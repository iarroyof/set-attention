"""Tests for the MRP-6E additions to the theory appendix.

Pure-Python checks (no torch) for: group-local fiber counts and center
distances, the two-candidate routing identities and their aggregate
inequalities, the exact-dense score coefficients, the refined memory-law
count and its bank-existence asymmetry, and the quadratic-coefficient fit
against the registered matrix when the summary TSV is available.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / "out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708/cells.tsv"

FINE = (2, 1)
COARSE = (4, 2)
BLURS = {"b0": (8, 0), "b25": (6, 2), "b50": (4, 4), "b75": (2, 6), "b100": (0, 8)}


def num_sets(L: int, w: int, s: int) -> int:
    return 0 if L < w else (L - w) // s + 1


def endpoints(L: int, w: int, s: int) -> list[int]:
    return [m * s + w - 1 for m in range(num_sets(L, w, s))]


def fiber(t: int, L: int, w: int, s: int) -> list[int]:
    return [m for m, e in enumerate(endpoints(L, w, s)) if t - w < e <= t]


def center(m: int, w: int, s: int) -> float:
    return m * s + (w - 1) / 2


def h(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


# --- Lemma B.1 / Proposition B.2: fiber counts ---------------------------

def test_fiber_empty_iff_before_first_endpoint() -> None:
    for L in (16, 512, 4096):
        for w, s in (FINE, COARSE):
            for t in range(L):
                assert (len(fiber(t, L, w, s)) == 0) == (t < w - 1)


def test_interior_fiber_has_two_candidates() -> None:
    for L in (64, 512, 4096):
        for w, s in (FINE, COARSE):
            for t in range(2 * w - 2, L):
                assert len(fiber(t, L, w, s)) == 2


def test_fiber_interval_formula_matches_enumeration() -> None:
    for L in (64, 513):
        for w, s in (FINE, COARSE):
            M = num_sets(L, w, s)
            for t in range(L):
                lo = max(0, math.ceil((t - 2 * w + 2) / s))
                hi = min(M - 1, math.floor((t - w + 1) / s))
                assert len(fiber(t, L, w, s)) == max(0, hi - lo + 1)


# --- Lemma B.3: center distances -------------------------------------------

def test_center_distances_fine_and_coarse() -> None:
    L = 256
    for t in range(8, L):
        d_fine = sorted(abs(t - center(m, *FINE)) for m in fiber(t, L, *FINE))
        assert d_fine == [0.5, 1.5]
        d_coarse = sorted(abs(t - center(m, *COARSE)) for m in fiber(t, L, *COARSE))
        assert d_coarse == ([1.5, 3.5] if t % 2 == 1 else [2.5, 4.5])


# --- Proposition B.14: two-candidate identities -------------------------

def test_two_candidate_pointwise_identities() -> None:
    rng = random.Random(0)
    for _ in range(200):
        p = rng.random()
        law = (p, 1 - p)
        ent = -sum(q * math.log(q) for q in law if q > 0)
        assert abs(ent - h(p)) < 1e-12
        assert max(law) == max(p, 1 - p)
        d_new, d_old = 0.5, 1.5
        rng_val = p * d_new + (1 - p) * d_old
        assert abs(rng_val - (d_old - (d_old - d_new) * p)) < 1e-12


def test_two_candidate_aggregate_inequalities_on_random_populations() -> None:
    rng = random.Random(1)
    for _ in range(50):
        ps = [rng.random() for _ in range(500)]
        pbar = sum(ps) / len(ps)
        d_new, d_old = 2.0, 4.0
        mean_range = sum(p * d_new + (1 - p) * d_old for p in ps) / len(ps)
        assert abs(mean_range - (d_old - (d_old - d_new) * pbar)) < 1e-9
        assert sum(max(p, 1 - p) for p in ps) / len(ps) >= max(pbar, 1 - pbar) - 1e-12
        assert sum(h(p) for p in ps) / len(ps) <= h(pbar) + 1e-12


def _cells():
    if not CELLS.exists():
        return []
    with CELLS.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_two_candidate_inequalities_hold_on_registered_matrix() -> None:
    rows = _cells()
    if not rows:
        return
    for r in rows:
        for grp, (d_new, d_old) in (("fine", (0.5, 1.5)), ("coarse", (2.0, 4.0))):
            rng_v = r.get(f"range_{grp}_mean", "")
            if not rng_v:
                continue
            pbar = (d_old - float(rng_v)) / (d_old - d_new)
            assert 0.0 <= pbar <= 1.0, (r["L"], r["B"], r["row"], grp, pbar)
            assert float(r[f"top1_{grp}_mean"]) >= max(pbar, 1 - pbar) - 1e-6
            assert float(r[f"ent_{grp}_mean"]) <= h(pbar) + 1e-6


# --- Theorem B.17 / Proposition B.19: score and memory counts -------------

def set_scores(L: int, fine_heads: int, coarse_heads: int, K: int = 6, B: int = 4) -> int:
    return B * K * (fine_heads * num_sets(L, *FINE) ** 2 + coarse_heads * num_sets(L, *COARSE) ** 2)


def test_leading_set_score_coefficients() -> None:
    L = 1 << 16
    for name, (hf, hc) in BLURS.items():
        p = hc / 8
        ratio = set_scores(L, hf, hc) / (4 * 6 * 8 * L * L)
        assert abs(ratio - (1 - 3 * p / 4)) < 2e-4, name


def refined_count(L: int, hf: int, hc: int, K: int = 6, n_t: int = 2, B: int = 4, n_s: int = 2) -> int:
    total = 0
    for heads, (w, s) in ((hf, FINE), (hc, COARSE)):
        if heads == 0:
            continue
        M2 = num_sets(L, w, s) ** 2
        total += K * n_t * B * heads * M2 + n_s * M2 + heads * M2
    return total


def test_refined_memory_law_correction_is_small_and_ordered() -> None:
    L = 4096
    K, n_t, B, n_s, H = 6, 2, 4, 2, 8
    tok = K * n_t * B * H * L * L
    excess = {}
    for name, (hf, hc) in BLURS.items():
        p = hc / H
        ratio = refined_count(L, hf, hc, K, n_t, B, n_s) / tok
        excess[name] = ratio - (1 - 3 * p / 4)
        assert 0.0 <= excess[name] < 0.03, (name, excess[name])
    assert excess["b25"] > excess["b100"]
    assert excess["b50"] > excess["b100"]


def test_bank_existence_asymmetry_of_blur_steps() -> None:
    L = 4096
    vals = [refined_count(L, hf, hc) for hf, hc in (BLURS[k] for k in ("b0", "b25", "b50", "b75", "b100"))]
    steps = [vals[i] - vals[i + 1] for i in range(4)]
    interior = (steps[1] + steps[2]) / 2
    assert steps[0] < interior < steps[3]
    Mf2 = num_sets(L, *FINE) ** 2
    Mc2 = num_sets(L, *COARSE) ** 2
    assert abs((interior - steps[0]) - 2 * Mc2) <= 2 * Mc2 * 1e-9 + 1  # n_s * M_c^2
    assert abs((steps[3] - interior) - 2 * Mf2) <= 2 * Mf2 * 1e-9 + 1  # n_s * M_f^2


def _fit3(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    cols = [[1.0, x, x * x] for x in xs]
    n = 3
    A = [[sum(cols[r][i] * cols[r][j] for r in range(len(xs))) for j in range(n)] for i in range(n)]
    b = [sum(cols[r][i] * ys[r] for r in range(len(xs))) for i in range(n)]
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        for r in range(n):
            if r != i:
                k = M[r][i] / M[i][i]
                M[r] = [a - k * c for a, c in zip(M[r], M[i])]
    return tuple(M[i][n] / M[i][i] for i in range(n))  # type: ignore[return-value]


def test_quadratic_vram_coefficients_match_theorem_on_registered_matrix() -> None:
    rows = _cells()
    if not rows:
        return
    cell = {(int(r["L"]), int(r["B"]), r["row"]): float(r["vram_mean"]) for r in rows}
    for B in (3, 4):
        Ls = [L for L in (512, 1024, 2048, 3584, 4096) if (L, B, "token") in cell]
        _, _, b_tok = _fit3([float(L) for L in Ls], [cell[(L, B, "token")] for L in Ls])
        for name, (hf, hc) in BLURS.items():
            Lr = [L for L in (512, 1024, 2048, 3584, 4096) if (L, B, name) in cell]
            if len(Lr) < 4:
                continue
            _, _, b_row = _fit3([float(L) for L in Lr], [cell[(L, B, name)] for L in Lr])
            p = hc / 8
            assert abs(b_row / b_tok - (1 - 3 * p / 4)) < 0.02, (B, name, b_row / b_tok)


if __name__ == "__main__":
    import sys

    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
