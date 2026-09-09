#!/usr/bin/env python3
"""Build the T4 reproducibility manifest for the current-model paper evidence.

Walks every evidence input named in
`audit/PAPER_theory_results_update_20260810.md`'s Evidence Map plus the
additional paths named in the T4 task of
`docs/agent_plans/mrp7_paper_synthesis.md`, records `(path, sha256, bytes,
role, audit)` for each, and separately records the identity fingerprints
(`config_fingerprint` and related columns) already logged in one
representative raw run CSV per family.

Host stdlib-only (hashlib, csv, pathlib); no numpy/pandas.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "out/paper_integrated_evidence/checks"
DATE = datetime.date.today().strftime("%Y%m%d")
MANIFEST_OUT = CHECKS / f"paper_manifest_{DATE}.tsv"
FINGERPRINTS_OUT = CHECKS / f"paper_manifest_fingerprints_{DATE}.tsv"
DOCS_COPY = ROOT / f"docs/paper_manifest_{DATE}.tsv"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_for(path: Path, role: str, audit: str) -> list[dict[str, str]]:
    rel = path.relative_to(ROOT)
    return [{
        "path": str(rel),
        "sha256": sha256_of(path),
        "bytes": str(path.stat().st_size),
        "role": role,
        "audit": audit,
    }]


def glob_rows(root: Path, pattern: str, role: str, audit: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not root.exists():
        return out
    for p in sorted(root.glob(pattern)):
        if p.is_file():
            out.extend(rows_for(p, role, audit))
    return out


def main() -> None:
    manifest: list[dict[str, str]] = []

    # --- Evidence Map (audit/PAPER_theory_results_update_20260810.md) ---
    sd = "audit/PAPER_theory_results_update_20260810.md"
    manifest += glob_rows(ROOT / "out/paper_integrated_evidence/checks/sd_grid_seeded_v1_final_20260708",
                          "*.tsv", "WT2 exact-dense matrix summary", sd)
    manifest += glob_rows(ROOT / "out/lca_cmp", "**/*.tsv", "LCA per-family summary", sd)
    manifest += glob_rows(ROOT / "out/lca_cmp/l4096trajectory", "**/*_evalcurve.csv",
                          "LCA L4096 with-dropout eval curves (T7.7/Figure 10)", sd)
    manifest += glob_rows(ROOT / "out/lca_cmp/l4096nodrop", "**/*_evalcurve.csv",
                          "LCA L4096 dropout-free eval curves (Figure 10)", sd)

    t7 = "audit/MRP_7_paper_synthesis.md (T7)"
    manifest += glob_rows(CHECKS, "tab_*.tsv", "T7 evidence-table source TSV", t7)

    # --- T4's own additions ---
    ar2 = "audit/MRP_2_natural_ar_hits.md"
    manifest += glob_rows(ROOT / "out/mrp2_ar_hits/eval", "*.csv", "MRP-2 local AR-hit per-seed eval", ar2)
    manifest += glob_rows(ROOT / "out/mrp2_ar_hits/eval", "*.json", "MRP-2 local AR-hit per-seed eval", ar2)
    for name in ("summary.tsv", "mrp2_ar_hit_eval_blue.tsv", "gate.json"):
        p = ROOT / "out/mrp2_ar_hits/eval" / name
        if p.exists():
            manifest += rows_for(p, "MRP-2 local AR-hit aggregate/gate", ar2)
    manifest += glob_rows(ROOT / "out/mrp2_ar_hits_bridge/eval", "*.csv", "MRP-2 global-bridge AR-hit per-seed eval", ar2)
    manifest += glob_rows(ROOT / "out/mrp2_ar_hits_bridge/eval", "*.json", "MRP-2 global-bridge AR-hit per-seed eval", ar2)
    p = ROOT / "out/mrp2_ar_hits_bridge/mrp2_ar_hit_bridge_blue.tsv"
    if p.exists():
        manifest += rows_for(p, "MRP-2 global-bridge AR-hit driver record", ar2)

    mqar_audit = "audit/MRP_3_mqar_mechanism.md"
    manifest += glob_rows(ROOT / "out/mqar_primary_B4_lr0p001_u12500", "*.csv",
                          "MRP-3 MQAR primary per-seed endpoint", mqar_audit)
    p = ROOT / "out/mqar_primary_B4_lr0p001_u12500/summary.tsv"
    if p.exists():
        manifest += rows_for(p, "MRP-3 MQAR primary summary (Table 3)", mqar_audit)

    for cfg_dir, pattern in (
        ("configs/set_dictionary", "**/*.yaml"),
        ("configs/lca_cmp", "**/*"),
        ("configs/eval/ar_hits", "**/*"),
        ("configs/mqar", "**/*.yaml"),
    ):
        manifest += glob_rows(ROOT / cfg_dir, pattern, f"active config ({cfg_dir})",
                              "docs/agent_plans/mrp7_paper_synthesis.md (T4)")
    p = ROOT / "configs/paper_lr_norm/baseline_dense_exact.yaml"
    if p.exists():
        manifest += rows_for(p, "active config (exact token baseline)",
                             "docs/agent_plans/mrp7_paper_synthesis.md (T4)")

    # De-duplicate (some globs overlap) while preserving first role/audit seen.
    seen: dict[str, dict[str, str]] = {}
    for row in manifest:
        seen.setdefault(row["path"], row)
    manifest = list(seen.values())
    manifest.sort(key=lambda r: r["path"])

    CHECKS.mkdir(parents=True, exist_ok=True)
    with MANIFEST_OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "sha256", "bytes", "role", "audit"], delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest)
    print(f"wrote {MANIFEST_OUT} ({len(manifest)} files)")

    # --- Dataset/tokenizer identity fingerprints: one representative row per family ---
    fingerprint_sources = {
        "WT2 exact-dense matrix (set)": ROOT / "out/paper_mechanisms/sd_grid_seeded_v1/set/L512",
        "WT2 exact-dense matrix (token)": ROOT / "out/paper_mechanisms/sd_grid_seeded_v1/token/L512",
        "MRP-2 local AR-hit": ROOT / "out/mrp2_ar_hits/eval",
        "MRP-3 MQAR primary": ROOT / "out/mqar_primary_B4_lr0p001_u12500",
    }
    fp_rows: list[dict[str, str]] = []
    fp_fields = ["config_fingerprint", "data.dataset", "data.lm_dataset", "data.seq_len",
                 "training.applied_seed", "resolved.torch_initial_seed", "resolved.applied_seed"]
    for family, directory in fingerprint_sources.items():
        if not directory.exists():
            continue
        csvs = sorted(directory.glob("*.csv"))
        if not csvs:
            continue
        with csvs[0].open(newline="") as f:
            row = next(csv.DictReader(f), None)
        if row is None:
            continue
        entry = {"family": family, "source_csv": str(csvs[0].relative_to(ROOT))}
        for field in fp_fields:
            entry[field] = row.get(field, "")
        fp_rows.append(entry)

    with FINGERPRINTS_OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["family", "source_csv"] + fp_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(fp_rows)
    print(f"wrote {FINGERPRINTS_OUT} ({len(fp_rows)} families)")

    DOCS_COPY.parent.mkdir(parents=True, exist_ok=True)
    DOCS_COPY.write_bytes(MANIFEST_OUT.read_bytes())
    print(f"copied to {DOCS_COPY} for tracking")


if __name__ == "__main__":
    main()
