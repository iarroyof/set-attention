#!/usr/bin/env python3
"""
Compile a temporary copy of a LaTeX manuscript and estimate the main-text page count.

This project has no host LaTeX installation. Every compile in this repository goes
through the `texlive/texlive:latest` Docker image (see scripts/compile_paper_bundle.sh
and docs/agent_plans/mrp7_paper_synthesis.md for the same pattern used elsewhere in this
repo). This script follows that convention: it never calls a bare `latexmk` binary, it
always shells out to Docker.

Strategy:
- never modify the source;
- copy the full TeX text to a temporary file in the SAME directory as the source, so
  relative include paths (figures, paper_body.tex, the .bib file, etc.) remain unchanged;
- insert a FloatBarrier + label immediately before the first \\bibliography{...};
- compile the temporary copy with latexmk, invoked inside the texlive/texlive:latest
  container, mounting the git repository root read-write at the same path inside the
  container so absolute paths line up on both sides;
- parse the label page number from the generated .aux;
- report total PDF pages with pdfinfo (also run inside the container) when available.

Assumptions:
- main bibliography begins with \\bibliography{...} (true for
  out/final_paper_bundle/overleaf_ready/example_paper_conference_flat.tex, the
  source_tex configured in paper-edit.toml; it is NOT true for example_paper.tex /
  example_paper_conference.tex, which only \\input{paper_body} and must not be used
  as source_tex for this reason);
- page numbering has not been reset before the bibliography;
- package `placeins` / \\FloatBarrier is available. If not, the script retries with a
  plain label.
- `docker` is installed and the caller can run `docker run` without sudo.
"""
from __future__ import annotations
import argparse, hashlib, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

LABEL = "paperedit:main-end"
DOCKER_IMAGE = os.environ.get("PAPER_EDIT_DOCKER_IMAGE", "texlive/texlive:latest")

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def repo_root(start: Path) -> Path:
    proc = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=start,
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"could not determine git repo root from {start}: {proc.stdout}")
    return Path(proc.stdout.strip())

def docker_run(container_cmd: list[str], root: Path, workdir: Path):
    """Run a command inside texlive/texlive:latest with `root` bind-mounted at the
    same absolute path, matching the docker wrapper convention used throughout this
    repository's build scripts."""
    docker_cmd = [
        "docker", "run", "--rm",
        "-v", f"{root}:{root}",
        "-w", str(workdir),
        "--user", f"{os.getuid()}:{os.getgid()}",
        DOCKER_IMAGE,
        *container_cmd,
    ]
    return subprocess.run(docker_cmd, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)

def parse_label_page(aux: str):
    # Typical: \newlabel{paperedit:main-end}{{...}{9}{...}{...}{}}
    m = re.search(r"\\newlabel\{" + re.escape(LABEL) + r"\}\{\{.*?\}\{([^}]*)\}", aux)
    return m.group(1).strip() if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex")
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    src = Path(args.tex).resolve()
    if not src.exists():
        raise SystemExit(f"source not found: {src}")
    if shutil.which("docker") is None:
        raise SystemExit("docker not found on PATH; this repo has no host LaTeX, "
                          "so compile_and_count_main.py requires docker with the "
                          f"{DOCKER_IMAGE} image")

    root = repo_root(src.parent)

    original = src.read_text(encoding="utf-8", errors="strict")
    bib = re.search(r"\\bibliography\s*\{", original)
    if not bib:
        raise SystemExit(
            "cannot locate first \\bibliography{...}; main-page marker not inserted. "
            "If you pointed this at example_paper.tex or example_paper_conference.tex, "
            "that is the problem: those files only \\input{paper_body} and never contain "
            "a literal \\bibliography{...}. Use the configured source_tex "
            "(example_paper_conference_flat.tex) instead."
        )

    # No leading dot: TeX's default paranoid openout security check (openout_any=p,
    # as configured in the texlive/texlive:latest image used here) refuses to write
    # output files whose name starts with ".", which silently turns into a fatal
    # "not a safe file or directory to write to" error from pdflatex/latexmk.
    stem = f"__paperedit_count_{os.getpid()}"
    tmp = src.parent / f"{stem}.tex"
    outdir = src.parent / f"{stem}_build"
    outdir.mkdir(exist_ok=True)

    marker = "\n\\FloatBarrier\n\\label{" + LABEL + "}\n"
    modified = original[:bib.start()] + marker + original[bib.start():]
    tmp.write_text(modified, encoding="utf-8")

    cmd = [
        "latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
        f"-outdir={outdir}", tmp.name
    ]
    proc = docker_run(cmd, root, src.parent)

    if proc.returncode != 0:
        # Retry without FloatBarrier in case the manuscript does not load placeins.
        modified = original[:bib.start()] + "\n\\label{" + LABEL + "}\n" + original[bib.start():]
        tmp.write_text(modified, encoding="utf-8")
        proc = docker_run(cmd, root, src.parent)

    log_path = outdir / f"{stem}.launcher.log"
    log_path.write_text(proc.stdout, encoding="utf-8", errors="replace")

    if proc.returncode != 0:
        print(f"source_sha256={sha256(src)}")
        print("compile_status=FAIL")
        print(f"compile_log={log_path}")
        if not args.keep_temp:
            try: tmp.unlink()
            except FileNotFoundError: pass
        raise SystemExit(2)

    aux = outdir / f"{stem}.aux"
    pdf = outdir / f"{stem}.pdf"
    page = None
    if aux.exists():
        page = parse_label_page(aux.read_text(encoding="utf-8", errors="replace"))

    total = None
    if pdf.exists():
        info_proc = docker_run(["pdfinfo", pdf.name], root, src.parent)
        if info_proc.returncode == 0:
            m = re.search(r"^Pages:\s+(\d+)", info_proc.stdout, re.M)
            if m:
                total = m.group(1)

    print(f"source={src}")
    print(f"source_sha256={sha256(src)}")
    print("compile_status=PASS")
    print(f"main_text_end_page={page or 'UNKNOWN'}")
    print(f"total_pdf_pages={total or 'UNKNOWN'}")
    print(f"compiled_pdf={pdf}")
    print(f"compile_log={log_path}")

    if not args.keep_temp:
        try: tmp.unlink()
        except FileNotFoundError: pass

if __name__ == "__main__":
    main()
