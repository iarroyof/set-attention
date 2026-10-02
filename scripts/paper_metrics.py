#!/usr/bin/env python3
"""
Lightweight source metrics for a LaTeX manuscript.
No LaTeX mutation. Counts are approximate and intended only for edit budgeting.
"""
from __future__ import annotations
import argparse, re
from pathlib import Path

SECTION_RE = re.compile(r"^\s*\\(section|subsection|subsubsection|paragraph)\*?\{([^}]*)\}", re.M)
FLOAT_RE = re.compile(r"\\begin\{(figure\*?|table\*?)\}")
COMMENT_RE = re.compile(r"(?<!\\)%.*$")
COMMAND_RE = re.compile(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?")
MATH_RE = re.compile(r"\$[^$]*\$|\\\([^)]*\\\)|\\\[[\s\S]*?\\\]")

def remove_iffalse_blocks(tex: str) -> str:
    """Remove simple/nested LaTeX \\iffalse ... \\fi regions from active-text metrics."""
    token_re = re.compile(r"\\iffalse\b|\\fi\b")
    out, pos, depth = [], 0, 0
    for m in token_re.finditer(tex):
        if depth == 0:
            out.append(tex[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("\\iffalse"):
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                pos = m.end()
    if depth == 0:
        out.append(tex[pos:])
    return "".join(out)

def strip_for_words(tex: str) -> str:
    tex = remove_iffalse_blocks(tex)
    lines = [COMMENT_RE.sub("", line) for line in tex.splitlines()]
    s = "\n".join(lines)
    # Remove bibliography onward for a main-text approximation.
    m = re.search(r"\\bibliography\s*\{", s)
    if m:
        s = s[:m.start()]
    # Drop common math environments approximately.
    s = re.sub(r"\\begin\{(?:equation\*?|align\*?|gather\*?)\}[\s\S]*?\\end\{(?:equation\*?|align\*?|gather\*?)\}", " ", s)
    s = MATH_RE.sub(" MATH ", s)
    s = COMMAND_RE.sub(" ", s)
    s = re.sub(r"[{}~]", " ", s)
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex")
    args = ap.parse_args()
    p = Path(args.tex).resolve()
    tex = p.read_text(encoding="utf-8", errors="replace")
    active_tex = remove_iffalse_blocks(tex)
    stripped = strip_for_words(tex)
    words = re.findall(r"\b[\w'-]+\b", stripped, flags=re.UNICODE)
    sections = [(m.group(1), m.group(2).strip()) for m in SECTION_RE.finditer(active_tex)]
    floats = FLOAT_RE.findall(active_tex)

    print(f"source={p}")
    print(f"bytes={p.stat().st_size}")
    print(f"approx_main_text_words={len(words)}")
    print(f"figures={sum(1 for x in floats if x.startswith('figure'))}")
    print(f"tables={sum(1 for x in floats if x.startswith('table'))}")
    print("structure:")
    for level, title in sections:
        print(f"  {level}: {title}")

if __name__ == "__main__":
    main()
