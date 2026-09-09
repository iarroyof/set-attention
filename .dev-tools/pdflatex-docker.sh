#!/usr/bin/env bash
# Wrapper to run pdflatex/latexmk inside the texlive/texlive container, no sudo/host install needed.
set -euo pipefail
WORKDIR="${LATEX_WORKDIR:-$(pwd)}"
exec docker run --rm -v "$WORKDIR:/work" -w /work --user "$(id -u):$(id -g)" texlive/texlive:latest "$@"
