#!/usr/bin/env bash
set -euo pipefail

# The installed Kimi Code CLI (`kimi --help`) has no `--config-file` flag; there is a
# single provider/model config at ~/.kimi-code/config.toml. Model aliases used by this
# workflow (k3-max, sol-max) must live there, in [models.<alias>] blocks, plus an entry
# under [secondary_model.models] so the orchestrator can dispatch subagents on them.
CONFIG="$HOME/.kimi-code/config.toml"

if ! command -v kimi >/dev/null 2>&1; then
  echo "Kimi Code is not installed."
  echo "Install with:"
  echo "  curl -fsSL https://code.kimi.com/kimi-code/install.sh | bash"
  exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "Missing config: $CONFIG"
  echo "Run: kimi login    (device-code flow), then add an OpenAI provider with"
  echo "  kimi provider add <registry-url>   or edit $CONFIG directly."
  exit 1
fi

if ! grep -q '^\[models\.k3-max\]' "$CONFIG"; then
  echo "Missing model alias 'k3-max' in $CONFIG."
  echo "Expected a [models.k3-max] block bound to the Kimi provider's k3 model."
  exit 1
fi

if ! grep -q '^\[models\.sol-max\]' "$CONFIG"; then
  echo "Missing model alias 'sol-max' in $CONFIG."
  echo "Add a [models.sol-max] block bound to openai/gpt-5.6-sol at effort \"max\","
  echo "mirroring the existing [models.k3-max] block, then list it under"
  echo "[secondary_model.models] so the orchestrator can dispatch subagents on it."
  exit 1
fi

if [[ ! -f "paper-edit.toml" ]]; then
  echo "Run this from the paper repository after installing the project overlay."
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not installed. This repository has no host LaTeX; compilation and"
  echo "page counting (scripts/compile_and_count_main.py) run latexmk/pdfinfo inside"
  echo "the texlive/texlive:latest image via docker."
  exit 1
fi

if ! docker image inspect texlive/texlive:latest >/dev/null 2>&1; then
  echo "Docker image texlive/texlive:latest is not present locally. Pull it first:"
  echo "  docker pull texlive/texlive:latest"
  exit 1
fi

# A fresh session, not `-c/--continue`: --agent cannot be combined with session resume.
exec kimi --agent paper-orchestrator
