# Kimi Code + Kimi K3 + GPT-5.6 Sol Max paper editor (set-attention project)

This bundle installs a transparent two-model editing workflow for compressing the
set-attention NeurIPS manuscript to a 9-page main-text limit while preserving
mathematical logic, claim scope, experimental attribution, numerical results, negative
results, and model/task distinctions.

This copy of the bundle is pre-customized for this repository
(`/home/iarroyof/set-attention`, branch `mrp-lca-cmp-sd`). You should not need to resolve
any file-path, venue, or build-tooling ambiguity yourself — read this file and
`project-overlay/paper-edit.toml` and proceed.

## Relationship to the existing `\ifconfcut` build — READ THIS FIRST

This repository already contains a long-form/conference LaTeX split built during an
earlier closeout pass (task T5):

```text
out/final_paper_bundle/overleaf_ready/
  example_paper.tex             # long-form master entry point (\ifconfcut false)
  example_paper_conference.tex  # conference entry point (\ifconfcut true)
  paper_body.tex                # shared body, \newcommand macros + \ifconfcut branches
  example_paper_conference_flat.tex   # <-- this workflow's source_tex, see below
  example_paper.bib
```

**Do not read, edit, or propose edits to `example_paper.tex`,
`example_paper_conference.tex`, or `paper_body.tex` as part of this workflow.** They
belong to that separate, already-completed effort. Neither `example_paper.tex` nor
`example_paper_conference.tex` is a valid target for `source_tex` anyway: both files only
contain `\input{paper_body}` and never a literal `\bibliography{...}`, which
`scripts/compile_and_count_main.py` needs to find in order to mark the end of the main
text.

Instead, `source_tex` is `example_paper_conference_flat.tex` — a flattened,
self-contained snapshot that inlines every `\newcommand` macro and resolves every
`\ifconfcut` branch for the conference (`confcut=true`) case, so this workflow has one
linear file with no macros or conditionals to reason about. It was generated once and
verified: `pdftotext -layout` output from compiling it is byte-for-byte identical to
`pdftotext -layout` output from compiling the live conference build. It already reflects
the T5 compression pass, so it starts at roughly 21 content pages (not the ~32-page
long-form master) — the actual target for this workflow is going from ~21 pages to 9,
not from ~32.

If `example_paper_conference_flat.tex` is ever missing or stale (i.e. `paper_body.tex`
or the `\ifconfcut` branches have changed since it was generated), regenerate it from
`paper_body.tex` and the preamble of `example_paper_conference.tex` before starting —
do not attempt this workflow against a stale flattened copy, and do not fall back to
`example_paper.tex`/`example_paper_conference.tex` directly.

## Model roles

- **Kimi K3 Max**: semantic architect and semantic-drift auditor.
- **GPT-5.6 Sol Max**: primary orchestrator, scientific reviewer, actual prose editor,
  and surgical repair model.
- The orchestrator MUST call the exact model aliases configured below. It MUST stop
  rather than silently substitute another model.

## What gets installed into the paper repository

```text
.kimi-code/
  AGENTS.md
  agents/
    paper-orchestrator.md
    semantic-architect.md
    semantic-auditor.md
    scientific-reviewer.md
    scientific-editor.md

paper-edit.toml
PAPER_GUARDRAILS.md
prompts/
  COLD_START.md
scripts/
  paper_metrics.py
  compile_and_count_main.py
  run_paper_editor.sh
```

At runtime the workflow creates `.paper-edit/` at the repository root for ledgers,
audits, manifests, working copies, and compilation metadata. The original manuscript
(`example_paper_conference_flat.tex`, and by extension `example_paper.tex`,
`example_paper_conference.tex`, `paper_body.tex`) is never overwritten.

## No host LaTeX — everything compiles through Docker

This machine has no host `pdflatex`/`latexmk`. Every build in this repository already
goes through the `texlive/texlive:latest` Docker image (see
`scripts/compile_paper_bundle.sh` at the repository root for the same pattern).
`project-overlay/scripts/compile_and_count_main.py` follows that convention: it shells
out to `docker run ... texlive/texlive:latest latexmk ...` internally. You do not need to
put `latexmk` on `PATH` yourself. You do need:

```bash
docker pull texlive/texlive:latest   # if not already present
```

`scripts/run_paper_editor.sh` checks for `docker` and for the image before launching
Kimi Code, and fails fast with a clear message if either is missing.

## 1. Install Kimi Code

Current Kimi Code installation command for Linux/macOS:

```bash
curl -fsSL https://code.kimi.com/kimi-code/install.sh | bash
```

Verify:

```bash
kimi --version
```

## 2. Install this project overlay

From the extracted bundle directory:

```bash
bash install_into_repo.sh /home/iarroyof/set-attention
```

This copies the `project-overlay` files into the repository root. Existing files are
not overwritten unless you explicitly answer yes. `project-overlay/paper-edit.toml` is
already filled in for this repository (see below) — do not need to overwrite it with a
generic template.

After installing, append `project-overlay/GITIGNORE_SNIPPET.txt` to the repository's
top-level `.gitignore` (once). `.paper-edit/` and `__paperedit_count_*` are new paths
at the repo root, unrelated to the already-gitignored `out/` tree.

## 3. Model aliases (Kimi and OpenAI providers)

The installed `kimi` CLI here has **no `--config-file` flag** — `kimi --help` confirms
there is a single provider/model config at `~/.kimi-code/config.toml`. Do NOT run
`setup_provider_config.sh` for this repository: it writes a separate
`~/.kimi-code/paper-edit-config.toml` file that the real CLI never reads. That script
is kept in the bundle only for a from-scratch machine that has no Kimi Code config yet.

On this machine, `~/.kimi-code/config.toml` is already authenticated (Kimi provider via
OAuth under `managed:kimi-code`, OpenAI provider already added) and already defines a
`k3-max` model alias:

```toml
[models.k3-max]
provider = "managed:kimi-code"
model = "k3"
support_efforts = [ "low", "high", "max" ]
[models.k3-max.overrides]
default_effort = "max"
```

This matches Kimi K3 Max exactly — no change needed for it. `sol-max` does not exist yet
and must be added, mirroring the same pattern against the existing `openai/gpt-5.6-sol`
entry:

```toml
[models.sol-max]
provider = "openai"
model = "gpt-5.6-sol"
protocol = "openai_responses"
max_context_size = 1050000
max_input_size = 922000
max_output_size = 128000
capabilities = [ "image_in", "thinking", "tool_use" ]
display_name = "GPT-5.6 Sol (max)"
support_efforts = [ "low", "medium", "high", "xhigh", "max" ]
off_effort = "none"
[models.sol-max.overrides]
default_effort = "max"
```

and add it next to the existing `k3-max` line in `[secondary_model.models]` so the
orchestrator can dispatch subagents on it:

```toml
[secondary_model.models]
k3-max = "K3 pinned to max effort for the hardest subagent tasks"
sol-max = "GPT-5.6 Sol pinned to max effort for the primary editor role"
```

`default_model` in `~/.kimi-code/config.toml` is already `openai/gpt-5.6-sol-xhigh` —
i.e. the top-level session already runs as Sol by default, matching the README's
"GPT-5.6 Sol Max is primary orchestrator" role. `run_paper_editor.sh` checks that both
`k3-max` and `sol-max` are present before launching and fails fast with a clear message
if either is missing.

## 4. Source and venue are already configured

`project-overlay/paper-edit.toml`, once installed, already has:

```toml
source_tex = "out/final_paper_bundle/overleaf_ready/example_paper_conference_flat.tex"
working_tex = "out/final_paper_bundle/overleaf_ready/paper_9p_neurips.tex"
venue = "NeurIPS"
hard_main_text_pages = 9
```

along with pointers to this paper's vocabulary-contract table, claim/evidence audit
record, and seed guardrails file (see the comments in that file). Only change
`source_tex` if the flattened snapshot has been regenerated at a different path — see
"Relationship to the existing `\ifconfcut` build" above.

## 5. Launch

From `/home/iarroyof/set-attention`:

```bash
bash scripts/run_paper_editor.sh
```

This launches a fresh session (not `-c`/`--continue` — the real CLI's `--agent` flag
cannot combine with session resume):

```bash
kimi --agent paper-orchestrator
```

`--agent paper-orchestrator` is discovered from `.kimi-code/agents/paper-orchestrator.md`
once the project overlay is installed at the repository root (step 2). Then paste the
contents of `prompts/COLD_START.md`.

If a Kimi Code session is already running in this repository in the default/generic
agent, it cannot be switched into the `paper-orchestrator` profile in place — start a new
one as above instead.

For a browser UI while keeping all sessions and files local:

```bash
kimi web
```

and start a session from the paper repository with the same agent/configuration
settings.

## Workflow and approval gates

The orchestrator follows this order:

1. **Baseline / inventory** — locate source, compile if possible, record page/word/floats.
2. **Kimi K3 Max: semantic contract** — claim ledger and dependency map. No rewriting.
3. **Kimi K3 Max: compression map** — KEEP / MERGE / MOVE / DELETE proposals. No rewriting.
4. **GPT-5.6 Sol Max: adversarial plan review** — reject unsafe cuts.
5. **USER CHECKPOINT** — present the plan and wait before editing manuscript prose.
6. **GPT-5.6 Sol Max: edit a working copy** — no modification of the source.
7. **Compile and measure** — record actual main-text page count.
8. **Kimi K3 Max: semantic diff** — original vs compressed version.
9. **GPT-5.6 Sol Max: surgical repairs only**.
10. Repeat 7–9 until page target is met and no critical/high drift remains.
11. **Independent final audits** — Kimi K3 Max and Sol Max separately.
12. Stop with a complete artifact manifest and unresolved issues, if any.

## Transparency

Every phase produces a file under `.paper-edit/` at the repository root. The expected
core artifacts are:

```text
00-baseline.md
01-claim-ledger.md
02-compression-map.md
03-sol-plan-review.md
04-approved-edit-manifest.md
05-semantic-audit-kimi.md
06-repair-log.md
07-final-audit-kimi.md
08-final-audit-sol.md
CHANGELOG.md
paper_9p_neurips.tex
```

The orchestrator logs, for every subagent call:

- phase;
- subagent name;
- required model alias;
- source and output paths;
- purpose;
- whether manuscript writes are permitted.

## Safety / scientific-integrity principles

- Do not change `example_paper_conference_flat.tex`, or any of
  `example_paper.tex` / `example_paper_conference.tex` / `paper_body.tex`.
- Do not use web research to "improve" scientific claims during compression.
- Do not invent or silently correct citations, equations, numerical values, or experiment settings.
- Do not strengthen cautious claims merely to shorten them.
- Do not merge local-routing, global-routing, MQAR, repeated-bigram AR, or LCA evidence.
- A result moved to the appendix is not considered preserved in the 9-page main text if it is
  necessary to support a headline claim.
- LaTeX layout tricks may be used only after semantic compression and only if they respect
  NeurIPS formatting rules.
- If an ambiguity cannot be resolved from the source manuscript, stop and ask the author.

## Notes about page counting

`scripts/compile_and_count_main.py` makes a temporary full-manuscript copy in the same
directory as the source, inserts a main-text-end label immediately before
`\bibliography{...}`, compiles the temporary copy with `latexmk` inside the
`texlive/texlive:latest` Docker container (mounting this git repository's root at the
same absolute path so relative includes and the `.bib` file resolve correctly), and
extracts the page number from the `.aux` file. It never edits the source. It also reports
total PDF pages via `pdfinfo`, run the same way.

This assumes the bibliography starts with `\bibliography{...}` and that page numbering
has not been reset before it — true for `example_paper_conference_flat.tex`. If pointed
at `example_paper.tex` or `example_paper_conference.tex` instead (which you should not
do — see above), the script will fail with an explicit error explaining why, rather than
silently miscounting.

## Recommended Git practice

Before editing:

```bash
git status
git switch -c neurips-9page-compression
```

Do not commit `.paper-edit/`, API configs, or Kimi session traces (see
`project-overlay/GITIGNORE_SNIPPET.txt`). The uncommitted `example_paper_conference_flat.tex`
snapshot itself should be committed once, as a normal tracked file (the same way other
`overleaf_ready/*` sources are force-added despite `out/` being gitignored — see the
repository's existing practice of `git add -f` for that directory), before starting the
first Kimi/Sol session, so the frozen baseline SHA-256 corresponds to a real commit.
