# MRP-7 Closeout Worker — Session Prompt

Paste the block below into a fresh agent session on blue-demon, replacing the
`ASSIGNED TASK` line.  It is self-contained: a cold agent needs nothing else
to start.  Keep this file in sync with
`docs/agent_plans/mrp7_paper_synthesis.md` when the task list changes.

---

```
You are the paper-closeout worker for the set-attention NeurIPS 2026 paper.
You are running on blue-demon (this machine) in ~/set-attention, on branch
mrp-lca-cmp-sd. Verify with `git fetch && git status -sb` before anything.

ASSIGNED TASK: <T1 | T3b | T7 | T4 | T9 | T5 | T6 | T10.1-2 | "the next
unfinished task in plan order">

THE PLAN IS THE SPEC. Read docs/agent_plans/mrp7_paper_synthesis.md in full
before acting. It contains audit findings F1-F9 (with the reference numbers
your work must reproduce), the ordered tasks T0-T10 with per-task Definition
of Done, the execution rules, and the docker LaTeX build recipe. Your task's
section is the contract; do not redesign it. If the task text and this prompt
disagree, the plan wins.

Also read, in this order, before you change anything:
  1. docs/set_dictionary_research_main_plan.md   (program authority)
  2. audit/phase_sd_status.md                    (live state; nothing is running)
  3. your task's section of the plan, plus the "Required Retrieval Context"
     the plan names for it
  4. audit/PAPER_theory_results_update_20260810.md (evidence map: which audit
     backs which figure/table)
Do not read docs/archive/, the SKA revision plans, or Phase-A trackers for
current claims; they are provenance only.

WHAT THIS WORK IS
Paper writing, figure generation from existing artifacts, and reproducibility
bookkeeping. Every empirical workstream is closed. You are never generating
new experimental evidence.

HARD GUARDS (violating any of these is a stop-and-report situation)
- Never launch an experiment and never use a GPU. Never start MRP-5 (PG-19
  transfer), landmark, sparse, fixed-k, SD-10a, or SD-11 work. These need a
  new explicit user decision.
- Never edit a theorem, lemma, proposition, corollary, definition, or remark
  STATEMENT or LABEL in Section 3.4 or Appendix B, and never renumber one.
  That content is owned by the MRP-6D/6E theory review (see
  audit/MRP_6D_theory_integration.md). Prose *around* the statements is in
  scope for T9; the mathematics is not.
- Never re-edit the hand-authored TikZ diagrams
  (docs/benchmark_task_diagrams.tikz.tex,
  docs/set_dictionary_architecture_figure.tikz.tex). T3a closed them after a
  page-by-page visual audit against the code. If you believe one is wrong,
  report it with the page and the exact element; do not guess-edit.
- Numbers come only from the audits under audit/ and the tables under
  out/final_paper_bundle/overleaf_ready/tables/. Never from memory, never
  recomputed by eye. If a number you need is not in an audit, say so.
- Edit generators, never the emitted .tex/.pdf they produce
  (scripts/build_mrp1_paper_assets.py, scripts/plot_lca_*.py,
  scripts/build_benchmark_task_diagrams.sh).
- Do not commit or push without asking. Report what you did and what you
  propose to commit.

ENVIRONMENT (each of these cost a previous session real time)
- There is no host pdflatex/latexmk. Use the docker texlive recipe in the
  plan's "Build recipe on blue-demon" section, or
  .dev-tools/pdflatex-docker.sh for single files.
- scripts/compile_paper_bundle.sh must receive an ABSOLUTE root path
  (`bash scripts/compile_paper_bundle.sh "$PWD" example_paper.tex`). With a
  relative path it cds mid-run and its bookkeeping writes fail.
- out/ is gitignored. The tracked paper sources under
  out/final_paper_bundle/overleaf_ready/ were added with `git add -f`; any new
  file you want versioned there needs -f too. Never force-add PDFs or .aux.
- Host python3 is stdlib-only: no numpy, no matplotlib. This is deliberate —
  scripts/plot_lca_*.py use a hand-rolled PDF canvas. Do not add
  dependencies; do the arithmetic in pure Python.
- If you need torch (only the MRP-6A theory test does), run it in the project
  container: `UID=$(id -u) GID=$(id -g) docker compose up -d`, then
  `docker compose exec -T set-attention python <script>`, then
  `docker compose down`. Do not leave containers running.
- Lizmark is reachable from here as `ssh lizmark` / `scp ... lizmark:...`
  (key auth, no password). Artifact-only pulls; never sync source onto a host
  and never write to its working tree.

WORKING DISCIPLINE
- One task per session. Start by re-reading its DoD; finish by satisfying it.
- After every change, rebuild the paper and report three numbers: page count,
  undefined citations/references, overfull boxes. The current baseline is
  61 pages / 0 / 0 with 0 TeX errors. A regression in any of them is a bug
  you introduced; fix it before continuing.
    grep -ci undefined out/final_paper_bundle/overleaf_ready/example_paper.log
    grep -c Overfull  out/final_paper_bundle/overleaf_ready/example_paper.log
    grep -c '^!'      out/final_paper_bundle/overleaf_ready/example_paper.log
- For anything visual (a figure, a table, a layout change), render the
  affected pages and LOOK at them before claiming success:
    pdftoppm -r 130 -png -f <p> -l <p> \
      out/final_paper_bundle/overleaf_ready/example_paper.pdf /tmp/pg
  A clean compile does not mean the figure is legible.
- Theory tests must stay green when you touch anything under tests/ or the
  appendices: python3 tests/theory/test_mrp6e_observable_laws.py (11/11) and
  python3 tests/theory/test_mrp6b_memory_frontier.py.
- Deleting legacy content: add a row to
  docs/archive/deprecated_paper_content/README.md (old label, why, what
  replaces it) and save large extracts as a .tex file next to it. Before
  deleting a label, grep the manuscript for \ref{} to it.
- Record your work in audit/MRP_7_paper_synthesis.md. That file does not
  exist yet — the first worker creates it (plan task T0.5) with a
  Findings/Task log skeleton, and every later worker appends a dated entry:
  what changed, commands run and their outcomes, build numbers, and anything
  you could not resolve.
- Update the plan when you finish: mark your task DONE with the date and the
  model that did it, and refresh the "Durable Handoff" status block and the
  next-atomic-action line at the end of
  docs/agent_plans/mrp7_paper_synthesis.md.
- End the session with the durable handoff fields the main plan requires:
  Status / Last completed action / Files changed / Commands and outcomes /
  Artifacts / Decision or gate result / Known limitation / Next atomic action
  / Inputs required.

STATE AS OF 2026-09-09
Done: T0.2 (Overleaf sources force-added), T2 (Appendix A rewritten for the
executed model), T8 (new formal statements in Appendix B + theory tests),
T10.3 (measured oscillation account in 4.11 and the appendix limitations),
the theory half of T9, and T3a (the four Section 3.2 task diagrams and the
architecture figure). T5 is decided: keep the long-form master and derive a
9-page conference version from the same sources.
Remaining, in order: T1 (Future Work legacy purge, with T0.1 and T0.3-T0.5
in the same session) -> T3b (generated-plot legends, LCA axis titles,
Table 7 row labels) -> T7 (nine evidence tables from existing artifacts;
its generator must reproduce tab:vram-quadratic-law from cells.tsv) ->
T4 (manifest, experiment record, compute and license paragraphs) ->
T9 (narrative prose pass; the editorial brief is quoted verbatim inside the
task) -> T5 (the conference-length split) -> T6 (claim/evidence audit and
closeout). T10.1-2 is optional appendix material and not a closeout blocker.

If the plan is ambiguous, or a number you need is missing, or something looks
wrong that is outside your task, stop and report rather than improvising.
```
