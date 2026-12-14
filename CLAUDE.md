# Smart Dice RL — project rules for Claude Code

## Project
RL course project (author: Nouran Ahmed Ahmed Ali Elshikh, ID 320230066). Snakes-and-ladders where the agent
chooses the dice value 1–6. Everything lives in SmartDice_RL.ipynb; results tables are generated into
results/ (RESULTS.md, CSVs, figures). The assignment brief is in docs/brief.txt
(core: ≥3 algorithms, boards 30/50/100, plots; advanced challenges 1–6; demo before/after training).

## Hard rules
- Target runtime is Google Colab (not Jupyter/local Jupyter). Keep the first-cell installs and the
  Google-Drive save/resume logic working: every expensive run must be cached and skipped on re-run.
- Keep the existing style: a markdown cell explaining what and why before every code cell; plain, precise
  English; numbered sections. Do not renumber or rewrite existing sections unless asked — append new ones.
- Reuse existing code (SmartDiceEnv, board generator, BFS, value iteration, training loop, evaluation
  metrics) instead of duplicating it. If something must change, change it in one place.
- Fixed seeds everywhere. Report mean ± std over seeds (≥3 for tabular/deep, 5 if cheap).
- NEVER invent, estimate or hand-edit result numbers. Every number in markdown/README must come from a run
  and ideally be printed by code (generate tables from CSVs).
- Exact references (BFS / value iteration) are the ground truth for "optimal"; always report the gap to them.
- Keep runs CPU-friendly (free Colab CPU) unless a step says GPU.
- After each task: run a quick smoke test (tiny budgets) locally, then tell me exactly what to run on Colab.
- Save usage: when reading the .ipynb, read only cell sources (strip outputs with a small script);
  never load outputs or embedded images.

## Layout
SmartDice_RL.ipynb   main notebook
results/             generated tables, figures, per-run logs/models
app/                 (new) static TA web app — index.html + policies/*.json
docs/                assignment brief
