# Smart Dice RL: extension plan

Working notes for adding Challenges 3, 2 and 4 and the play/export demo. Later sessions should read this
file instead of re-reading the notebook. Section numbers refer to `SmartDice_RL.ipynb`.

**Status:** 13.4 (v2 run pending), 14.3 and 14.4 done; 13.5 and 13.6 done (tabular runs, see their notes below). Fixes to existing sections (see the end)
are approved and are done alongside.

---

## 1. Notebook map

| § | Key functions / classes | Files written (cached = skipped on re-run) |
|---|---|---|
| 1 Setup | `%pip` cell; `SEED=42`, `FORCE_RETRAIN`, Drive mount → `RESULTS_DIR`, zip restore, `set_global_seed` | — |
| 2 MDP | `REWARDS`, `N_ACTIONS=6`, `MAX_STEPS_FACTOR=4`, `GAMMA=0.99`, `EXPERIMENTS` (board seeds 2030/2050/2100) | — |
| 3 Board | `Board`, `validate_board`, `make_board` | — |
| 4 Rules | `transition` | — |
| 5 BFS | `next_square`, `bfs_distances`, `optimal_action_mask`, `bfs_optimal` | — |
| 6 Env | `SmartDiceEnv` (`index` / `onehot`) | — |
| 7 Tests | `run_env_tests`, `check_env`; builds `boards` | — |
| 8 Drawing | `square_xy`, `draw_board` | `figures/{board}_bfs.png` |
| 9 Baselines | `run_episode`, `evaluate_policy`, `summarize`, `RandomPolicy`, `always_six`, `make_bfs_policy` | `day1_baselines.csv`, `figures/{board}_random_game.png` |
| 10.1–10.3 | `TabularConfig`, `epsilon_at`, `alpha_at`, `epsilon_greedy`, `playable_squares`, `value_iteration`, `qstar_action_mask`, `greedy_policy_from_q`, `evaluate_q`, `late_stability`, `convergence_episode`, `train_tabular`; globals `qstar`, `masks` | — |
| 10.4 | training loop | cached `tabular/{algo}_{board}_seed{s}.npy/_log.csv/_evals.csv` |
| 10.5–10.7 | `mean_std`, `band`, `policy_differences` | `tabular_summary(.csv,_raw.csv)`, `figures/tabular_learning_curves.png`, `figures/{board}_tabular_policies.png` |
| 10.8 | decaying-α rerun | cached `tabular/alpha_decay/*`; `tabular_alpha_ablation.csv`, `figures/sarsa_alpha_decay.png` |
| 11 | `DRL_CONFIG`, `GreedyEvalCallback`, `train_drl`, `drl_paths`, `run_or_load_drl`, `summarize_runs` | cached `drl/{algo}_{board}_seed{s}.zip/_episodes.csv/_evals.csv`; `drl_summary.csv` |
| 12 | `AGENTS`, `agent_runs`, `step_interp`, `band_steps`, auto markdown | `comparison_all_agents.csv`, `figures/all_agents_learning_curves.png` |
| 13.1 C6 | `REWARD_SCHEMES`, `loop_threshold` | `challenge6_optimal_behaviour.csv`; cached `challenge6/*_evals.csv`; `challenge6_learning_speed.csv` |
| 13.2 C1 | `DICE_PAIRS`, `PAIR_PROB`, `TwoDiceEnv`, `value_iteration_two_dice`, `evaluate_two_dice`, `train_q_two_dice` | cached `challenge1/{board}_seed{s}.npy/_evals.csv`; `challenge1_random_dice.csv`, `figures/challenge1_random_dice.png` |
| 13.3 C5 | `big` (board200 added to `bfs_moves`/`qstar`/`masks`), `qstar_game`, `steps_to_qstar_return` | cached `tabular/qlearning_board200_*`, `drl/dqn_board200_*`; `challenge5_*.csv`, `figures/challenge5_scaling.png` |
| 14.1 | `EXPLORER_TEMPLATE`, `trace_game`, `policy_from_square_actions`, `explorer_agents`, `explorer_board` | `board_explorer.html` |
| 14.2 | before/after figures, `render()` replay | `figures/{board}_before_after.png` |
| 15.1 | no-exploration ablation | `exploration_ablation.csv` (not cached before the fix) |
| 15.2–15.4 | report text + auto Q9/Q10 cell | — |
| 16 | `md_table` → `RESULTS.md`; zip of `results/` | `RESULTS.md`, `smartdice_results.zip` |

## 2. How the existing pieces work

- **Rules.** `transition(board, pos, dice, rewards)` is the single rule implementation (env, BFS, value
  iteration and tests all call it). target = pos + dice; target > N → stay, −10 (`invalid`); ladder/snake →
  jump, +20/−20; landing on N → exactly +100, terminated; else −1.
- **Env.** `SmartDiceEnv`: `Discrete(6)` (dice = a+1); obs `Discrete(N)` (`index`) or one-hot `Box(N)`
  (`onehot`); truncation after 4N moves (kept separate from `terminated`); `reset(options={"start": k})`;
  `info` = from / dice / event / steps / position.
- **Board generator.** `make_board` (seeded `default_rng`): jump lengths in [max(3, N//10), max(min+3, N//3)],
  ladders then snakes, all endpoints distinct (no chains), none on 1 or N; retries until `validate_board`
  passes (includes BFS reachability).
- **BFS.** Reverse graph over the 6 dice edges (invalid self-loops dropped), BFS from N.
  `optimal_action_mask[s,a]` = valid and `dist[next] == dist[s] − 1`.
- **Value iteration.** Precomputed next/reward/terminal arrays; iterate `Q = r + γ max Q(s')` (no future at
  the goal) to tol 1e-10. `qstar_action_mask` = within 1e-6 of the row max.
- **Tabular loop (`train_tabular`).** ε 1 → 0.05 exponentially over the first 60% of episodes, optional α decay
  on the same schedule, random tie-break. SARSA picks a′ before updating; Q-Learning updates with max, then
  picks a′. target = r if terminated (truncated still bootstraps). Every `eval_every` episodes: `evaluate_q` =
  one greedy game (deterministic) + optimal-action % vs the Q\* and BFS masks.
- **SB3.** `make_vec_env` over one-hot `SmartDiceEnv` (DQN 1 env, PPO/A2C 4), MLP [128,128], CPU, 1 thread.
  `GreedyEvalCallback` logs episodes from Monitor's `info["episode"]` and runs ~100 deterministic evaluations
  per run (one game + `predict` on every playable square's one-hot).
- **Metrics.** gap to BFS = final greedy moves − BFS moves. Optimal-action % = share of playable squares (not
  goal, not a jump start) whose greedy action is in the Q\* (or BFS) mask. Late stability = % of evaluations
  with x > 0.8·max(x) whose greedy game is exactly BFS-optimal. Episodes/steps to optimal =
  `convergence_episode`: last evaluation must be OK; first x after the last non-OK evaluation (tolerance 1 =
  near-optimal). `mean_std` uses nanmean/nanstd and notes seeds that never converged.
- **Challenge 1 (13.2).** State (square, unordered pair) indexed `(pos−1)*21 + pair` (21N states); actions
  0 = smaller die, 1 = larger; a new pair is rolled with `PAIR_PROB` after every step. Reference
  `value_iteration_two_dice` (expectation over the next pair). Q-Learning only, 20k/30k/50k episodes, evaluated
  every 2,500 episodes on 200 games, with "optimal-choice %" on states where the two dice differ in Q\*.

## 3. Plan

### Shared groundwork
- `train_tabular`, `train_drl`, `run_or_load_drl` get optional arguments (custom env / evaluation / callback /
  run name); defaults keep the original behaviour. Changed in one place only.
- `exact_policy_value(...)` (defined in 13.5, reused in 13.6): exact policy evaluation of a learned policy
  (expected return / moves / win probability), since the model is known. Noise-free gaps and convergence
  criteria; sampled games only as a check.
- Approved touches to existing cells: §13 intro table rows, cell-0 contents line, RESULTS.md `sections` list.

### 13.4 Challenge 3: dynamic board (generalisation)
- **MDP:** every `reset()` draws a new board (N=50, 5 snakes / 5 ladders) from a pool: 500 training boards,
  200 held-out test boards (different seeds; duplicate layouts removed), plus the original board50.
  `DynamicBoardEnv(SmartDiceEnv)` overrides only `reset`/`_obs`. New `local` observation: scaled distance to
  the goal + for each of the next W=18 squares an in-board flag and the signed jump displacement (fixed
  scale, independent of N, so the same model can be tested on boards 30/100). Actions, rewards, termination
  unchanged. Pools cached in `challenge3/boards.json`.
- **Optimal:** per board, BFS moves and the value-iteration Q\* game return.
- **Agents:** DQN and PPO on `local` (3 seeds); layout-blind Q-Learning (position only, trained across the
  pool; 3 seeds); Q-Learning retrained from scratch on 20 test boards × 3 seeds (adaptation cost); Random and
  one-step-greedy rule (dice whose landing square after any jump is furthest ahead).
- **Metrics on test boards:** success %, mean gap to BFS, % solved exactly, % reaching the Q\* return,
  optimal-action % (Q\*); generalisation gap (train − test); steps until the mean test gap stays ≤ 0.5;
  original board50 and cross-size boards 30 / 100.
- **Plots:** test/train learning curves vs env steps; histogram of per-board gaps; bar chart of agents; two
  unseen boards with DQN vs BFS routes.
- **v1 (done, run on Colab):** DQN and PPO, 300k steps, local view; both stayed behind the greedy rule. Cached as
  `challenge3/{dqn,ppo}_dynamic50_seed{s}.*` and still reported.
- **v2:** adds per-die features (landing progress, distance to goal, invalid flag; obs mode `local_die`),
  `MaskablePPO` (sb3-contrib) instead of PPO, 1M steps (`*_dynamic50_v2_seed{s}.*`). Extra test sets: hard boards
  (greedy rule not optimal) and 200 denser boards (8+8, `boards_dense.json`). Tables:
  `challenge3_dynamic_board.csv`, `challenge3_hard_and_dense.csv`; auto summary `challenge3/summary.md`.
- **Runtime:** tabular a few minutes; v2 deep runs roughly 1.5-2 h on Colab CPU (estimate); flag `RUN_C3_DRL`.

### 13.5 Challenge 2: one snake-skip per game
- State gains a skip bit; action = (die choice) × (spend the skip if this move lands on a snake head).
  Skipping leaves the agent on the head square with a normal −1, event `"skip"`. Two variants: chosen dice
  (12 actions; BFS on (square, skip) + VI; gain may be 0 and is reported exactly) and two dice (4 actions,
  42N states, main; VI over (square, pair, skip)).
- Q-Learning and SARSA (α 0.1 → 0.01), 3 seeds, boards 30/50/100, ~40k/60k/100k episodes.
- Metrics: exact expected return/moves and gap to VI; value of the skip (vs Challenge 1 V\*);
  optimal-choice % for the die and the skip decision separately; skip-use per snake learned vs optimal;
  episodes until exact return stays within 1% of V\*.
- Plots: learning curves vs with-skip / no-skip optimum and random; spend rate per snake; board coloured by
  spend rate. ~10–20 min.
- **Done:** two-dice version as planned, budgets raised to 120k / 180k / 300k episodes (the first run at a third of
  that stopped 2–5% below the optimum); spend rate per snake saved as `challenge2_skip_use.csv` (bar chart, no
  board colouring).

### 13.6 Challenge 4: racing an opponent
- Random dice (Challenge 1 rules); agent moves first, then a fixed opponent moves inside `step()`. State
  (my square, opponent square, my pair) = 21N². Reward +1 win / −1 loss / 0, γ=1; 4N limit = draw. No bump
  rule.
- **Opponents (three):** random choice (single die), **one-step-greedy rule (from 13.4, the brief's
  rule-based opponent)**, single-player optimum (Challenge 1 VI policy).
- Optimal = exact best response (max win probability) by vectorised VI; key comparison: race-aware vs
  race-agnostic (single-player optimum) exact win probability.
- Q-Learning 3 seeds on boards 30/50 × 3 opponents; DQN 3 seeds on board 100 vs the expert (flag).
- Metrics: exact win probability ± std, gap to best response (pp), 5,000-game check, episodes to within
  1 pp, optimal-choice %. Plots: win probability vs episodes; heatmap of where race-optimal ≠ single-player.
- **Done:** Q-Learning 200k (board30) / 400k (board50) episodes. Added a second race-agnostic policy, the fastest
  single-player policy (fewest expected moves): the best response matches it almost everywhere, so the heatmap
  was replaced by `challenge4_policy_changes.csv` and a bar chart of win probabilities.
- **DQN done:** board 100 vs the single-player optimum, 221 one-hot inputs, Section 11 settings with γ=1, 2M steps,
  3 seeds, exact win probability every 40k steps. Ends at 50.56 ± 0.41% against a best response of 56.37% (gap
  5.81 pp), below both the Challenge 1 optimum (52.50%) and the greedy rule (53.62%); still rising slowly at 2M steps.

### 14.4 Live Gradio app (done)
- Cell at the end of Section 14: board + agent + mode (watch / random dice / race), drawn with `draw_board`,
  with a move log. Loads saved seed-0 Q-tables and networks on every new game; lists only saved runs;
  `share=False`. Boards: 30/50/100/200 and the first five Challenge 3 test boards.
- The Section 13.4 numbers in Section 15 and the README block between the `c3-findings` markers are written by
  the code cell after Q10 from the saved CSVs (`[pending v2 run]` where v2 rows are missing). The committed
  Challenge 3 CSVs in `results/` are from the v1 Colab run.

### 14.3 Exporting the agents + web app (done)
- In addition to the Gradio cell there is a static web app, `app/index.html` (no build step), served by GitHub Pages from the
  repository root (`/app/`).
- Section 14.3 writes `RESULTS_DIR/app/policies/` (copied to `app/policies/` on local runs): `index.json`,
  `core_board{30,50,100,200}.json`, `twodice_board{30,50,100}.json`, `dynamic_board50.json` (seed-0 network
  weights + feature spec, v2 if trained, else v1; test and dense boards). It validates them by replaying games
  from the JSON.
- The committed `app/policies/` was generated from the saved runs in `results/` plus the Challenge 3 **v1** runs.
  After v2 is trained on Colab, copy the new JSON files into `app/policies/`.
- Not exported yet: `skip_*.json`, `race_*.json` (13.5 and 13.6 are written but not added to the app). The app's Race mode is
  TA vs agent under the core or two-dice rules, not the Challenge 4 agent.

## 4. Problems found in existing sections (approved fixes)
1. Report Q9 has hand-typed DQN board-200 numbers (94.9%, ≈54,500 steps) that disagree with
   `challenge5_board200.csv` (93.1%, 81,500). Fix: generate them from the CSVs.
2. 15.1 retrains its 9 no-exploration runs every time. Fix: cache them.
3. Challenge 1 table shows means without ± std, never shows the optimal-choice %, and has Q-Learning only.
   Fix: add ± std and optimal-choice %, and add SARSA if it costs under ~10 min extra.
