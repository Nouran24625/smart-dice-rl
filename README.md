# Smart Dice Board Game: Reinforcement Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nouran24625/smart-dice-rl/blob/main/SmartDice_RL.ipynb)

An agent learns to play a snakes-and-ladders board game in which it **chooses the dice value (1–6)** every turn. Five reinforcement-learning agents are trained and compared against two exact references on boards of 30, 50, 100 and 200 squares.

**Author:** Nouran Ahmed Ahmed Ali Elshikh (ID 320230066). AID 428 New Trends in AI, Reinforcement Learning course project.

| Agent | Family | Implementation |
|---|---|---|
| Q-Learning | Tabular, off-policy TD | from scratch (NumPy) |
| SARSA | Tabular, on-policy TD | from scratch (NumPy) |
| DQN | Deep RL, value-based | [stable-baselines3](https://stable-baselines3.readthedocs.io) |
| PPO | Deep RL, policy gradient | stable-baselines3 |
| A2C | Deep RL, actor-critic | stable-baselines3 |
| BFS | Exact shortest game (reference) | plain Python |
| Value iteration (Q\*) | Exact highest-return policy (reference) | NumPy |

## What's inside

Everything is in one notebook, [`SmartDice_RL.ipynb`](SmartDice_RL.ipynb). Each code cell is preceded by an explanation of what it does and why.

1. **MDP formulation** and documented design decisions (invalid moves, episode limit, observation encoding)
2. **A custom Gymnasium environment**, `SmartDiceEnv`, tested by hand and with SB3's `check_env`
3. **Seeded board generator** (no chains, guaranteed solvable) and a board renderer
4. **Baselines:** random, "always 6", BFS
5. **Q-Learning and SARSA** from scratch, graded against both BFS and value iteration
6. **DQN, PPO and A2C** with stable-baselines3, evaluated with the same metrics
7. **A comparison of all five agents** against environment steps
8. **All six advanced challenges:** reward design (including a reward-hacking loop), random dice, a 200-square board, dynamic boards (generalisation to unseen layouts), a once-per-game snake skip, and racing an opponent
9. **An interactive board explorer:** play any agent's game move by move and inspect every square's policy
10. **A web app** ([`app/`](app/index.html)) to watch the agents, or race them, and a **Gradio app** inside the notebook (Section 14.4) that loads the saved agents live
11. **Report:** answers to the ten project questions and the research question

## Key findings

All numbers come from the notebook and are reproducible (fixed seeds). The full tables are in [`results/RESULTS.md`](results/RESULTS.md), which the notebook generates.

- **Both tabular agents learn the exact optimal game** (4 / 5 / 6 moves on boards 30 / 50 / 100, matching BFS and value iteration) on every seed.
- **SARSA with a constant learning rate never fully settles.** Its update target uses the next action it actually takes, which is sometimes random, so its greedy policy keeps flipping between near-equal routes. A decaying learning rate makes it 100% stable.
- **The brief's reward table sits just below a reward-hacking threshold.** Raising the ladder reward from +20 to +23 (board 30) or +24 (board 100) makes the optimal policy loop ladder → snake → ladder forever instead of finishing.
- **DQN reaches the optimum on every board and seed and ends with the best whole policy** (93–100% of squares optimal), but needs 3–30× more environment steps than Q-Learning. PPO is optimal on 8/9 seeds; A2C on 6/9, and it never reaches the optimum on the 100-square board.
- **Success rate cannot measure learning here:** even a random agent finishes 100% of games within the move limit. Agents are compared on moves vs. the optimum, return, and the share of squares where they choose an optimal dice value.
- **With random dice (two dice rolled, choose one), BFS no longer applies.** RL learns a near-optimal policy from play alone. This answers the project's research question.
- **A once-per-game snake skip is worth 3.7 / 4.8 / 4.7 points of expected return** on boards 30 / 50 / 100 (random dice). The optimum spends it at every snake it reaches with the skip in hand, and sometimes picks the die that lands on a snake head on purpose. Q-Learning ends 0.9–2.6% below the optimum and does not learn to spend the skip at some snakes.
- **Racing an opponent hardly changes the best move.** Against three fixed opponents, the best response (value iteration) is the fastest single-player policy: identical on board 30, 8–10 of 18,486 decisions differ on board 50. The Challenge 1 policy loses up to 7 points of win probability because it values ladder bonuses, not arriving first. Q-Learning, rewarded only for wins and losses, ends 1.3–6.1 points below the best response. On the 100-square board (210,000 states), DQN reaches 50.6% after 2 million steps against a best response of 56.4%, still below the Challenge 1 policy (52.5%).

### Key figures

![Q-Learning against SARSA learning curves](results/figures/tabular_learning_curves.png)
Q-Learning against SARSA on each board: reward, moves and success rate per episode, and the share of squares where the greedy dice is optimal.

![The 100-square board before and after training](results/figures/board100_before_after.png)
Before training (random game) and after training (learned policies) on the 100-square board.

![All five agents against environment steps](results/figures/all_agents_learning_curves.png)
All five agents measured in environment steps: Q-Learning reaches the optimal game with the fewest steps.

![SARSA with a constant and a decaying learning rate](results/figures/sarsa_alpha_decay.png)
SARSA's greedy game keeps switching with a constant learning rate and settles once the learning rate decays.

![Random dice](results/figures/challenge1_random_dice.png)
Random dice: Q-Learning, learning from play, comes close to the exact optimum and far ahead of choosing at random.

![Steps to the optimal game against board size](results/figures/challenge5_scaling.png)
Larger boards: environment steps until Q-Learning and DQN play the optimal game, and the share of optimal squares.

![Where the snake skip is spent](results/figures/challenge2_skip_use.png)
One snake skip per game: how often each agent spends the skip when it lands on each snake with the skip still available.

![Win probability in a race](results/figures/challenge4_race_policies.png)
Racing a fixed opponent: exact win probability of the Challenge 1 policy, the fastest single-player policy, the best response and Q-Learning.

![DQN racing on the 100-square board](results/figures/challenge4_dqn_board100.png)
DQN racing the Challenge 1 policy on the 100-square board: exact win probability of its greedy policy over 2 million steps (3 seeds).

### Unseen boards (Challenge 3, Section 13.4)

One agent is trained on 500 random 50-square boards and tested on boards it has never seen. *v1* is the first run (a local view of the board ahead, 300k steps); *v2* adds per-die features, action masking and 1M steps. "Gap" is the number of extra moves compared with BFS. The block below is written by Section 15 of the notebook from the saved CSV tables.

<!-- c3-findings:start -->
- On 200 unseen boards the one-step-greedy rule solves 88.5% in the BFS number of moves (mean gap 0.12 moves). No trained network run so far beats it on both measures (mean over seeds).
- DQN v1 (300k steps): solves 42.3%, mean gap 0.86 moves.
- PPO v1 (300k steps): solves 54.0%, mean gap 1.59 moves.
- DQN v2 (1M steps): solves 32.5%, mean gap 1.88 moves.
- MaskablePPO v2 (1M steps): solves 70.8%, mean gap 0.65 moves.
- On the 23 hard boards (where the rule is not optimal) the rule's mean gap is 1.04 moves; no network run so far is lower.
- A Q-table that sees only the square cannot tell boards apart: it solves 1.0% (mean gap 88.25 moves).
- Retraining a Q-table from scratch on each new board (20 boards × 3 seeds) ends optimal in 85.0% of runs; environment steps to optimal: 2580 ± 4360 (9 seed(s) not reached).

| agent | finishes % | solved % | mean gap | hard-board gap | board30 gap | board100 gap | dense solved % |
|---|---|---|---|---|---|---|---|
| One-step-greedy rule | 100.0 ± 0.0 | 88.5 ± 0.0 | 0.12 ± 0.00 | 1.04 ± 0.00 | 0.0 ± 0.0 | 0.0 ± 0.0 | 86.0 ± 0.0 |
| Layout-blind Q-Learning | 56.3 ± 3.7 | 1.0 ± 0.4 | 88.25 ± 6.84 | 82.48 ± 10.02 | n/a | n/a | 1.2 ± 0.8 |
| DQN v1 (300k steps) | 100.0 ± 0.0 | 42.3 ± 5.4 | 0.86 ± 0.13 | 1.65 ± 0.20 | 0.0 ± 0.0 | 3.3 ± 1.2 | 34.0 ± 3.9 |
| PPO v1 (300k steps) | 99.5 ± 0.4 | 54.0 ± 5.0 | 1.59 ± 0.64 | 1.39 ± 0.22 | 0.0 ± 0.0 | 0.0 ± 0.0 | 57.7 ± 0.9 |
| DQN v2 (1M steps) | 99.7 ± 0.5 | 32.5 ± 5.5 | 1.88 ± 1.09 | 1.99 ± 0.08 | 0.3 ± 0.5 | 135.7 ± 182.7 | 24.7 ± 4.0 |
| MaskablePPO v2 (1M steps) | 99.8 ± 0.2 | 70.8 ± 3.3 | 0.65 ± 0.45 | 1.07 ± 0.11 | 0.7 ± 0.5 | 0.3 ± 0.5 | 61.2 ± 0.6 |
<!-- c3-findings:end -->

![Extra moves on unseen boards](results/figures/challenge3_gap_distribution.png)
Extra moves compared with BFS on the 200 unseen test boards, all seeds pooled.

## Report and slides

The written report and the discussion slides are in [`report/`](report/): [`SmartDice_RL_Report.docx`](report/SmartDice_RL_Report.docx) and [`SmartDice_RL_Slides.pptx`](report/SmartDice_RL_Slides.pptx). Both are generated from `results/` and the notebook, so every number matches the saved run. Title-page details and the slide theme (colours, fonts, background) are in [`report/meta.yaml`](report/meta.yaml). To rebuild them:

```bash
pip install python-docx python-pptx pyyaml pandas
python report/build_report.py
python report/build_slides.py
```

## Try the agents

**In Colab:** after *Run all*, Section 14.4 shows a Gradio app in the notebook. Pick a board, an agent and a mode (watch, random dice, or race against the agent). It loads the saved Q-tables and networks and trains nothing.

**Web app:** <https://nouran24625.github.io/smart-dice-rl/app/> (works once GitHub Pages is switched on, see below). Nothing to install: it runs the trained agents in the browser.

- **Boards:** the trained 30, 50, 100 and 200-square boards, the Challenge 3 test boards, or a new random board.
- **Watch:** step or play an agent's game, with an animated token, its path and a move log (die, square, snake or ladder, reward, return).
- **Random dice:** two dice are rolled and the agent picks one.
- **Race:** you (the TA) against an agent, turn by turn. Press the die buttons or keys 1-6.
- **Side panel:** the agent's Q-values or probabilities for each die next to the BFS-optimal die, with disagreements highlighted. With random dice BFS does not apply, so the reference is value iteration.
- **Before / after training** for every agent that learns.

The app reads `app/policies/*.json`, written by Section 14.3 of the notebook. To run it on your own computer:

```bash
python -m http.server 8000 --directory app
```

then open <http://localhost:8000>. (Opening `index.html` as a file does not work, because browsers block it from reading the JSON files.)

### Switching on GitHub Pages (once)

1. Push the branch that holds `app/` (after merging, `main`).
2. On GitHub, open the repository and click **Settings** (top bar of the repository).
3. In the left sidebar, under **Code and automation**, click **Pages**.
4. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
5. Under **Branch**, choose `main` (or `extensions-challenges` before it is merged), choose the folder **/ (root)**, and click **Save**.
6. Wait a minute or two, reload the Pages screen until it shows the site address, then open that address followed by `app/`.

GitHub Pages on a free account needs the repository to be public.

### Updating the app after a new training run

Run the notebook, unzip `smartdice_results.zip`, copy `results/app/policies/*.json` into `app/policies/`, then commit and push. (A local run of the notebook copies them there itself.)

## Run it

**Google Colab (recommended):** click the badge above, then *Runtime → Run all*. The first cell installs `gymnasium`, `stable-baselines3` and `sb3-contrib`. A full run from scratch takes a few hours on a free CPU runtime, most of it deep-RL training (the dynamic-board agents of Section 13.4 alone train for 1,000,000 steps each). On Colab, results are saved to Google Drive, and every finished run is reused, so after a disconnect just run all again and it continues where it stopped.

**Locally:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab SmartDice_RL.ipynb
```

## Repository layout

```
SmartDice_RL.ipynb          the full project: code, explanations, results, report
requirements.txt            Python dependencies
app/
  index.html                web app for trying the agents (see "Try the agents")
  policies/                 the exported agents, generated by Section 14.3
report/
  build_report.py, build_slides.py, common.py   build the report and slides from results/
  meta.yaml                 title-page details and slide theme
  *.docx, *.pptx            the built report and slides
results/
  RESULTS.md                every results table, generated by the notebook
  board_explorer.html       interactive board explorer (open in a browser)
  figures/                  all plots and board drawings
  *.csv                     summary tables
  tabular/, drl/            per-run logs, Q-tables and trained models
```

## License

MIT, see [LICENSE](LICENSE).
