"""report/SmartDice_RL_Report.docx, following the sections of the project brief.

    python report/build_report.py

Every number comes from results/, app/policies/ or the notebook (see common.py). Text edits belong in
this file: a rebuild overwrites the .docx.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from common import (ALGOS, BOARDS, DRL, FIG, REFERENCES, Results, cite, drl_settings, load_meta, num,
                    RES, pct, pm, slash)

OUT = Path(__file__).parent / "SmartDice_RL_Report.docx"


class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Inches(1))
        normal = self.doc.styles["Normal"]
        normal.font.name, normal.font.size = "Calibri", Pt(11)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.1
        self.tables = self.figures = 0
        self.labels: dict[str, str] = {}
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        p._p.append(field)

    def heading(self, text: str, level: int = 1) -> None:
        self.doc.add_heading(text, level)

    def text(self, *paragraphs: str) -> None:
        for paragraph in paragraphs:
            self.doc.add_paragraph(paragraph)

    def rich(self, parts: list[tuple[str, bool]]) -> None:
        p = self.doc.add_paragraph()
        for text, bold in parts:
            p.add_run(text).bold = bold

    def qa(self, question: str, *answer: str) -> None:
        p = self.doc.add_paragraph()
        p.add_run(question).bold = True
        p.paragraph_format.keep_with_next = True
        self.text(*answer)

    def bullets(self, items: list[str]) -> None:
        for item in items:
            self.doc.add_paragraph(item, style="List Bullet")

    def equation(self, text: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.font.name, run.font.size, run.italic = "Cambria Math", Pt(11), True

    def table(self, header: list[str], rows: list[list], caption: str, size: float = 9,
              widths: list[float] | None = None, key: str | None = None) -> None:
        self.tables += 1
        if key:
            self.labels[f"T:{key}"] = f"Table {self.tables}"
        p = self.doc.add_paragraph(f"Table {self.tables}. {caption}", style="Caption")
        p.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, values in enumerate([header, *rows]):
            cells = table.rows[0].cells if i == 0 else table.add_row().cells
            for j, (cell, value) in enumerate(zip(cells, values)):
                cell.text = str(value)
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(size)
                cell.paragraphs[0].paragraph_format.space_after = 0
                if widths:
                    cell.width = Inches(widths[j])
        self.doc.add_paragraph()

    def figure(self, name: str, caption: str, width: float = 6.3, key: str | None = None) -> None:
        self.figures += 1
        if key:
            self.labels[f"F:{key}"] = f"Figure {self.figures}"
        self.doc.add_picture(str(FIG / name), width=Inches(width))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        self.doc.add_paragraph(f"Figure {self.figures}. {caption}", style="Caption")

    def resolve(self) -> None:
        """Replace [[T:key]] and [[F:key]] with the table or figure number."""
        import re
        for p in self.doc.paragraphs:
            for run in p.runs:
                if "[[" in run.text:
                    run.text = re.sub(r"\[\[([TF]:[\w-]+)\]\]", lambda m: self.labels[m.group(1)], run.text)

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def df_rows(df, columns) -> list[list[str]]:
    return [["" if pd.isna(v) else str(v) for v in row] for row in df[columns].itertuples(index=False)]


def seeds_won(value: str) -> tuple[int, int]:
    a, b = str(value).split("/")
    return int(a), int(b)


# ---------------------------------------------------------------------------- facts used in the text
class Facts:
    """Numbers that the text quotes, each read from the results once."""

    def __init__(self, r: Results):
        self.r = r
        self.bfs = [r.board(b)["bfs"] for b in BOARDS]
        self.n = [r.board(b)["n"] for b in BOARDS]
        self.playable = [len(r.board(b)["playable"]) for b in BOARDS]
        self.disagree = [r.mask_disagreement(b) for b in BOARDS]
        self.diffs = [r.policy_differences(b) for b in BOARDS]
        self.loops = r.loop_thresholds()
        self.b200 = r.board200_game()
        comp = r.table("comparison_all_agents")
        self.optimal_seeds = {}
        for agent in ("Q-Learning", "SARSA", *DRL.values()):
            won = [seeds_won(v) for v in comp[comp.agent == agent]["optimal seeds"]]
            self.optimal_seeds[agent] = (sum(a for a, _ in won), sum(b for _, b in won))
        self.steps = {(b, a): r.get("comparison_all_agents", "steps to optimal", board=b, agent=a)
                      for b in BOARDS for a in ("Q-Learning", "SARSA", *DRL.values())}
        ratios = [self.steps[(b, "DQN")].mean / self.steps[(b, "Q-Learning")].mean for b in BOARDS]
        self.dqn_ratio = (min(ratios), max(ratios))
        base = r.table("day1_baselines")
        self.random_moves = [base[(base.board == b) & (base.policy == "Random")]["avg moves"].iloc[0] for b in BOARDS]
        self.random_snakes = [base[(base.board == b) & (base.policy == "Random")]["snakes/game"].iloc[0] for b in BOARDS]
        self.random_success = [base[(base.board == b) & (base.policy == "Random")]["success %"].iloc[0] for b in BOARDS]
        self.always6 = {b: base[(base.board == b) & (base.policy == "Always 6")].iloc[0] for b in BOARDS}
        self.bfs_ladders = [base[(base.board == b) & (base.policy == "BFS")]["ladders/game"].iloc[0] for b in BOARDS]
        c1 = r.table("challenge1_random_dice")
        self.c1 = {b: {p: c1[(c1.board == b) & c1.policy.str.startswith(p)].iloc[0]
                       for p in ("Random choice", "Always larger die", "Value-iteration optimum", "Q-Learning")}
                   for b in BOARDS}
        self.tab = {(b, a): r.row("tabular_summary", board=b, algorithm=a) for b in BOARDS for a in ALGOS.values()}
        self.alpha = r.table("tabular_alpha_ablation")
        self.expl = r.table("exploration_ablation")
        self.speed = r.table("challenge6_learning_speed")
        self.c3 = r.table("challenge3_dynamic_board").set_index("agent")
        self.c3_hard = r.table("challenge3_hard_and_dense").set_index("agent")
        self.c3_retrain = r.table("challenge3_retrain_per_board").iloc[0]
        self.c5 = r.table("challenge5_board200").set_index("agent")
        self.c2_val = r.table("challenge2_value_of_skip").set_index("board")
        self.c2 = r.table("challenge2_snake_skip")
        self.c2_use = r.table("challenge2_skip_use")
        self.c4 = r.table("challenge4_race")
        lates = [pm(self.tab[(b, "SARSA")]["late stability %"]).mean for b in BOARDS]
        self.sarsa_worst_late = min(zip(lates, BOARDS))

    def tab_value(self, board, algo, column) -> pm:
        return pm(self.tab[(board, algo)][column])

    def alpha_value(self, board, algo, alpha_prefix, column):
        a = self.alpha
        return pm(a[(a.board == board) & (a.algorithm == algo) & a.alpha.str.startswith(alpha_prefix)][column].iloc[0])

    def expl_value(self, board, default: bool, column):
        e = self.expl
        rows = e[(e.board == board) & (e.exploration.str.contains("default") == default)]
        return pm(rows[column].iloc[0])

    def speed_value(self, board, scheme, column):
        s = self.speed
        return pm(s[(s.board == board) & (s.scheme == scheme)][column].iloc[0])


    def c4_text(self) -> list[str]:
        t = self.c4.set_index(["board", "opponent", "my policy"])
        ch = self.r.table("challenge4_policy_changes")
        boards = list(dict.fromkeys(self.c4.board))
        opps = list(dict.fromkeys(self.c4.opponent))
        agn = {(b, o): pm(t.loc[(b, o, "single-player optimum (race-agnostic)"), "gap to best response (pp)"]).mean
               for b in boards for o in opps}
        fast = {(b, o): pm(t.loc[(b, o, "fastest single-player policy (race-agnostic)"), "gap to best response (pp)"]).mean
                for b in boards for o in opps}
        ql = {(b, o): pm(t.loc[(b, o, "Q-Learning (3 seeds)"), "gap to best response (pp)"]).mean for b in boards for o in opps}
        reached = [(b, o) for b in boards for o in opps
                   if pm(t.loc[(b, o, "Q-Learning (3 seeds)"), "episodes to within 1 pp"]).mean is not None]
        diff_fast = {b: (int(ch[ch.board == b]["best response differs from the fastest policy"].min()),
                         int(ch[ch.board == b]["best response differs from the fastest policy"].max()),
                         int(ch[ch.board == b]["decisions where the die matters"].iloc[0])) for b in boards}
        diff_c1 = {b: int(ch[ch.board == b]["best response differs from the Challenge 1 optimum"].max()) for b in boards}
        rng = lambda d: f"{d[0]}" if d[0] == d[1] else f"{d[0]}-{d[1]}"
        return [
            "Racing barely changes the best move. The best response picks another die than the fastest "
            "single-player policy in "
            + " and ".join(f"{rng(diff_fast[b])} of {diff_fast[b][2]:,} decisions on {b}" for b in boards)
            + (", and the two have the same win probability to two decimals. The " if max(fast.values()) < 0.005 else
               f", and the fastest policy is at most {max(fast.values()):.2f} percentage points behind it. The ")
            + "Challenge 1 optimum is a different matter: it disagrees with the best response in up to "
            + " and ".join(f"{diff_c1[b]:,} decisions on {b}" for b in boards)
            + f" and loses {min(agn.values()):.2f} to {max(agn.values()):.2f} points of win probability, because "
            "it maximises its discounted return, ladder bonuses included, not its chance of arriving first. In a "
            "race without capturing, what matters is the objective, not where the opponent stands.",
            f"Q-Learning, learning only from wins and losses, ends {min(ql.values()):.1f} to {max(ql.values()):.1f} "
            "points below the best response. "
            + (f"It stayed within 1 point in {len(reached)} of the {len(ql)} board and opponent settings. " if reached else
               "No run stayed within 1 point of the best response. ")
            + "Its win probability rises quickly and then creeps up slowly until the end of training "
            "([[F:c4curves]]). The reward arrives only at the end of a race and the table has 21N² states "
            "(52,500 on board50), so most states are seen rarely; this is the likely reason.",
        ]

    def c4_dqn_text(self) -> str:
        t = self.r.table("challenge4_dqn_board100").set_index("my policy")
        dqn = t[t.index.str.startswith("DQN")].iloc[0]
        best = float(t.loc["best response (value iteration)", "exact win %"])
        agn = float(t.loc["single-player optimum (race-agnostic)", "exact win %"])
        fast = float(t.loc["fastest single-player policy (race-agnostic)", "exact win %"])
        rule = float(t.loc["one-step-greedy rule", "exact win %"])
        win, gap = pm(dqn["exact win %"]), pm(dqn["gap to best response (pp)"])
        within = pm(dqn["steps to within 1 pp"])
        ev = pd.concat([pd.read_csv(p) for p in sorted((RES / "challenge4").glob("dqn_board100_*_evals.csv"))])
        curve = ev.groupby("env_steps")["exact win %"].mean()
        mid = int(curve.index[len(curve) // 2])
        half = float(curve.loc[mid])
        others = (("the Challenge 1 optimum", agn), ("the one-step-greedy rule", rule))
        beats = [name for name, v in others if win.mean > v]
        behind = [name for name, v in others if win.mean <= v]
        return (
            f"On board100 the best response wins {best:.2f}% against the single-player optimum, the fastest "
            f"single-player policy {fast:.2f}% and the Challenge 1 optimum {agn:.2f}% ([[T:c4dqn]]). DQN ends at "
            f"{win.mean:.2f}%, {gap.mean:.2f} points below the best response"
            + (f", ahead of {' and '.join(beats)}" if beats else "")
            + (f"{' but' if beats else ','} behind {' and '.join(behind)}" if behind else "")
            + ". "
            + (f"It stayed within 1 point of the best response after {num(within.mean)} steps on average"
               + (f" ({within.missed} seed(s) never did)" if within.missed else "") + ". "
               if within.mean is not None else "No seed stayed within 1 point of the best response. ")
            + f"The curve was still rising: {half:.1f}% at {num(mid)} steps and {win.mean:.1f}% at the end "
            "([[F:c4dqncurve]]), so more training would likely close part of the gap."
        )

    def c2_row(self, board: str, policy: str) -> pd.Series:
        t = self.c2[self.c2.board == board]
        return t[t.policy.str.startswith(policy)].iloc[0]

    def c2_text(self) -> list[str]:
        v = self.c2_val
        value = [v.loc[b, "two dice: value of the skip"] for b in BOARDS]
        share = [100 * value[i] / v.loc[b, "two dice: V* with skip"] for i, b in enumerate(BOARDS)]
        rule = "Challenge 1 optimum, skip at the first snake"
        captured = [100 * (pm(self.c2_row(b, rule)["exact return"]).mean - v.loc[b, "two dice: V* without skip (Challenge 1)"])
                    / v.loc[b, "two dice: value of the skip"] for b in BOARDS]
        opt = self.c2_use[self.c2_use.policy == "optimum"].dropna(subset=["skip spent %"])
        always = bool((opt["skip spent %"] >= 99.5).all())
        gap = {a: [pm(self.c2_row(b, a)["gap to optimum %"]).mean for b in BOARDS] for a in ("Q-Learning", "SARSA")}
        rule_gap = [pm(self.c2_row(b, rule)["gap to optimum %"]).mean for b in BOARDS]
        beats = [b for i, b in enumerate(BOARDS) if min(gap["Q-Learning"][i], gap["SARSA"][i]) < rule_gap[i]]
        within = [b for b in BOARDS for a in ("Q-Learning", "SARSA")
                  if pm(self.c2_row(b, a)["episodes to within 1%"]).mean is not None]
        ql = self.c2[self.c2.policy.str.startswith("Q-Learning")]
        missed = self.c2_use[self.c2_use.policy.isin(["Q-Learning", "SARSA"])].dropna(subset=["skip spent %"])
        missed = missed[missed["skip spent %"] < 50]
        texts = [
            f"With random dice the skip is worth {slash(value, lambda x: f'{x:.2f}')} in expected return on boards "
            f"30 / 50 / 100, {slash(share, lambda x: f'{x:.1f}%')} of the optimal return. "
            + ("The optimum spends it every time it lands on a snake with the skip in hand ([[F:c2use]]). "
               if always else "")
            + "While the skip is available it also plays differently: it changes its die in "
            f"{slash([v.loc[b, 'two dice: states where the skip changes the die'] for b in BOARDS])} states compared "
            f"with Challenge 1, and in {slash([v.loc[b, '... of which the new die lands on a snake head'] for b in BOARDS])} "
            "of them the new die lands on a snake head on purpose, to spend the skip and stand there. "
            + f"Spending the skip at the first snake on top of the Challenge 1 optimum already gains "
            f"{slash(captured, lambda x: f'{x:.0f}%')} of the skip's value.",
            f"Learning from play, Q-Learning ends {slash(gap['Q-Learning'], lambda x: f'{x:.2f}%')} and SARSA "
            f"{slash(gap['SARSA'], lambda x: f'{x:.2f}%')} below the optimum, against "
            f"{slash(rule_gap, lambda x: f'{x:.2f}%')} for the simple rule. "
            + (f"A learner beats the simple rule on {', '.join(beats)} only. " if beats and len(beats) < 3 else
               "A learner beats the simple rule on every board. " if beats else
               "No learner beats the simple rule. ")
            + (f"Runs that stayed within 1% of the optimum until the end of training appear on "
               f"{', '.join(sorted(set(within), key=BOARDS.index))} only. " if within else
               "No run stayed within 1% of the optimum until the end of training. ")
            + (f"A visible error is keeping the skip: on {len(missed)} snake(s) a learner spends it less than half "
               "the time. 'Spend' and 'keep' only differ on the few states where the move lands on a snake head, so "
               "those Q-values most likely get too few updates to separate. " if len(missed) else ""),
        ]
        return texts



# ---------------------------------------------------------------------------- sections
def title_page(rep: Report, meta: dict) -> None:
    def line(text, size=12, bold=False, space=6, color=None):
        p = rep.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        run = p.add_run(text)
        run.font.size, run.bold = Pt(size), bold
        if color:
            run.font.color.rgb = RGBColor.from_string(color)

    line("", space=60)
    line(meta["university"], 13, space=4)
    line(f"Department of {meta['department']}", 12, space=36)
    line(meta["title"], 22, True, space=18, color="1F3864")
    line(f"{meta['course']}: {meta['project']}", 13, space=48)
    line(f"{meta['student']}", 14, True, space=2)
    line(f"Student ID {meta['student_id']}", 12, space=30)
    line(f"Instructor: {meta['instructor']}", 12, space=4)
    line(f"Submitted {meta['submission_date']}", 12, space=30)
    line(meta["repository"], 10, color="555555")
    rep.page_break()


def summary(rep: Report, f: Facts) -> None:
    r = f.r
    q, s = f.optimal_seeds["Q-Learning"], f.optimal_seeds["SARSA"]
    rep.heading("Summary")
    rep.text(
        "An agent learns to play a snakes-and-ladders board game in which it chooses the dice value "
        "(1 to 6) on every turn. The game is formulated as a Markov decision process and solved with two "
        "tabular methods written from scratch (Q-Learning and SARSA) and three deep RL methods from "
        "stable-baselines3 (DQN, PPO and A2C). Two exact references grade them: breadth-first search (BFS), "
        "which finds the shortest game, and value iteration, which finds the highest-return policy Q*.",
        f"On the three required boards ({slash(f.n)} squares), the shortest game takes {slash(f.bfs)} moves. "
        f"Q-Learning reached it on {q[0]} of {q[1]} runs and SARSA on {s[0]} of {s[1]}; DQN on "
        f"{f.optimal_seeds['DQN'][0]} of {f.optimal_seeds['DQN'][1]}, PPO on {f.optimal_seeds['PPO'][0]} and "
        f"A2C on {f.optimal_seeds['A2C'][0]}. Q-Learning needed the fewest environment steps; DQN needed "
        f"{num(f.dqn_ratio[0])} to {num(f.dqn_ratio[1])} times more. SARSA with a constant learning rate "
        "kept switching between near-equal routes, and a decaying learning rate fixed this.",
        f"All six advanced challenges were done. With random dice, BFS no longer applies, and "
        f"Q-Learning learned from play alone to finish in {num(f.c1['board100']['Q-Learning']['avg moves'], 1)} "
        f"moves on average on the 100-square board, against {num(f.c1['board100']['Value-iteration optimum']['avg moves'], 1)} "
        "for the exact optimum. Reward design matters: raising the ladder reward from "
        f"+{r.rewards['ladder']:.0f} to +{f.loops['loop']['board30']} (30 squares) or +{f.loops['loop']['board100']} "
        "(100 squares) makes the optimal policy loop between a ladder and a snake forever. On new boards, "
        "the trained networks finish almost every game but do not yet beat a one-line greedy rule. "
        f"A once-per-game snake skip is worth {slash([f.c2_val.loc[b, 'two dice: value of the skip'] for b in BOARDS], lambda x: f'{x:.1f}')} "
        "points of expected return on boards 30 / 50 / 100, and in a race against a fixed opponent the best "
        "response is almost exactly the fastest single-player policy: racing changes the objective, hardly the moves.",
    )


def introduction(rep: Report) -> None:
    rep.heading("1. Introduction")
    rep.text(
        "In the classic game a die decides each move and the player has no choice. In this project the "
        "agent chooses the dice value, so the game becomes a control problem: from each square, which "
        "move leads to the goal fastest while avoiding snakes and using ladders?",
        "The project has four aims: (1) model the game as an MDP and build it as a Gymnasium environment "
        f"{cite('Towers et al. 2024')}; (2) train and compare Q-Learning and SARSA on boards of 30, 50 and 100 "
        "squares; (3) compare them with deep RL agents and with the exact answers of BFS and value "
        "iteration; (4) study the advanced challenges and the research question of the brief: why use "
        "RL when BFS can find the shortest path?",
        "All code, results and figures are in the repository. The notebook SmartDice_RL.ipynb runs every "
        "experiment on Google Colab with fixed seeds, and this report is generated from its saved results.",
    )


def environment(rep: Report, f: Facts) -> None:
    r = f.r
    rep.heading("2. Environment and MDP formulation")
    rep.heading("2.1 Rules", 2)
    rep.bullets([
        "The board has N squares. The agent starts on square 1; the game ends when it reaches square N.",
        "Each turn the agent chooses a dice value from 1 to 6 and moves forward by that many squares.",
        "Landing on the bottom of a ladder moves it up; landing on the head of a snake moves it down.",
        "A move past square N is not allowed: the agent stays where it is and receives the invalid-move "
        "penalty. This keeps the action space the same on every square, so every algorithm sees the "
        "same problem; the agent must learn which moves are invalid.",
        f"An episode is cut off after {r.max_steps_factor} × N moves, so a policy that never finishes "
        "still ends.",
    ])
    rep.heading("2.2 MDP", 2)
    rep.text(
        "The game is an MDP (S, A, P, R, γ) with:",
    )
    rep.bullets([
        "States S = {1, ..., N}: the agent's square. Square N is terminal.",
        "Actions A = {1, ..., 6}: the chosen dice value, the same on every square.",
        "Transitions P: deterministic. The next square is s + a, then the jump of a ladder or snake if "
        "one starts there, or s itself if s + a > N.",
        "Rewards R: one reward per move, depending on where the move ends ([[T:rewards]]).",
        f"Discount factor γ = {r.gamma:g}, so a shorter game is worth more than a longer one with the "
        "same events.",
    ])
    rep.table(["Event", "Reward"],
              [["Reach the goal (square N)", f"{r.rewards['goal']:+g}"],
               ["Land on a ladder", f"{r.rewards['ladder']:+g}"],
               ["Land on a snake", f"{r.rewards['snake']:+g}"],
               ["Ordinary move", f"{r.rewards['normal']:+g}"],
               ["Invalid move (past square N)", f"{r.rewards['invalid']:+g}"]],
              "Reward table (the brief's values).", size=10, widths=[3.0, 1.2], key="rewards")
    rep.heading("2.3 Boards", 2)
    rows = []
    for exp in r.experiments:
        b = r.board(exp["name"])
        rows.append([exp["name"], b["n"], exp["n_snakes"], exp["n_ladders"], exp["seed"],
                     len(b["playable"]), b["bfs"], f"{b['qstar_return']:g}"])
    rep.text(
        "Boards are generated from a fixed seed, with no chains (a jump never lands on another jump) and "
        "a guaranteed path to the goal, so every algorithm faces exactly the same board. Only squares "
        "that are not a snake head, a ladder bottom or the goal are squares where the agent can stand "
        "and choose (playable squares).",
    )
    rep.table(["Board", "N", "Snakes", "Ladders", "Seed", "Playable squares", "BFS optimum (moves)",
               "Optimal return (Q*)"], rows, "The three required boards.")
    lay = []
    for name in BOARDS:
        b = r.board(name)
        lay.append([name, ", ".join(f"{k}→{v}" for k, v in sorted(b["ladders"].items())),
                    ", ".join(f"{k}→{v}" for k, v in sorted(b["snakes"].items()))])
    rep.table(["Board", "Ladders", "Snakes"], lay, "Board layouts.", size=8.5, widths=[0.9, 2.8, 2.8])
    rep.figure("board100_bfs.png", "The 100-square board with the shortest (BFS) game drawn on it. "
               "Ladders are green, snakes red.", width=4.6)


def methods(rep: Report, f: Facts) -> None:
    r = f.r
    cfg = r.tab_cfg
    rep.heading("3. Methods")
    rep.heading("3.1 Exact references: BFS and value iteration", 2)
    rep.text(
        f"BFS {cite('Moore 1959')} treats squares as nodes and dice values as edges and returns the minimum "
        "number of moves from every square. Value iteration " + cite("Bellman 1957") + " applies the Bellman "
        "optimality update to the known rules until it converges and gives Q*, the highest discounted return "
        "of every (square, dice) pair. BFS minimises moves; Q* maximises return. On the three boards they "
        f"play the same game from square 1, but the sets of optimal dice differ on {slash(f.disagree, lambda x: pct(x))} "
        "of playable squares, so both are used as references. Neither is a learning method: they need "
        "the rules in advance.",
    )
    rep.heading("3.2 Q-Learning", 2)
    rep.text(f"Q-Learning {cite('Watkins & Dayan 1992')} is off-policy temporal-difference control. After "
             "each move from s with dice a to s' with reward r:")
    rep.equation("Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]")
    rep.text("The target uses the best next action, whatever the agent actually does next, so it learns "
             "the values of the greedy policy while it explores. At the goal the target is just r.")
    rep.heading("3.3 SARSA", 2)
    rep.text(f"SARSA {cite('Rummery & Niranjan 1994')} is on-policy. It first chooses the next action a' "
             "with the same ε-greedy rule, then updates with it:")
    rep.equation("Q(s, a) ← Q(s, a) + α [ r + γ · Q(s', a') − Q(s, a) ]")
    rep.text("Its target includes the exploratory moves it really makes, so it learns the value of its own "
             "ε-greedy behaviour.")
    rep.heading("3.4 Exploration", 2)
    rep.text(
        f"Both agents act ε-greedily: with probability ε a random dice value, otherwise the best one "
        f"(ties broken at random). ε decays exponentially from {cfg['eps_start']:g} to {cfg['eps_end']:g} "
        f"over the first {cfg['eps_decay_frac'] * 100:.0f}% of the episodes and then stays there.",
    )
    rep.heading("3.5 Settings", 2)
    alpha_text = (f"{cfg['alpha']:g} (constant)" if cfg["alpha_end"] is None else
                  f"{cfg['alpha']:g} → {cfg['alpha_end']:g}")
    rep.table(["Setting", "Value"], [
        ["Learning rate α", alpha_text],
        ["Discount γ", f"{cfg['gamma']:g}"],
        ["ε schedule", f"{cfg['eps_start']:g} → {cfg['eps_end']:g}, exponential, over "
                       f"{cfg['eps_decay_frac'] * 100:.0f}% of episodes"],
        ["Initial Q-values", f"{cfg['q_init']:g}"],
        ["Training episodes", ", ".join(f"{b}: {num(v)}" for b, v in r.tab_episodes.items())],
        ["Seeds per configuration", f"{len(r.tab_seeds)} ({', '.join(map(str, r.tab_seeds))})"],
        ["Greedy evaluation", f"every {cfg['eval_every']} episodes"],
    ], "Tabular settings (from TabularConfig in the notebook).", size=10, widths=[2.0, 4.3])
    rep.heading("3.6 Deep RL agents", 2)
    rep.text(
        f"DQN {cite('Mnih et al. 2015')}, PPO {cite('Schulman et al. 2017')} and A2C {cite('Mnih et al. 2016')} "
        f"come from stable-baselines3 {cite('Raffin et al. 2021')}. Each uses a multilayer perceptron with "
        f"hidden layers of {' and '.join(map(str, r.net))} units, sees the square as a one-hot vector of "
        f"length N, and trains for {', '.join(f'{num(v)} steps on {b}' for b, v in r.drl_steps.items())}, "
        f"with {len(r.tab_seeds)} seeds each. The settings are reasonable defaults and were not tuned per "
        "algorithm.",
    )
    rep.table(["Algorithm", "Parallel envs", "Settings"], drl_settings(r),
              "Deep RL settings (from DRL_CONFIG in the notebook).", size=8.5, widths=[0.9, 0.9, 4.5])
    rep.heading("3.7 Evaluation and convergence criterion", 2)
    last = r.nb.functions.get("late_stability", {}).get("last_frac")
    rep.text("During training, the greedy policy (no exploration) plays one game at regular intervals. "
             "The measures are:")
    rep.bullets([
        "Greedy moves and gap to BFS: the moves of the greedy game, and how many more than the shortest game.",
        "Success: whether the game reaches square N before the move limit.",
        "Return: the total reward of the game.",
        "Optimal-action %: the share of playable squares whose greedy dice value is optimal according "
        "to Q*. This judges the whole policy, not only the squares on the agent's own route.",
        "Episodes (or environment steps) to optimal: the convergence criterion. It is the first "
        "evaluation from which the greedy game reaches the goal in the BFS number of moves at every later "
        "evaluation, including the last one. A run that ends non-optimal has not converged. "
        "'Near-optimal' allows one extra move.",
        f"Late stability: the share of evaluations in the last {pct((last or 0) * 100)} of training "
        "whose greedy game is optimal. It shows whether the agent stays converged.",
    ])
    rep.text(
        f"Success rate on its own cannot measure learning here: a random player finishes "
        f"{slash(f.random_success, lambda x: pct(x))} of games within the move limit ([[T:baselines]]). That is why the "
        "comparisons below use moves against the optimum, return and optimal-action %.",
    )


def results(rep: Report, f: Facts) -> None:
    r = f.r
    rep.heading("4. Results")
    rep.heading("4.1 Baselines", 2)
    base = r.table("day1_baselines")
    rep.text(
        f"A random player finishes every game but needs {slash(f.random_moves, lambda x: num(x, 1))} moves "
        f"on average, against the shortest {slash(f.bfs)}. Always choosing 6 is not a good rule either: it "
        f"loses on {' and '.join(b for b in BOARDS if f.always6[b]['success %'] == 0)} because it gets stuck "
        "at a square from which 6 overshoots the goal. The best dice value depends on the square, which is "
        "what the agent must learn.",
    )
    rep.table(["Board", "Policy", "Success %", "Avg moves", "Avg return", "Ladders / game",
               "Snakes / game", "Invalid / game"],
              df_rows(base, ["board", "policy", "success %", "avg moves", "avg return", "ladders/game",
                             "snakes/game", "invalid/game"]),
              "Baselines (random: mean of many games; the other two are deterministic).", size=8.5, key="baselines")

    rep.heading("4.2 Q-Learning and SARSA on each configuration", 2)
    rows = []
    for b in BOARDS:
        for a in ALGOS.values():
            sm, ss = r.train_mean(b, a, "success")
            mm, ms = r.train_mean(b, a, "moves")
            rm, rs = r.train_mean(b, a, "ret")
            rows.append([b, a, f"{sm:.1f} ± {ss:.1f}", f"{mm:.2f} ± {ms:.2f}", f"{rm:.1f} ± {rs:.1f}",
                         f.tab_value(b, a, "train moves (last 100)"), f.tab_value(b, a, "train return (last 100)"),
                         f.tab_value(b, a, "greedy moves"), f.tab_value(b, a, "episodes to optimal"),
                         f.tab_value(b, a, "episodes to near-optimal")])
    rep.text(
        "[[T:perconfig]] gives the measures the brief asks for, as mean ± standard deviation over the seeds. The "
        "first three columns average over all training episodes, exploration included; the next two over "
        "the last 100 episodes; the last three describe the greedy policy.",
    )
    rep.table(["Board", "Algorithm", "Success % (all)", "Avg moves (all)", "Avg return (all)",
               "Avg moves (last 100)", "Avg return (last 100)", "Greedy moves", "Episodes to optimal",
               "Episodes to near-optimal"], rows,
              "Per-configuration results (training logs and greedy evaluations).", size=7.5, key="perconfig")
    rows = []
    for b in BOARDS:
        for a in ALGOS.values():
            rows.append([b, a, f.tab_value(b, a, "BFS optimum"), f.tab_value(b, a, "gap to BFS"),
                         f.tab_value(b, a, "greedy return"), f.tab_value(b, a, "optimal-action % (Q*)"),
                         f.tab_value(b, a, "optimal-action % (BFS)"), f.tab_value(b, a, "late stability %"),
                         f.tab_value(b, a, "train time (s)")])
    rep.table(["Board", "Algorithm", "BFS optimum", "Gap to BFS", "Greedy return", "Optimal-action % (Q*)",
               "Optimal-action % (BFS)", "Late stability %", "Train time (s)"], rows,
              "Quality of the learned policies.", size=8)
    worst_late, worst_board = f.sarsa_worst_late
    rep.text(
        f"Both algorithms end with the shortest game on every board and seed ({slash(f.bfs)} moves, gap 0). "
        "They differ in how they get there. Q-Learning's greedy game stays optimal at "
        f"{slash([f.tab_value(b, 'Q-Learning', 'late stability %').mean for b in BOARDS], lambda x: pct(x))} "
        "of late evaluations. SARSA's does not settle: on "
        f"{worst_board} it is optimal at only {pct(worst_late)} of late evaluations, so its 'episodes to "
        "optimal' is late or unstable. SARSA in turn ends with the better whole policy: "
        f"{slash([f.tab_value(b, 'SARSA', 'optimal-action % (Q*)').mean for b in BOARDS], lambda x: pct(x))} "
        "of squares optimal, against "
        f"{slash([f.tab_value(b, 'Q-Learning', 'optimal-action % (Q*)').mean for b in BOARDS], lambda x: pct(x))} "
        "for Q-Learning. [[F:curves]] shows all four curves the brief asks for (reward, moves, success rate, "
        "and the Q-Learning against SARSA comparison) on each board.",
    )
    rep.figure("tabular_learning_curves.png", "Q-Learning against SARSA on each board (rows): total reward, "
               "moves (log scale) and success rate per training episode, and the optimal-action % of the "
               "greedy policy. Lines are means over seeds, shading the spread.", key="curves")

    rep.heading("4.3 A decaying learning rate makes SARSA stable", 2)
    rows = df_rows(f.alpha, ["board", "algorithm", "alpha", "gap to BFS", "optimal-action % (Q*)",
                             "late stability %", "episodes to optimal"])
    rep.table(["Board", "Algorithm", "α", "Gap to BFS", "Optimal-action % (Q*)", "Late stability %",
               "Episodes to optimal"], rows, "Constant against decaying learning rate.", size=8.5)
    sarsa_decay = [f.alpha_value(b, "SARSA", "0.1 ->", "episodes to optimal").mean for b in BOARDS]
    sarsa_const = [f.alpha_value(b, "SARSA", "constant", "late stability %").mean for b in BOARDS]
    rep.text(
        "SARSA's target contains its own next action, which is random with probability ε. With a constant "
        "α, every random move keeps shifting its Q-values, so when two routes are almost equally good its "
        f"greedy choice keeps flipping (late stability {slash(sarsa_const, lambda x: pct(x))}). Letting α "
        "decay on the same schedule as ε averages this noise out: SARSA became optimal for good after "
        f"{slash(sarsa_decay, lambda x: num(x))} episodes. Q-Learning's target has no such noise in a "
        "deterministic game, so it did not need the decay.",
    )
    rep.figure("sarsa_alpha_decay.png", "SARSA's greedy game with a constant and a decaying learning rate.")

    rep.heading("4.4 Why the two algorithms learn different policies", 2)
    rows = [[b, len(r.board(b)["playable"]), d, both] for b, (d, both) in zip(BOARDS, f.diffs)]
    rep.table(["Board", "Playable squares", "Squares where the policies differ", "... of which both choices are optimal"],
              rows, "Q-Learning against SARSA, seed 0 (from the exported policies).", size=9)
    rep.text(
        "Most differences are ties: several dice values are equally good on many squares, and each agent "
        "keeps whichever one its estimates happened to rank first. The rest come from squares off the main "
        "route that one agent visited too rarely to value correctly ([[F:policies]]).",
    )
    rep.figure("board100_tabular_policies.png", "Greedy dice value on every square of the 100-square board, "
               "Q-Learning against SARSA.", width=6.0, key="policies")

    rep.heading("4.5 Exploration", 2)
    rep.table(["Board", "Exploration", "Gap to BFS", "Optimal-action % (Q*)", "Episodes to optimal"],
              df_rows(f.expl, ["board", "exploration", "gap to BFS", "optimal-action % (Q*)", "episodes to optimal"]),
              "Q-Learning with and without ε-greedy exploration.", size=9, key="explore")

    rep.heading("4.6 Deep RL and all five agents", 2)
    comp = r.table("comparison_all_agents")
    rep.table(["Board", "Agent", "Greedy moves", "Optimal seeds", "Optimal-action % (Q*)", "Steps to optimal",
               "Steps to near-optimal", "Late stability %", "Train time (s)"],
              df_rows(comp, ["board", "agent", "greedy moves", "optimal seeds", "optimal-action % (Q*)",
                             "steps to optimal", "steps to near-optimal", "late stability %", "train time (s)"]),
              "All five agents, measured in environment steps so tabular and deep agents compare fairly.", size=7.5)
    rep.text(
        f"DQN reached the shortest game on {f.optimal_seeds['DQN'][0]} of {f.optimal_seeds['DQN'][1]} runs, "
        f"PPO on {f.optimal_seeds['PPO'][0]} and A2C on {f.optimal_seeds['A2C'][0]}. A2C never reached it on "
        "the 100-square board within the budget. On this small problem the table is the more efficient "
        f"learner: DQN needed {num(f.dqn_ratio[0])} to {num(f.dqn_ratio[1])} times more environment steps than "
        "Q-Learning, and every deep agent took much longer in wall-clock time. A network is not needed to store "
        f"{slash([n * 6 for n in f.n])} Q-values; its value appears when the table stops working (Section 5).",
    )
    rep.figure("all_agents_learning_curves.png", "Greedy-game moves of all five agents against environment steps.")

    rep.heading("4.7 Demonstration: before and after training", 2)
    replay = r.replay("board100")
    rep.text(
        "Before training the agent is a random player. After training it plays the shortest game. [[F:demo]] "
        "shows both games on the 100-square board, and [[T:replay]] is the trained Q-Learning agent's game as "
        "printed by the environment's render() in the notebook. The notebook's board explorer and the web "
        "app replay any agent move by move.",
    )
    rep.figure("board100_before_after.png", "The 100-square board: a random game (before training) against "
               "the learned policies (after training).", key="demo")
    rep.table(["Move", "From", "Dice", "To", "Square type", "Reward"],
              [[i + 1, a, d, b, k, f"{rw:+d}"] for i, (a, d, b, k, rw) in enumerate(replay)],
              "Trained Q-Learning agent (seed 0) on the 100-square board.", size=9, key="replay")


def challenges(rep: Report, f: Facts) -> None:
    r = f.r
    rep.heading("5. Advanced challenges")
    rep.text("All six challenges were done. Challenges 2 (one snake skip per game) and 4 (racing an opponent) "
             "were added last; like Challenge 1 they use random dice, so value iteration gives the exact optimum "
             "and every learned policy is scored by exact policy evaluation instead of sampled games.")

    rep.heading("5.1 Challenge 1: random dice", 2)
    c1 = r.table("challenge1_random_dice")
    b100 = f.c1["board100"]
    rep.text(
        "Two dice are rolled each turn and the agent chooses which one to use. The dice are now part of the "
        "environment, not the action: the state becomes (square, rolled pair), the action a choice between "
        "the two values, and transitions are stochastic. There is no single shortest path, so BFS does not "
        "apply; the goals become the probability of winning and the expected game length, and the exact "
        "reference is value iteration with the known dice probabilities.",
        f"Q-Learning, learning only from play, finished in {num(b100['Q-Learning']['avg moves'], 2)} moves on "
        f"average on the 100-square board, against {num(b100['Value-iteration optimum']['avg moves'], 2)} for "
        f"value iteration and {num(b100['Random choice']['avg moves'], 2)} with no choice at all. It also hit "
        f"fewer snakes ({num(b100['Q-Learning']['snakes/game'], 2)} per game against "
        f"{num(b100['Random choice']['snakes/game'], 2)}).",
    )
    rep.table(["Board", "Policy", "Win %", "Avg moves", "Avg return", "Snakes / game"],
              [[row.board, row.policy, f"{row[2]:.2f}", f"{row[3]:.2f}", f"{row[4]:.1f}", f"{row[5]:.2f}"]
               for row in c1.itertuples(index=False)],
              "Random dice: winning probability and expected game length.", size=8.5)
    rep.figure("challenge1_random_dice.png", "Random dice: average moves and return of each policy.")

    rep.heading("5.2 Challenge 2: one snake skip per game", 2)
    val = r.table("challenge2_value_of_skip").set_index("board")
    c2 = r.table("challenge2_snake_skip")
    eps = r.nb.const["C2_EPISODES"]
    rep.text(
        "Once per game the agent may ignore a snake: when its move lands on a snake head and the skip is still "
        "available, it can spend the skip and stay on the head square for an ordinary -1 move. The remaining "
        "ability is part of the state, as the brief asks: a skip bit is added, and the action becomes the die "
        "choice together with 'spend the skip if this move lands on a snake'.",
        "In the core game, where the agent chooses any value from 1 to 6, the skip is worth nothing: the shortest "
        f"game stays at {slash([val.loc[b, 'chosen dice: BFS moves with skip'] for b in BOARDS])} moves and the "
        "optimal return does not change, because the optimal player already steps around every snake. The skip "
        "only becomes a real decision when the dice are random, so the main version uses the Challenge 1 rules: "
        "state (square, rolled pair, skip left) with 42N states, and 4 actions (smaller or larger die, spend or "
        "keep the skip). Value iteration over these states gives the skip-aware optimum and the exact value of "
        "the skip, compared with Challenge 1's optimum without it ([[T:c2value]]).",
    )
    rep.table(["Board", "Expected return without the skip (Challenge 1)", "With the skip", "Value of the skip"],
              [[b, f"{val.loc[b, 'two dice: V* without skip (Challenge 1)']:.2f}",
                f"{val.loc[b, 'two dice: V* with skip']:.2f}", f"{val.loc[b, 'two dice: value of the skip']:.2f}"]
               for b in BOARDS],
              "Random dice: exact expected discounted return of a game from square 1 (value iteration).",
              size=9, key="c2value")
    rep.text(
        f"Q-Learning and SARSA ({len(r.tab_seeds)} seeds each, learning rate decaying from 0.1 to 0.01) trained for "
        f"{slash([eps[b] for b in BOARDS], num)} episodes. Every 2,000 episodes the greedy policy's exact expected "
        "return was computed by policy evaluation, which is possible because the rules and the dice "
        "probabilities are known; 2,000 sampled games per policy count moves and skips. Two rules frame the "
        "learners: a random die with the skip spent at the first snake, and the Challenge 1 optimum with the "
        "skip spent at the first snake (play well, use the skip as soon as possible).",
    )
    rep.table(["Board", "Policy", "Exact return", "Gap to optimum %", "Avg moves", "Skips used / game",
               "Die choice optimal %", "Skip decision optimal %"],
              df_rows(c2, ["board", "policy", "exact return", "gap to optimum %", "avg moves", "skips used/game",
                           "die-choice optimal %", "skip-decision optimal %"]),
              "One snake skip with random dice. Learners: mean ± std over 3 seeds at the end of training.",
              size=7.5, key="c2")
    rep.figure("challenge2_learning_curves.png", "Exact expected return of the greedy policy during training, "
               "against the skip-aware optimum, the Challenge 1 optimum with the skip spent at the first snake, "
               "and the optimum without a skip.", key="c2curves")
    rep.figure("challenge2_skip_use.png", "How often the skip is spent when the agent lands on each snake with "
               "the skip still available (sampled games).", key="c2use")
    rep.text(*f.c2_text())

    rep.heading("5.3 Challenge 3: dynamic board", 2)
    c = r.c3
    n_train = r.c3_per_board[r.c3_per_board.split == "train"].board.nunique()
    n_test = r.c3_per_board[r.c3_per_board.split == "test"].board.nunique()
    rep.text(
        f"Snakes and ladders move between episodes. One agent is trained on {n_train} random "
        f"{c['C3_N']}-square boards ({c['C3_SNAKES']} snakes, {c['C3_LADDERS']} ladders) and tested on "
        f"{n_test} boards it never saw. A table indexed by square cannot tell boards apart, so the networks "
        f"see a local view: the distance to the goal and the jumps on the next {c['C3_WINDOW']} squares. "
        f"Version 1 trained for {num(c['C3_V1_STEPS'])} steps. Version 2 added, for each die, where it "
        f"lands, plus action masking of invalid dice {cite('Huang & Ontañón 2022')}, and trained for "
        f"{num(c['C3_V2_STEPS'])} steps. 'Solved' means the game took the BFS number of moves.",
    )
    t = r.table("challenge3_dynamic_board")
    rep.table(["Agent", "Seeds", "Win %", "Mean gap to BFS", "Solved %", "Optimal-action % (Q*)",
               "Generalisation gap (pp)"],
              df_rows(t, ["agent", "seeds", "test success %", "test mean gap to BFS", "test solved %",
                          "test optimal-action % (Q*)", "generalisation gap (pp)"]),
              f"Unseen test boards ({n_test}).", size=8.5)
    h = r.table("challenge3_hard_and_dense")
    rep.table(["Agent", "Hard boards: solved %", "Hard boards: mean gap", "Denser boards: solved %",
               "Denser boards: mean gap"],
              df_rows(h, ["agent", "hard solved %", "hard mean gap to BFS", "dense solved %", "dense mean gap to BFS"]),
              f"The {int(h['hard boards'].iloc[0])} hard test boards (where the greedy rule is not optimal) "
              "and denser boards (8 snakes, 8 ladders).", size=8.5)
    best = "MaskablePPO (v2, 1M steps)"
    rule = "One-step-greedy rule"
    blind, ppo2, rl = (pm(f.c3.loc[a, "test solved %"]).mean for a in ("Layout-blind Q-Learning", best, rule))
    gap = pm(f.c3.loc[rule, "test mean gap to BFS"]).mean
    steps = pm(f.c3_retrain["steps to optimal"])
    rep.text(
        f"The layout-blind table solves {pct(blind, 1)} of new boards: it cannot adapt. The networks finish "
        "almost every unseen game and generalise without a large train-test gap; the best, "
        f"{best}, solves {pct(ppo2, 1)}. A simple rule that picks the die landing furthest ahead still "
        f"solves {pct(rl, 1)} with a mean gap of {num(gap, 2)} moves, and no network beats it on both "
        f"measures. Retraining a table on each new board ends optimal in "
        f"{pct(float(f.c3_retrain['solved after training %']), 1)} of runs, after {num(steps.mean)} "
        f"environment steps on average ({steps.missed} runs never stayed optimal). A trained network plays a "
        "new board with no training at all.",
    )
    rep.figure("challenge3_gap_distribution.png", "Extra moves compared with BFS on the unseen test boards, "
               "all seeds pooled.", width=5.8)
    rep.figure("challenge3_learning_curves.png", "Mean gap to BFS, boards solved and optimal-action share on "
               "the test boards during training (solid) and on the training boards for version 2 (dashed); "
               "the dotted line is the one-step-greedy rule.")
    rep.figure("challenge3_unseen_boards.png", "Two unseen test boards: the DQN (v2) route next to the BFS "
               "route.", width=5.8)

    rep.heading("5.4 Challenge 4: racing an opponent", 2)
    c4 = r.table("challenge4_race")
    eps = r.nb.const["C4_EPISODES"]
    rep.text(
        "Two players race on the same board under the Challenge 1 dice rules. The agent moves first, then a "
        "fixed opponent moves inside step(); whoever reaches square N first wins. There is no capturing, so the "
        "players interact only through who arrives first. The state is (my square, opponent's square, my "
        "rolled pair), 21N² states, the action is the die choice, and the reward is +1 for a win and -1 for a "
        "loss with γ = 1, so the expected return is P(win) - P(loss). Three opponents were used: one that picks "
        "one of its two dice at random, the one-step-greedy rule of Challenge 3 (the die that lands furthest "
        "ahead), and the single-player optimum of Challenge 1, which plays perfectly for itself but ignores "
        "the other player.",
        "Against a fixed opponent the race is still an MDP, so value iteration gives the best response, the "
        "policy with the highest win probability. The question is whether racing changes the best move, so two "
        "race-agnostic policies that play as if alone are compared with it: the Challenge 1 optimum (best "
        "discounted return, which also values ladder bonuses) and the fastest single-player policy (fewest "
        "expected moves, from value iteration on the move count). Exact win probabilities come "
        "from policy evaluation; 5,000 simulated races per policy check them. Q-Learning "
        f"({len(r.tab_seeds)} seeds) trained for {num(eps['board30'])} episodes on board30 and "
        f"{num(eps['board50'])} on board50 against each opponent. Board100 has 210,000 states, too many for a "
        f"table, so DQN ({len(r.tab_seeds)} seeds, the Section 11 settings with γ = 1) raced the single-player "
        f"optimum there for {num(r.nb.const['C4_DQN_STEPS'])} environment steps.",
    )
    keep = ["single-player optimum (race-agnostic)", "fastest single-player policy (race-agnostic)",
            "best response (value iteration)", "Q-Learning (3 seeds)"]
    t4 = c4[c4["my policy"].isin(keep)]
    rep.table(["Board", "Opponent", "My policy", "Exact win %", "Gap to best response (pp)",
               "Simulated win % (5,000 races)", "Optimal choice %", "Episodes to within 1 pp"],
              df_rows(t4.replace({"single-player optimum (race-agnostic)": "Challenge 1 optimum (race-agnostic)",
                                  "single-player optimum": "Challenge 1 optimum"}),
                      ["board", "opponent", "my policy", "exact win %", "gap to best response (pp)",
                           "simulated win % (5,000 races)", "optimal-choice %", "episodes to within 1 pp"]),
              "Racing a fixed opponent: win probability of the two race-agnostic policies, the best response and "
              "Q-Learning (mean ± std over 3 seeds).", size=7.5, key="c4")
    rep.figure("challenge4_win_probability.png", "Exact win probability of Q-Learning's greedy policy during "
               "training against each opponent; dashed lines are the best responses.", key="c4curves")
    rep.figure("challenge4_race_policies.png", "Exact win probability of each policy against each opponent.",
               key="c4bars")
    rep.text(*f.c4_text())
    d4 = r.table("challenge4_dqn_board100")
    rep.table(["My policy", "Exact win %", "Gap to best response (pp)", "Simulated win % (5,000 races)",
               "Optimal choice %", "Steps to within 1 pp"],
              df_rows(d4.replace({"single-player optimum (race-agnostic)": "Challenge 1 optimum (race-agnostic)"}),
                      ["my policy", "exact win %", "gap to best response (pp)", "simulated win % (5,000 races)",
                       "optimal-choice %", "steps to within 1 pp"]),
              "Racing the Challenge 1 optimum on board100: fixed policies and DQN (mean ± std over 3 seeds).",
              size=8, key="c4dqn")
    rep.figure("challenge4_dqn_board100.png", "Exact win probability of DQN's greedy policy on board100 during "
               "training (mean ± std over 3 seeds).", width=5.5, key="c4dqncurve")
    rep.text(f.c4_dqn_text())

    rep.heading("5.5 Challenge 5: DQN against Q-Learning on larger boards", 2)
    sc = r.table("challenge5_scaling")
    rep.table(["Board", "N", "Agent", "Steps to Q* game", "Seeds reaching it", "Optimal-action % (Q*)"],
              [[row.board, row.N, row.agent, num(row[3]) if row[3] == row[3] else "not reached", row[4],
                f"{row[5]:.1f}"] for row in sc.itertuples(index=False)],
              "Environment steps until the greedy game is the return-optimal (Q*) game.", size=8.5, key="scaling")
    b2 = f.b200
    rep.text(
        f"A 200-square board ({len(r.board('board200')['snakes'])} snakes, {len(r.board('board200')['ladders'])} "
        f"ladders) was added. Its return-optimal game takes {b2['moves']} moves (return {b2['ret']}), one more than "
        f"the shortest game ({b2['bfs']} moves), because one more ladder bonus outweighs one extra move. "
        f"Q-Learning learned the return-optimal game on {f.c5.loc['Q-Learning', 'matches Q* game (seeds)']} seeds; "
        f"DQN learned the shortest game ({num(pm(f.c5.loc['DQN', 'greedy moves']).mean)} moves) on "
        f"{f.c5.loc['DQN', 'optimal seeds']} seeds but never the return-optimal one. A table is still feasible "
        "at this size and needs fewer environment steps; DQN's advantage on board size is memory, not speed.",
    )
    rep.table(["Agent", "Greedy moves", "Gap to BFS", "Greedy return", "Optimal-action % (Q*)", "Steps to near-optimal",
               "Train time (s)"],
              df_rows(r.table("challenge5_board200"), ["agent", "greedy moves", "gap to BFS", "greedy return",
                                                       "optimal-action % (Q*)", "steps to near-optimal", "train time (s)"]),
              "The 200-square board.", size=8.5)
    rep.figure("challenge5_scaling.png", "Environment steps to the optimal game against board size.", width=5.5)

    rep.heading("5.6 Challenge 6: reward design", 2)
    rows = [[name] + [f"{R[k]:+g}" for k in ("goal", "ladder", "snake", "normal", "invalid")]
            for name, R in r.schemes.items()]
    rep.table(["Scheme", "Goal", "Ladder", "Snake", "Move", "Invalid"], rows, "Reward schemes tested.", size=9)
    opt = r.table("challenge6_optimal_behaviour")
    fails = opt[~opt["optimal policy finishes?"]]
    rep.text(
        "Two questions were asked of each scheme: what the optimal policy does (value iteration), and how "
        "fast Q-Learning learns it. All schemes except 'big ladder' give the same optimal game on every "
        "board. With 'big ladder', the optimal policy on "
        f"{' and '.join(fails.board)} never finishes: it climbs a ladder, slides down a nearby snake and "
        "climbs again, because each climb pays now and the snake's penalty comes one move later, "
        "discounted. This is reward hacking.",
        f"The notebook searched for the smallest ladder reward that causes the loop: "
        f"+{f.loops['loop']['board30']} on board30 and +{f.loops['loop']['board100']} on board100, against the "
        f"brief's +{r.rewards['ladder']:.0f}. Board50 does not loop up to +{f.loops['no_loop_up_to']['board50']}, "
        "because no snake sits close enough below a ladder. The brief's value is just below the threshold.",
    )
    rep.table(["Board", "Scheme", "Greedy finishes (seeds)", "Greedy moves", "Episodes to near-optimal",
               "Episodes to optimal"],
              df_rows(f.speed, ["board", "scheme", "greedy finishes (seeds)", "greedy moves",
                                "episodes to near-optimal", "episodes to optimal"]),
              "Learning speed of Q-Learning under each scheme.", size=8.5)
    rep.text(
        "Learning speed is not robust. On the 100-square board the brief's rewards reach the optimal game "
        f"after {f.speed_value('board100', 'brief', 'episodes to optimal')} episodes, against "
        f"{f.speed_value('board100', 'sparse', 'episodes to optimal')} with sparse rewards. The ladder and snake "
        "rewards act as shaping: they make good squares look valuable before the goal is ever reached "
        f"{cite('Ng et al. 1999')}. Shaping that is not potential-based can also change the optimal policy, "
        "which is exactly the loop above.",
    )


def answers(rep: Report, f: Facts) -> None:
    r = f.r
    rep.heading("6. Answers to the questions of the brief")
    rep.qa("Q1. Why can this game be modelled as a Markov decision process?",
           "The next square and the reward depend only on the current square and the chosen dice value. "
           "There is no hidden information, no history and no opponent, so the current square summarises "
           "everything relevant: the Markov property holds. The MDP is (S, A, P, R, γ) with "
           f"S = {{1, ..., N}}, A = {{1, ..., 6}}, deterministic P, the reward table as R, square N terminal, "
           f"and γ = {r.gamma:g} (Section 2). With random dice the rolled pair must be added to the state to "
           "keep it Markov, and with a new board every game the layout must be part of the state.")
    rep.qa("Q2. What is the difference between the state space and the action space?",
           f"The state space is where the agent can be: N squares ({slash(f.n)}), of which "
           f"{slash(f.playable)} are playable. The action space is what it can do: the same 6 dice values on "
           f"every square, including values that overshoot the goal. The Q-table has N × 6 entries "
           f"({slash([n * 6 for n in f.n])}). With random dice the state becomes (square, rolled pair) and the "
           "action a choice between the two dice.")
    loop = f.loops["loop"]
    rep.qa("Q3. How does the reward function affect the agent's behaviour?",
           "It decides both what the agent learns and how fast (Section 5.6). Under the brief's rewards, sparse "
           "rewards, no step cost and goal-only rewards, the optimal game is the same shortest game. The speed "
           f"differs: on board100, {f.speed_value('board100', 'brief', 'episodes to optimal')} episodes with the "
           f"brief's rewards against {f.speed_value('board100', 'sparse', 'episodes to optimal')} with sparse "
           "rewards, because ladder and snake rewards shape the values. Too much shaping breaks the task: a "
           f"ladder reward of +{loop['board30']} (board30) or +{loop['board100']} (board100) makes the optimal "
           "policy loop forever. The step cost of −1 and γ < 1 are what make shorter games better. The reward "
           f"also defines 'optimal': on the 200-square board the highest-return game is {f.b200['moves']} moves, "
           f"not the shortest {f.b200['bfs']}.")
    rep.qa("Q4. What is the role of ε-greedy exploration?",
           "It makes the agent try dice values its current estimates undervalue, which is the only way it "
           "discovers ladders and the value of squares it would otherwise never reach. ε starts at "
           f"{r.tab_cfg['eps_start']:g} (no knowledge, explore everything) and decays to {r.tab_cfg['eps_end']:g}. "
           "Without exploration (ε = 0), Q-Learning still finishes but only "
           f"{slash([f.expl_value(b, False, 'optimal-action % (Q*)').mean for b in BOARDS], lambda x: pct(x))} of "
           "squares get an optimal dice value, against "
           f"{slash([f.expl_value(b, True, 'optimal-action % (Q*)').mean for b in BOARDS], lambda x: pct(x))} with "
           f"it, and its game ends {slash([f.expl_value(b, False, 'gap to BFS').mean for b in BOARDS], lambda x: num(x, 1))} "
           "moves longer than optimal on average ([[T:explore]]). Exploration has a cost too: the training games, "
           "which still explore, are longer than the greedy game ([[T:perconfig]]).")
    rep.qa("Q5. How does Q-Learning differ from SARSA in this game?",
           "Q-Learning's target uses the best next action (off-policy); SARSA's uses the action it actually "
           "takes next (on-policy). In this deterministic game Q-Learning's target is deterministic, so its "
           f"greedy game stayed optimal at {slash([f.tab_value(b, 'Q-Learning', 'late stability %').mean for b in BOARDS], lambda x: pct(x))} "
           "of late evaluations. SARSA's target is random whenever its next move explores, so with a constant α "
           f"its greedy game kept flipping (late stability {slash([f.tab_value(b, 'SARSA', 'late stability %').mean for b in BOARDS], lambda x: pct(x))}). "
           f"A decaying α fixed this. SARSA ended with more squares optimal "
           f"({slash([f.tab_value(b, 'SARSA', 'optimal-action % (Q*)').mean for b in BOARDS], lambda x: pct(x))} "
           f"against {slash([f.tab_value(b, 'Q-Learning', 'optimal-action % (Q*)').mean for b in BOARDS], lambda x: pct(x))}), "
           "because it keeps exploring the squares around its route.")
    rep.qa("Q6. Why might the two algorithms converge to different policies?",
           f"(1) Ties: of the squares where the seed-0 policies differ ({slash([d for d, _ in f.diffs])}), both "
           f"choices are optimal on {slash([b for _, b in f.diffs])}. (2) Different targets: SARSA values the "
           "ε-greedy policy, including the risk of a random move; Q-Learning values the greedy policy, so they "
           "can rank two close actions differently. (3) Visitation: squares visited rarely keep inaccurate values. "
           "(4) Learning-rate noise: with a constant α, SARSA's estimates keep moving.")
    rep.qa("Q7. How does the number and location of snakes and ladders affect learning?",
           f"Ladders make the problem short: the optimal games use {slash([num(x) for x in f.bfs_ladders])} ladders "
           f"and take only {slash(f.bfs)} moves. Snakes make the choice matter: a random player hits "
           f"{slash(f.random_snakes, lambda x: num(x, 1))} snakes per game, while the learned optimal games hit "
           "none. Location matters as much as number: a square just before a snake head or a ladder bottom is "
           "where the choice of dice decides the most, and each jump creates a large difference in value "
           "between neighbouring squares that the agent must discover square by square. A snake placed just "
           "below a ladder creates the cycle behind the reward-hacking loop (Q3); board50 has none.")
    q = [f.tab_value(b, "Q-Learning", "episodes to near-optimal").mean for b in BOARDS]
    rep.qa("Q8. How can the agent learn the optimal path in fewer episodes?",
           f"Results from this project: (1) a decaying learning rate made SARSA optimal for good after "
           f"{slash([f.alpha_value(b, 'SARSA', '0.1 ->', 'episodes to optimal').mean for b in BOARDS], num)} episodes; "
           "(2) careful reward shaping speeds learning (Q3), below the loop threshold; (3) evaluating the greedy "
           f"policy during training shows when to stop: Q-Learning was within one move of optimal after "
           f"{slash(q, num)} episodes, far below the budgets of {slash(list(r.tab_episodes.values()), num)}; "
           "(4) experience replay (DQN) reuses each move many times. Not tested here: optimistic initial "
           "Q-values and model-based planning such as Dyna-Q " + cite("Sutton & Barto 2018") + ".")
    rep.qa("Q9. How would the system behave with larger boards?",
           "A Q-table grows linearly with N (6N entries), and every square must be visited enough, so training "
           f"grows with the board ([[T:scaling]]). On the 200-square board Q-Learning still learned the return-optimal "
           f"game on {f.c5.loc['Q-Learning', 'matches Q* game (seeds)']} seeds, while DQN learned the shortest game "
           f"on {f.c5.loc['DQN', 'optimal seeds']} seeds but missed the one-point higher return. A table stays "
           "feasible at these sizes. A network's real advantage is generalisation: with inputs that describe the "
           "board ahead, one network plays boards of any layout it never saw (Section 5.3), which a table "
           "indexed by square cannot do.")
    rep.qa("Q10. How does the learned policy compare with the BFS optimal path?",
           f"On boards 30, 50 and 100, Q-Learning, SARSA and DQN reach the BFS optimum ({slash(f.bfs)} moves) on "
           f"every seed; PPO on {f.optimal_seeds['PPO'][0]} of {f.optimal_seeds['PPO'][1]} and A2C on "
           f"{f.optimal_seeds['A2C'][0]} of {f.optimal_seeds['A2C'][1]}. BFS finds the answer instantly and exactly, "
           "while RL needs hundreds to thousands of moves of practice. They optimise different things: BFS "
           "minimises the number of moves, RL maximises the discounted return. They choose different optimal "
           f"dice on {slash(f.disagree, lambda x: pct(x))} of squares, and on the 200-square board the return-optimal "
           "game is one move longer than the shortest.")


def extension(rep: Report, f: Facts) -> None:
    r = f.r
    rep.heading("7. Graduate extension and research question")
    rep.heading("7.1 The same agent in three environments", 2)
    b100 = f.c1["board100"]
    rule = "One-step-greedy rule"
    rep.table(["Environment", "What BFS / planning can do", "What RL achieved"], [
        ["A. Deterministic board", f"BFS gives the exact shortest game ({slash(f.bfs)} moves) instantly.",
         f"Q-Learning matched it on {f.optimal_seeds['Q-Learning'][0]} of {f.optimal_seeds['Q-Learning'][1]} runs, "
         "after practice."],
        ["B. Stochastic board (random dice)", "BFS does not apply. Value iteration works only because the dice "
         "probabilities are known.",
         f"Win rate {pct(b100['Q-Learning']['success %'])}, {num(b100['Q-Learning']['avg moves'], 2)} moves on "
         f"average on board100, against the exact {num(b100['Value-iteration optimum']['avg moves'], 2)}."],
        ["C. Dynamic board", "BFS can still solve each new board if the layout is known, but must be rerun.",
         f"Networks play unseen boards with no retraining (best solves "
         f"{pct(pm(f.c3.loc['MaskablePPO (v2, 1M steps)', 'test solved %']).mean, 1)} in the BFS number of moves), "
         f"but a one-step greedy rule solves {pct(pm(f.c3.loc[rule, 'test solved %']).mean, 1)}."],
    ], "Environments A to C.", size=8.5, widths=[1.5, 2.4, 2.4])
    rep.heading("7.2 Why use RL if BFS can solve the problem?", 2)
    rep.text(
        "On the core game, BFS is the better tool. It needs three things: a known model (the rules), "
        "deterministic transitions, and a state space small enough to list. The core game has all three, "
        "so BFS returns the exact optimum at once while the RL agents needed practice to match it. A "
        "classical planner is simpler and more appropriate whenever those three hold.",
        "RL earns its place when one of them fails:",
    )
    rep.bullets([
        "Stochastic transitions (environment B): there is no single shortest path. The goal becomes the "
        "expected number of moves or the expected return, which BFS cannot express.",
        "Unknown model: value iteration matched RL with random dice only because the dice probabilities were "
        "known. RL needs only the ability to play, learning from experience alone.",
        "Large or changing state spaces (environment C): a table must be retrained for every new board, but a "
        "network with a local view can play a new board at once. This is generalisation, not optimality.",
    ])
    rep.text(
        "The limits of RL show here as well: it needs many games of practice, its result depends on the reward "
        "design (the loop of Section 5.6), and on new boards a hand-written rule was still hard to beat.",
        "Objective used for the comparison. BFS minimises the number of moves; the RL agents maximise the "
        f"expected discounted return (γ = {r.gamma:g}). With a step cost of {r.rewards['normal']:+g} these agree "
        "on boards 30 to 100 but not on the 200-square board. With random dice the comparison is the average "
        "moves and the winning probability over many games.",
    )


def closing(rep: Report, f: Facts, meta: dict) -> None:
    r = f.r
    rep.heading("8. Limitations")
    rep.bullets([
        f"Each configuration uses {len(r.tab_seeds)} seeds: enough for clear effects, not for small "
        "differences between deep RL algorithms.",
        "Deep RL settings were not tuned per algorithm; tuning or longer training could change their ranking.",
        "Episode budgets were generous, so convergence points, not budgets, measure speed.",
        "All boards come from one generator. Layouts with ladder-snake cycles near the start could change the "
        "conclusions about reward design.",
        "Challenge 2 uses tabular agents only. In Challenge 4, Q-Learning raced on boards 30 and 50, and DQN "
        "raced only the single-player optimum on the 100-square board.",
    ])
    rep.heading("9. Conclusion")
    rep.text(
        "The agent learns to play the Smart Dice game optimally from experience alone: both tabular methods "
        f"reach the shortest game ({slash(f.bfs)} moves) on every board and seed, without being told the "
        "shortest path. Q-Learning learns fastest and most stably in this deterministic game; SARSA needs a "
        "decaying learning rate to settle but ends with the better whole policy. Deep RL reaches the same "
        "result at a higher cost, and its value appears on new boards, where a table cannot be used. The "
        "experiments also show where RL needs care: the reward table can be hacked by a small change, and "
        "when the rules are known and fixed, BFS is the simpler answer.",
    )
    rep.heading("References")
    for _, ref in REFERENCES:
        rep.doc.add_paragraph(ref, style="List Number")
    rep.heading("Appendix A. Reproducing the results")
    rep.text(
        f"Repository: {meta['repository']}. Open SmartDice_RL.ipynb in Google Colab and choose Runtime → Run "
        "all; results are written to results/ with fixed seeds. To rebuild this report and the slides from "
        "those results:",
    )
    p = rep.doc.add_paragraph()
    run = p.add_run("pip install python-docx python-pptx pyyaml pandas\n"
                    "python report/build_report.py\npython report/build_slides.py")
    run.font.name, run.font.size = "Courier New", Pt(9)
    rep.heading("Appendix B. Reused code and libraries")
    rep.text(
        "The environment, the board generator, BFS, value iteration, Q-Learning and SARSA were written for "
        "this project. DQN, PPO and A2C come from stable-baselines3 and MaskablePPO from sb3-contrib; the "
        "environment follows the Gymnasium interface. Other libraries: NumPy, pandas, matplotlib, PyTorch, "
        "Gradio, python-docx and python-pptx.",
    )


def main() -> None:
    meta, res = load_meta(), Results()
    f = Facts(res)
    rep = Report()
    title_page(rep, meta)
    summary(rep, f)
    introduction(rep)
    environment(rep, f)
    methods(rep, f)
    results(rep, f)
    challenges(rep, f)
    answers(rep, f)
    extension(rep, f)
    closing(rep, f, meta)
    rep.resolve()
    rep.doc.save(OUT)
    print(f"wrote {OUT.relative_to(OUT.parents[1])}: {rep.tables} tables, {rep.figures} figures")


if __name__ == "__main__":
    main()
