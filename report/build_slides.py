"""report/SmartDice_RL_Slides.pptx: about 13 slides for the discussion, with speaker notes.

    python report/build_slides.py

Numbers come from common.py, like the report. The look comes from the `theme:` block of meta.yaml
(colours, fonts, background pattern, or a .pptx template), so a new theme needs no code change.
"""
from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from build_report import Facts
from common import ALGOS, BOARDS, FIG, Results, load_meta, num, pct, pm, slash

OUT = Path(__file__).parent / "SmartDice_RL_Slides.pptx"
W, H = 13.333, 7.5
ASSETS = Path(tempfile.mkdtemp(prefix="slides_"))


def rgb(hex_: str) -> RGBColor:
    return RGBColor.from_string(hex_.lstrip("#"))


def rgba(hex_: str, alpha: int = 255) -> tuple:
    h = hex_.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


# ---------------------------------------------------------------------------- drawn theme assets
def lace_background(theme: dict, path: Path, px=(2000, 1125)) -> Path:
    """Sage background with a faint lace pattern: rosettes, scallops and a dotted net."""
    img = Image.new("RGBA", px, rgba(theme["background"]))
    if theme.get("pattern", "lace") == "lace":
        layer = Image.new("RGBA", px, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        lace = theme["lace"]
        rnd = random.Random(7)
        step = 22
        for y in range(0, px[1] + step, step):            # the net
            for x in range(0, px[0] + step, step):
                ox = step // 2 if (y // step) % 2 else 0
                d.ellipse([x + ox - 2, y - 2, x + ox + 2, y + 2], outline=rgba(lace, 95), width=1)
        tile = 250
        for cy in range(0, px[1] + tile, tile):
            for cx in range(0, px[0] + tile, tile):
                x0 = cx + (tile // 2 if (cy // tile) % 2 else 0) + rnd.randint(-15, 15)
                y0 = cy + rnd.randint(-15, 15)
                for r_, a in ((70, 130), (54, 105), (30, 130)):            # rings
                    d.ellipse([x0 - r_, y0 - r_, x0 + r_, y0 + r_], outline=rgba(lace, a), width=3)
                for k in range(12):                                     # petals
                    t = 2 * math.pi * k / 12
                    px_, py_ = x0 + 42 * math.cos(t), y0 + 42 * math.sin(t)
                    d.ellipse([px_ - 10, py_ - 10, px_ + 10, py_ + 10], fill=rgba(lace, 80))
                for k in range(24):                                     # scalloped edge
                    t = 2 * math.pi * k / 24
                    px_, py_ = x0 + 84 * math.cos(t), y0 + 84 * math.sin(t)
                    d.arc([px_ - 12, py_ - 12, px_ + 12, py_ + 12], 0, 360, fill=rgba(lace, 85), width=2)
                    d.ellipse([px_ - 2, py_ - 2, px_ + 2, py_ + 2], fill=rgba(lace, 90))
        layer = layer.filter(ImageFilter.GaussianBlur(0.6))
        img = Image.alpha_composite(img, layer)
    img.convert("RGB").save(path, quality=92)
    return path


def blob(color: str, w_in: float, h_in: float, path: Path, seed: int = 1) -> Path:
    """A soft cloud-shaped blob (union of circles around a rounded rectangle), like a cut-out sticker."""
    scale = 160
    w, h = int(w_in * scale), int(h_in * scale)
    big = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    rnd = random.Random(seed)
    r = min(w, h) * 0.42
    pad = r * 1.05
    d.rounded_rectangle([pad, pad, 2 * w - pad, 2 * h - pad], radius=r, fill=rgba(color))
    perimeter = 2 * ((2 * w - 2 * pad) + (2 * h - 2 * pad))
    n = max(8, int(perimeter / (r * 1.1)))
    for k in range(n):
        t = k / n * perimeter
        x, y = pad, pad
        sides = [(2 * w - 2 * pad, (1, 0)), (2 * h - 2 * pad, (0, 1)), (2 * w - 2 * pad, (-1, 0)), (2 * h - 2 * pad, (0, -1))]
        for length, (dx, dy) in sides:
            step = min(t, length)
            x, y, t = x + dx * step, y + dy * step, t - step
        rr = r * rnd.uniform(0.85, 1.05)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=rgba(color))
    big.resize((w, h), Image.LANCZOS).save(path)
    return path


# ---------------------------------------------------------------------------- deck
class Deck:
    def __init__(self, theme: dict, meta: dict):
        self.t, self.meta = theme, meta
        template = theme.get("template") or ""
        self.prs = Presentation(str(Path(__file__).parent / template)) if template else Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.bg = None if template else lace_background(theme, ASSETS / "background.jpg")
        self.count = 0

    # -- primitives
    def new(self, title: str | None, notes: str):
        layout = self.prs.slide_layouts[6]
        s = self.prs.slides.add_slide(layout)
        self.count += 1
        if self.bg:
            s.shapes.add_picture(str(self.bg), 0, 0, Inches(W), Inches(H))
        if title:
            self.title(s, title)
        s.notes_slide.notes_text_frame.text = notes
        if self.count > 1:
            self.label(s, f"{self.meta['short_title']}  ·  {self.meta['student']}", 0.5, H - 0.45, 8, 0.35,
                       12, self.t["accent"])
            self.label(s, str(self.count), W - 1.0, H - 0.45, 0.6, 0.35, 12, self.t["accent"], PP_ALIGN.RIGHT)
        return s

    def title(self, s, text: str, size: int = 34) -> None:
        width = min(W - 1.0, 1.2 + 0.235 * len(text) * size / 34)
        path = blob(self.t["accent"], width, 1.15, ASSETS / f"blob{self.count}.png", seed=self.count)
        s.shapes.add_picture(str(path), Inches(0.35), Inches(0.2), Inches(width), Inches(1.15))
        self.label(s, text, 0.35, 0.2, width, 1.15, size, self.t["accent_text"], PP_ALIGN.CENTER,
                   font=self.t["title_font"], anchor=MSO_ANCHOR.MIDDLE)

    def label(self, s, text, x, y, w, h, size, color, align=PP_ALIGN.LEFT, font=None, bold=False,
              anchor=MSO_ANCHOR.TOP):
        box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap, tf.vertical_anchor = True, anchor
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Inches(0.05))
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.size, r.font.bold = Pt(size), bold
            r.font.name = font or self.t["body_font"]
            r.font.color.rgb = rgb(color)
        return box

    def panel(self, s, x, y, w, h, color=None):
        shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shp.adjustments[0] = 0.06
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(color or self.t["panel"])
        shp.line.fill.background()
        shp.shadow.inherit = False
        return shp

    def bullets(self, s, items, x, y, w, h, size=20, panel=True):
        if panel:
            self.panel(s, x, y, w, h)
        box = s.shapes.add_textbox(Inches(x + 0.25), Inches(y + 0.2), Inches(w - 0.5), Inches(h - 0.4))
        tf = box.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(10)
            bold, _, rest = item.partition("|") if "|" in item else ("", "", item)
            if bold:
                r = p.add_run()
                r.text = bold
                r.font.bold, r.font.size, r.font.name = True, Pt(size), self.t["body_font"]
                r.font.color.rgb = rgb(self.t["accent"])
            r = p.add_run()
            r.text = ("" if bold else "•  ") + rest
            r.font.size, r.font.name = Pt(size), self.t["body_font"]
            r.font.color.rgb = rgb(self.t["text"])

    def picture(self, s, name: str, x, y, w, h):
        """Figure on a cream panel, fitted inside the box with its aspect ratio kept."""
        self.panel(s, x, y, w, h)
        iw, ih = Image.open(FIG / name).size
        bw, bh = w - 0.3, h - 0.3
        scale = min(bw / iw, bh / ih)
        pw, ph = iw * scale, ih * scale
        s.shapes.add_picture(str(FIG / name), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                             Inches(pw), Inches(ph))

    def stat(self, s, value: str, caption: str, x, y, w=2.9, h=1.6, size=40):
        self.panel(s, x, y, w, h, self.t["accent"])
        self.label(s, value, x, y + 0.08, w, h * 0.55, size, self.t["accent_text"], PP_ALIGN.CENTER,
                   font=self.t["title_font"], anchor=MSO_ANCHOR.MIDDLE)
        self.label(s, caption, x + 0.1, y + h * 0.58, w - 0.2, h * 0.4, 14, self.t["panel"], PP_ALIGN.CENTER)

    def table(self, s, header, rows, x, y, w, h, size=16, col_widths=None):
        self.panel(s, x - 0.1, y - 0.1, w + 0.2, h + 0.2)
        shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = shape.table
        if col_widths:
            for j, cw in enumerate(col_widths):
                tbl.columns[j].width = Inches(cw)
        for i, values in enumerate([header, *rows]):
            for j, v in enumerate(values):
                cell = tbl.cell(i, j)
                cell.text = str(v)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(self.t["accent"] if i == 0 else self.t["panel"])
                cell.margin_left = cell.margin_right = Inches(0.06)
                for p in cell.text_frame.paragraphs:
                    p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                    for r in p.runs:
                        r.font.size, r.font.name = Pt(size), self.t["body_font"]
                        r.font.bold = i == 0
                        r.font.color.rgb = rgb(self.t["accent_text"] if i == 0 else self.t["text"])

    def save(self, path: Path) -> None:
        self.prs.save(path)


# ---------------------------------------------------------------------------- slides
def build(deck: Deck, f: Facts, meta: dict) -> None:
    r, t = f.r, deck.t
    q = "Q-Learning"

    # 1. title
    s = deck.new(None, "Introduce the project in one sentence: an agent learns which dice value to choose on every "
                       "square of a snakes-and-ladders board, and we compare what it learns with the exact shortest path.")
    path = blob(t["accent"], 10.6, 3.0, ASSETS / "title_blob.png", seed=3)
    s.shapes.add_picture(str(path), Inches((W - 10.6) / 2), Inches(0.9), Inches(10.6), Inches(3.0))
    deck.label(s, "Smart Dice\nlearning to choose the dice", (W - 10.6) / 2, 0.9, 10.6, 3.0, 48,
               t["accent_text"], PP_ALIGN.CENTER, font=t["title_font"], anchor=MSO_ANCHOR.MIDDLE)
    deck.panel(s, 2.4, 4.3, W - 4.8, 2.5)
    deck.label(s, f"{meta['student']}  ·  ID {meta['student_id']}\n{meta['course']}\n"
                  f"{meta['instructor']}  ·  {meta['submission_date']}",
               2.4, 4.5, W - 4.8, 2.1, 22, t["text"], PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # 2. MDP
    s = deck.new("The game as an MDP",
                 "Markov: the next square and reward depend only on the current square and the chosen dice. "
                 "Overshooting the goal keeps the agent in place with a penalty, so all six actions exist on every "
                 f"square. Episodes are cut off after {r.max_steps_factor}N moves.")
    R = r.rewards
    deck.bullets(s, [
        "State|  the square, 1 to N",
        "Action|  the dice value, 1 to 6",
        "Transition|  deterministic: move, then ladder or snake; past N = stay",
        f"Reward|  goal {R['goal']:+g}, ladder {R['ladder']:+g}, snake {R['snake']:+g}, "
        f"move {R['normal']:+g}, invalid {R['invalid']:+g}",
        f"Discount|  γ = {r.gamma:g}",
    ], 0.5, 1.6, 6.3, 5.2, size=20)
    deck.picture(s, "board30_bfs.png", 7.1, 1.6, 5.7, 2.9)
    deck.label(s, "board30 with the shortest game (BFS)", 7.1, 4.6, 5.7, 0.4, 14, t["accent"], PP_ALIGN.CENTER)
    deck.stat(s, slash(f.bfs), f"moves in the shortest game on {slash(f.n)} squares", 7.1, 5.1, 5.7, 1.6, size=36)

    # 3. boards and baselines
    s = deck.new("Boards and baselines",
                 "Success rate cannot judge learning: a random player always finishes within the limit. So agents are "
                 "judged on moves against the BFS optimum, return, and the share of squares where their dice is optimal.")
    rows = []
    base = r.table("day1_baselines")
    for b, n_, bfs, rm in zip(BOARDS, f.n, f.bfs, f.random_moves):
        exp = next(e for e in r.experiments if e["name"] == b)
        a6 = f.always6[b]
        rows.append([b, f"{exp['n_snakes']} / {exp['n_ladders']}", bfs, num(rm, 1),
                     "lost" if a6["success %"] == 0 else f"{num(a6['avg moves'])} moves"])
    deck.table(s, ["Board", "Snakes / ladders", "BFS moves", "Random: avg moves", "Always 6"], rows,
               0.6, 1.7, 8.2, 2.6, size=18, col_widths=[1.5, 1.8, 1.4, 1.9, 1.6])
    deck.stat(s, pct(min(f.random_success)), "games a random player finishes", 9.3, 1.6, 3.5, 2.0)
    deck.bullets(s, [
        "The best dice value depends on the square: no fixed rule works.",
        "Two exact references: BFS (fewest moves) and value iteration (highest return, Q*).",
    ], 0.5, 4.8, 12.3, 1.9, size=20)

    # 4. methods
    cfg = r.tab_cfg
    s = deck.new("Q-Learning and SARSA",
                 "The only difference is the target. Q-Learning uses the best next action (off-policy); SARSA uses the "
                 "next action it really takes, which is sometimes random (on-policy).")
    deck.panel(s, 0.5, 1.6, 6.0, 2.3)
    deck.label(s, "Q-Learning (off-policy)", 0.7, 1.7, 5.6, 0.5, 22, t["accent"], bold=True)
    deck.label(s, "Q(s,a) ← Q(s,a) + α [ r + γ max Q(s',a') − Q(s,a) ]", 0.7, 2.4, 5.6, 1.2, 20, t["text"])
    deck.panel(s, 6.8, 1.6, 6.0, 2.3)
    deck.label(s, "SARSA (on-policy)", 7.0, 1.7, 5.6, 0.5, 22, t["accent"], bold=True)
    deck.label(s, "Q(s,a) ← Q(s,a) + α [ r + γ Q(s',a') − Q(s,a) ]\na' = the next action actually taken",
               7.0, 2.4, 5.6, 1.4, 20, t["text"])
    deck.bullets(s, [
        f"α = {cfg['alpha']:g}, γ = {cfg['gamma']:g}, ε from {cfg['eps_start']:g} to {cfg['eps_end']:g} "
        f"over {cfg['eps_decay_frac'] * 100:.0f}% of episodes",
        f"{slash(list(r.tab_episodes.values()), num)} episodes, {len(r.tab_seeds)} seeds per board",
        f"Also: DQN, PPO, A2C (stable-baselines3, MLP {'×'.join(map(str, r.net))})",
    ], 0.5, 4.2, 12.3, 2.5, size=20)

    # 5. learning curves
    s = deck.new("Learning curves",
                 "Rows are the three boards. Columns: total reward, moves, success rate, optimal-action %. Reward and "
                 "moves improve within the first few hundred episodes; success is high almost from the start, which is why it cannot judge learning.")
    deck.picture(s, "tabular_learning_curves.png", 1.4, 1.5, 10.5, 5.4)

    # 6. per-configuration results
    s = deck.new("Results per board",
                 "All six configurations end with the shortest game. Q-Learning settles quickly and stays; SARSA with a "
                 "constant learning rate keeps switching between near-equal routes (late stability).")
    rows = []
    for b in BOARDS:
        for a in ALGOS.values():
            sm, _ = r.train_mean(b, a, "success")
            rows.append([b, a, num(f.tab_value(b, a, "greedy moves").mean), f"{sm:.0f}%",
                         num(f.tab_value(b, a, "train moves (last 100)").mean, 1),
                         num(f.tab_value(b, a, "train return (last 100)").mean),
                         num(f.tab_value(b, a, "episodes to optimal").mean),
                         pct(f.tab_value(b, a, "late stability %").mean)])
    deck.table(s, ["Board", "Agent", "Greedy moves", "Success", "Moves (last 100)", "Return (last 100)",
                   "Episodes to optimal", "Late stability"], rows, 0.6, 1.6, 12.1, 4.3, size=16,
               col_widths=[1.3, 1.6, 1.4, 1.2, 1.7, 1.7, 1.7, 1.5])
    deck.label(s, f"Mean over seeds. Moves and return include exploration (ε = {cfg['eps_end']:g} at the end).", 0.6, 6.3, 12, 0.4,
               14, t["accent"])

    # 7. SARSA and learning rate, policy differences
    sarsa_decay = [f.alpha_value(b, "SARSA", "0.1 ->", "episodes to optimal").mean for b in BOARDS]
    s = deck.new("Why the two agents differ",
                 "Most differences are ties: two dice values equally good. SARSA's target includes its own random moves, "
                 "so with a constant α its choice keeps flipping; letting α decay with ε fixes it.")
    deck.picture(s, "sarsa_alpha_decay.png", 0.5, 1.6, 12.3, 3.0)
    d = f.diffs
    deck.stat(s, slash([x for x, _ in d]), "squares where the seed-0 policies differ", 0.5, 4.9, 4.0, 1.8, size=32)
    deck.stat(s, slash([y for _, y in d]), "of them: both choices optimal", 4.65, 4.9, 4.0, 1.8, size=32)
    deck.stat(s, slash(sarsa_decay, num), "episodes for SARSA with α 0.1 → 0.01", 8.8, 4.9, 4.0, 1.8, size=32)

    # 8. five agents
    s = deck.new("Five agents compared",
                 f"Optimal runs out of 9: {', '.join(f'{a} {f.optimal_seeds[a][0]}' for a in f.optimal_seeds)}. "
                 "Steps are environment steps, so tabular and deep agents compare fairly.")
    deck.picture(s, "all_agents_learning_curves.png", 0.5, 1.5, 7.6, 5.3)
    deck.stat(s, f"{num(f.dqn_ratio[0])}–{num(f.dqn_ratio[1])}×", "more steps for DQN than Q-Learning", 8.4, 1.5, 4.4, 1.6)
    deck.bullets(s, [f"{a}|  {f.optimal_seeds[a][0]} / {f.optimal_seeds[a][1]} optimal" for a in f.optimal_seeds],
                 8.4, 3.3, 4.4, 3.5, size=20)

    # 9. demo
    replay = r.replay("board100")
    s = deck.new("Before and after training",
                 "Left: a random game. Right: the trained agents. Live demo: the web app or the Gradio cell in the notebook.")
    deck.picture(s, "board100_before_after.png", 0.5, 1.5, 12.3, 4.0)
    route = " → ".join([str(replay[0][0])] + [str(m[2]) for m in replay])
    deck.bullets(s, [f"Trained Q-Learning on board100|  {route}  ({len(replay)} moves, "
                     f"{sum(1 for m in replay if m[3] == 'ladder')} ladders, no snakes)"],
                 0.5, 5.7, 12.3, 1.1, size=20)

    # 10. reward design
    loops = f.loops["loop"]
    s = deck.new("Reward design can be hacked",
                 "Each climb pays now; the snake's penalty comes a move later, discounted. Above the threshold, "
                 "the optimal policy loops ladder, snake, ladder forever instead of finishing.")
    deck.stat(s, f"+{r.rewards['ladder']:.0f}", "ladder reward in the brief", 0.6, 1.7, 3.8, 1.9, size=48)
    deck.stat(s, f"+{loops['board30']}", "loops forever on board30", 4.75, 1.7, 3.8, 1.9, size=48)
    deck.stat(s, f"+{loops['board100']}", "loops forever on board100", 8.9, 1.7, 3.8, 1.9, size=48)
    deck.bullets(s, [
        f"Shaping helps speed|  board100 optimal after {num(f.speed_value('board100', 'brief', 'episodes to optimal').mean)} "
        f"episodes with the brief's rewards, {num(f.speed_value('board100', 'sparse', 'episodes to optimal').mean)} with sparse rewards",
        "Same optimal game|  under the brief, sparse, no-step-cost and goal-only rewards",
        f"Reward defines 'optimal'|  on 200 squares the best-return game is {f.b200['moves']} moves, not {f.b200['bfs']}",
    ], 0.5, 4.0, 12.3, 2.8, size=20)

    # 11. harder versions
    b100 = f.c1["board100"]
    rule, best = "One-step-greedy rule", "MaskablePPO (v2, 1M steps)"
    s = deck.new("Harder versions of the game",
                 "Random dice: two dice are rolled and the agent picks one, so BFS no longer applies. New boards: one "
                 f"network trained on {r.c3_per_board[r.c3_per_board.split == 'train'].board.nunique()} boards plays "
                 f"{r.c3_per_board[r.c3_per_board.split == 'test'].board.nunique()} unseen ones. Bottom: on larger boards Q-Learning still needs "
                 "fewer steps than DQN (left), and both end with most squares optimal (right).")
    deck.label(s, "Random dice (board100)", 0.6, 1.6, 6, 0.5, 22, t["accent"], bold=True)
    deck.stat(s, num(b100["Q-Learning"]["avg moves"], 1), "Q-Learning, avg moves", 0.6, 2.2, 2.9, 1.7)
    deck.stat(s, num(b100["Value-iteration optimum"]["avg moves"], 1), "exact optimum", 3.6, 2.2, 2.9, 1.7)
    deck.label(s, "Unseen boards: solved optimally", 6.9, 1.6, 6, 0.5, 22, t["accent"], bold=True)
    deck.stat(s, pct(pm(f.c3.loc[best, "test solved %"]).mean), "best network (MaskablePPO)", 6.9, 2.2, 2.9, 1.7)
    deck.stat(s, pct(pm(f.c3.loc[rule, "test solved %"]).mean), "one-step greedy rule", 9.9, 2.2, 2.9, 1.7)
    deck.picture(s, "challenge5_scaling.png", 0.5, 4.2, 12.3, 2.6)

    # 12. Challenges 2 and 4
    v = f.c2_val.loc["board50"]
    ql2 = pm(f.c2_row("board50", "Q-Learning")["gap to optimum %"]).mean
    c4 = f.c4.set_index(["board", "opponent", "my policy"])
    key = ("board30", "one-step-greedy rule")
    win = {k: pm(c4.loc[(*key, k), "exact win %"]).mean for k in (
        "best response (value iteration)", "single-player optimum (race-agnostic)", "fastest single-player policy (race-agnostic)")}
    ch = r.table("challenge4_policy_changes")
    ch30 = ch[(ch.board == "board30") & (ch.opponent == key[1])].iloc[0]
    d4 = r.table("challenge4_dqn_board100").set_index("my policy")
    d4_dqn = pm(d4[d4.index.str.startswith("DQN")].iloc[0]["exact win %"]).mean
    d4_best = float(d4.loc["best response (value iteration)", "exact win %"])
    s = deck.new("Two more rules: a snake skip and a race",
                 "Both use random dice, so value iteration gives the exact optimum and learned policies are scored "
                 "exactly. Skip: the optimum always spends it, and also changes its dice to land on a snake head on "
                 "purpose. Race: the best response is almost exactly the fastest single-player policy; the Challenge 1 "
                 "policy loses because it maximises reward, not the chance of arriving first. On board100 (210,000 "
                 f"states) DQN reaches {d4_dqn:.1f}% after {num(r.nb.const['C4_DQN_STEPS'])} steps, against "
                 f"{d4_best:.1f}% for the best response.")
    deck.label(s, "One snake skip (board50)", 0.6, 1.5, 6, 0.5, 22, t["accent"], bold=True)
    deck.stat(s, f"+{v['two dice: value of the skip']:.1f}", "expected return the skip is worth", 0.6, 2.1, 2.9, 1.7)
    deck.stat(s, f"{ql2:.1f}%", "Q-Learning below the optimum", 3.6, 2.1, 2.9, 1.7)
    deck.label(s, "Racing the greedy rule (board30)", 6.9, 1.5, 6, 0.5, 22, t["accent"], bold=True)
    deck.stat(s, pct(win["best response (value iteration)"], 1), "best response win rate", 6.9, 2.1, 2.9, 1.7)
    deck.stat(s, pct(win["single-player optimum (race-agnostic)"], 1), "Challenge 1 policy win rate", 9.9, 2.1, 2.9, 1.7)
    deck.picture(s, "challenge4_race_policies.png", 0.5, 4.1, 12.3, 2.9)

    # 13. research question and conclusion
    s = deck.new("Why RL if BFS works?",
                 "BFS needs a known model, deterministic moves and a small state space. The core game has all three, so "
                 "BFS is simpler there. RL is for when one of them fails. Then invite questions.")
    deck.bullets(s, [
        "Core game|  BFS is exact and instant; RL matches it after practice",
        "Random dice|  no shortest path exists; RL learns a near-optimal policy from play",
        "Unknown rules|  RL only needs to play, not the model",
        "New boards|  a network plays them with no retraining; a table cannot",
        "Takeaway|  Q-Learning learns fastest here; reward design needs care",
    ], 0.5, 1.6, 12.3, 4.6, size=22)
    deck.label(s, "Thank you. Questions?", 0.5, 6.35, 12.3, 0.6, 26, t["accent"], PP_ALIGN.CENTER,
               font=t["title_font"])


def main() -> None:
    meta = load_meta()
    deck = Deck(meta["theme"], meta)
    build(deck, Facts(Results()), meta)
    deck.save(OUT)
    print(f"wrote {OUT.relative_to(OUT.parents[1])}: {deck.count} slides")


if __name__ == "__main__":
    main()
