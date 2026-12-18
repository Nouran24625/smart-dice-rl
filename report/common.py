"""What the report and the slides share: results read from results/, the notebook's settings and
saved outputs, the board layouts, and the references.

No number about an experiment is typed in this folder. Tables come from results/*.csv, board layouts
and policies from app/policies/*.json, settings (episodes, seeds, hyperparameters, rewards) from the
code cells of SmartDice_RL.ipynb, and the few results that exist only as printed output (the
reward-hacking thresholds, the 200-square game) from the notebook's saved outputs.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
POLICIES = ROOT / "app" / "policies"
NOTEBOOK = ROOT / "SmartDice_RL.ipynb"
BOARDS = ("board30", "board50", "board100")
ALGOS = {"qlearning": "Q-Learning", "sarsa": "SARSA"}
DRL = {"dqn": "DQN", "ppo": "PPO", "a2c": "A2C"}


def load_meta() -> dict:
    return yaml.safe_load((Path(__file__).parent / "meta.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- values stored as "mean ± std"
@dataclass
class PM:
    """A cell such as '627 ± 270 (1 seed(s) not reached)' or 'not reached'."""
    raw: str
    mean: float | None
    std: float | None
    missed: int

    def __str__(self) -> str:
        return self.raw


def pm(value) -> PM:
    raw = str(value).strip()
    m = re.match(r"^(-?[\d.]+)\s*±\s*(-?[\d.]+)(?:\s*\((\d+) seed\(s\) not reached\))?$", raw)
    if m:
        return PM(raw, float(m.group(1)), float(m.group(2)), int(m.group(3) or 0))
    try:
        return PM(raw, float(raw), 0.0, 0)
    except ValueError:
        return PM(raw, None, None, 0)


def num(x: float | None, digits: int = 0) -> str:
    """A number for the text: thousands separators, fixed decimals."""
    if x is None:
        return "n/a"
    return f"{x:,.{digits}f}"


def pct(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}%"


def slash(values, fmt=str) -> str:
    """'4 / 5 / 6' for the three core boards."""
    return " / ".join(fmt(v) for v in values)


# ---------------------------------------------------------------- the notebook
class Notebook:
    """Settings from the notebook's code (first assignment of each name) and its printed outputs."""

    def __init__(self, path: Path = NOTEBOOK):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        self.code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        self.outputs = "\n".join(self._output(c) for c in cells if c["cell_type"] == "code")
        self.const: dict = {}
        self.classes: dict[str, dict] = {}
        self.functions: dict[str, dict] = {}
        for src in self.code:
            try:
                tree = ast.parse(src)
            except SyntaxError:      # cells with shell commands (!pip ...)
                continue
            for node in tree.body:
                self._collect(node)

    @staticmethod
    def _output(cell) -> str:
        text = ""
        for out in cell.get("outputs", []):
            if "text" in out:
                text += "".join(out["text"])
            elif "data" in out and "text/plain" in out["data"]:
                text += "".join(out["data"]["text/plain"])
        return text

    def _eval(self, node):
        env = self.const
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Dict):
            return {self._eval(k): self._eval(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [self._eval(e) for e in node.elts]
            return items if isinstance(node, ast.List) else tuple(items)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = self._eval(node.left), self._eval(node.right)
            ops = {ast.Add: a.__add__, ast.Sub: a.__sub__, ast.Mult: a.__mul__}
            return ops[type(node.op)](b)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [self._eval(a) for a in node.args]
            if node.func.id == "dict":
                return {kw.arg: self._eval(kw.value) for kw in node.keywords}
            if node.func.id in ("range", "list"):
                return {"range": range, "list": list}[node.func.id](*args)
        raise ValueError("not a literal")

    def _collect(self, node) -> None:
        try:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], self._eval(node.value)
                if isinstance(target, ast.Name):
                    self.const.setdefault(target.id, value)
                elif isinstance(target, ast.Tuple) and all(isinstance(e, ast.Name) for e in target.elts):
                    for e, v in zip(target.elts, value):
                        self.const.setdefault(e.id, v)
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        if isinstance(node, ast.FunctionDef):
            args = node.args.args[len(node.args.args) - len(node.args.defaults):]
            defaults = {}
            for a, d in zip(args, node.args.defaults):
                try:
                    defaults[a.arg] = self._eval(d)
                except (ValueError, KeyError):
                    pass
            self.functions.setdefault(node.name, defaults)
        if isinstance(node, ast.ClassDef):
            fields = {}
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value:
                    try:
                        fields[item.target.id] = self._eval(item.value)
                    except (ValueError, KeyError):
                        pass
            self.classes[node.name] = fields

    def find(self, pattern: str, flags: int = 0) -> list[tuple]:
        return re.findall(pattern, self.outputs, flags)


# ---------------------------------------------------------------- everything the documents need
class Results:
    def __init__(self):
        self.nb = Notebook()
        c = self.nb.const
        self.rewards: dict = c["REWARDS"]
        self.gamma: float = c["GAMMA"]
        self.max_steps_factor: int = c["MAX_STEPS_FACTOR"]
        self.experiments: list[dict] = c["EXPERIMENTS"]
        self.tab_episodes: dict = c["TAB_EPISODES"]
        self.tab_seeds: list = c["TAB_SEEDS"]
        self.drl_steps: dict = c["DRL_STEPS"]
        self.drl_config: dict = c["DRL_CONFIG"]
        self.net = c["NET"]["net_arch"]
        self.schemes: dict = c["REWARD_SCHEMES"]
        self.tab_cfg: dict = self.nb.classes["TabularConfig"]
        self.c3 = {k: c[k] for k in c if k.startswith("C3_")}

        self.boards = {name: json.loads((POLICIES / f"core_{name}.json").read_text())
                       for name in (*BOARDS, "board200")}
        self.csv = {p.stem: pd.read_csv(p) for p in RES.glob("*.csv")}
        self.c3_per_board = pd.read_csv(RES / "challenge3" / "final_per_board.csv")
        self.train = self._training_stats()

    # ---- tables as stored
    def table(self, name: str) -> pd.DataFrame:
        return self.csv[name]

    def row(self, name: str, **where) -> pd.Series:
        df = self.csv[name]
        for k, v in where.items():
            df = df[df[k] == v]
        if len(df) != 1:
            raise KeyError(f"{name}: {where} matches {len(df)} rows")
        return df.iloc[0]

    def get(self, name: str, column: str, **where) -> PM:
        return pm(self.row(name, **where)[column])

    # ---- boards
    def board(self, name: str) -> dict:
        b = self.boards[name]
        n = b["n"]
        ladders = {int(k): v for k, v in b["ladders"].items()}
        snakes = {int(k): v for k, v in b["snakes"].items()}
        playable = [s for s in range(1, n) if s not in ladders and s not in snakes]
        return dict(n=n, ladders=ladders, snakes=snakes, playable=playable, bfs=b["bfs_moves"],
                    qstar_return=b["qstar_return"], dist=b["bfs_dist"], qstar_opt=b["qstar_opt"],
                    agents=b["agents"])

    def step(self, name: str, s: int, die: int) -> int:
        b = self.board(name)
        t = s + die
        if t > b["n"]:
            return s
        return b["ladders"].get(t, b["snakes"].get(t, t))

    def bfs_optimal_dice(self, name: str, s: int) -> set[int]:
        b, d = self.board(name), self.board(name)["dist"]
        return {a for a in range(1, 7) if s + a <= b["n"] and d[self.step(name, s, a) - 1] == d[s - 1] - 1}

    def qstar_dice(self, name: str, s: int) -> set[int]:
        return set(self.board(name)["qstar_opt"][s - 1])

    def mask_disagreement(self, name: str) -> float:
        """% of playable squares where the sets of BFS-optimal and Q*-optimal dice differ."""
        sq = self.board(name)["playable"]
        diff = sum(self.bfs_optimal_dice(name, s) != self.qstar_dice(name, s) for s in sq)
        return 100 * diff / len(sq)

    def policy(self, name: str, agent: str) -> list[int]:
        """Greedy dice (1..6) per square from the exported seed-0 agent."""
        p = self.board(name)["agents"][agent]["policy"]
        return [int(ch) for ch in p] if isinstance(p, str) else [int(x) for x in p]

    def policy_differences(self, name: str) -> tuple[int, int]:
        """Squares where seed-0 Q-Learning and SARSA choose differently, and how many of those have
        both choices optimal (Q*)."""
        ql, sa = self.policy(name, "qlearning"), self.policy(name, "sarsa")
        diff = [s for s in self.board(name)["playable"] if ql[s - 1] != sa[s - 1]]
        both = [s for s in diff if {ql[s - 1], sa[s - 1]} <= self.qstar_dice(name, s)]
        return len(diff), len(both)

    def path(self, name: str, agent: str) -> list[int]:
        b, pol = self.board(name), self.policy(name, agent)
        s, squares = 1, [1]
        while s != b["n"] and len(squares) <= self.max_steps_factor * b["n"]:
            s = self.step(name, s, pol[s - 1])
            squares.append(s)
        return squares

    # ---- training logs (the brief's per-configuration measures)
    def _training_stats(self) -> pd.DataFrame:
        rows = []
        for board in BOARDS:
            for algo, label in ALGOS.items():
                for seed in self.tab_seeds:
                    log = pd.read_csv(RES / "tabular" / f"{algo}_{board}_seed{seed}_log.csv")
                    rows.append(dict(board=board, algorithm=label, seed=seed, episodes=len(log),
                                     success=100 * log["success"].mean(), moves=log["moves"].mean(),
                                     ret=log["return"].mean(),
                                     success_last=100 * log["success"].tail(100).mean(),
                                     moves_last=log["moves"].tail(100).mean(),
                                     ret_last=log["return"].tail(100).mean()))
        return pd.DataFrame(rows)

    def train_mean(self, board: str, algorithm: str, column: str) -> tuple[float, float]:
        d = self.train[(self.train.board == board) & (self.train.algorithm == algorithm)][column]
        return float(d.mean()), float(d.std(ddof=0))

    # ---- printed outputs of the notebook
    def loop_thresholds(self) -> dict:
        found = {b: int(v) for b, v in self.nb.find(r"(board\d+): the optimal policy starts looping at a ladder reward of \+(\d+)")}
        none = {b: int(v) for b, v in self.nb.find(r"(board\d+): no ladder-snake loop up to a \+(\d+) ladder reward")}
        return {"loop": found, "no_loop_up_to": none}

    def board200_game(self) -> dict:
        m = self.nb.find(r"Return-optimal \(Q\*\) game on board200: (\d+) moves, return (\d+) \(BFS: (\d+) moves\)")
        moves, ret, bfs = map(int, m[0])
        return dict(moves=moves, ret=ret, bfs=bfs)

    def replay(self, board: str = "board100") -> list[tuple[int, int, int, str, int]]:
        """(from, die, to, kind, reward) for each move of the printed seed-0 Q-Learning replay."""
        moves = self.nb.find(rf"\[{board}\] move\s+\d+:\s+(\d+) --dice (\d)-->\s+(\d+)\s+\((\w+)\)\s+reward ([+-]\d+)")
        return [(int(a), int(d), int(b), k, int(r)) for a, d, b, k, r in moves]


def drl_settings(res: Results) -> list[list[str]]:
    """One row per deep-RL algorithm, from DRL_CONFIG in the notebook."""
    rows = []
    for key, label in DRL.items():
        cfg = res.drl_config[key]
        kw = {k: v for k, v in cfg["kwargs"].items() if k not in ("gamma", "policy_kwargs")}
        text = ", ".join(f"{k} = {v:g}" if isinstance(v, float) else f"{k} = {v:,}" for k, v in kw.items())
        rows.append([label, str(cfg["n_envs"]), text])
    return rows


# ---------------------------------------------------------------- references
REFERENCES = [
    ("Bellman 1957", "Bellman, R. (1957). Dynamic Programming. Princeton University Press."),
    ("Moore 1959", "Moore, E. F. (1959). The shortest path through a maze. Proceedings of the "
                   "International Symposium on the Theory of Switching, Harvard University Press, 285-292."),
    ("Watkins & Dayan 1992", "Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8(3), 279-292."),
    ("Rummery & Niranjan 1994", "Rummery, G. A., & Niranjan, M. (1994). On-line Q-learning using "
                                "connectionist systems (Technical Report CUED/F-INFENG/TR 166). Cambridge University."),
    ("Ng et al. 1999", "Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward "
                       "transformations: Theory and application to reward shaping. Proceedings of ICML, 278-287."),
    ("Sutton & Barto 2018", "Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction "
                            "(2nd ed.). MIT Press."),
    ("Mnih et al. 2015", "Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. "
                         "Nature, 518(7540), 529-533."),
    ("Mnih et al. 2016", "Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement learning. "
                         "Proceedings of ICML, 1928-1937."),
    ("Schulman et al. 2017", "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). "
                             "Proximal policy optimization algorithms. arXiv:1707.06347."),
    ("Raffin et al. 2021", "Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). "
                           "Stable-Baselines3: Reliable reinforcement learning implementations. "
                           "Journal of Machine Learning Research, 22(268), 1-8."),
    ("Huang & Ontañón 2022", "Huang, S., & Ontañón, S. (2022). A closer look at invalid action masking in "
                             "policy gradient algorithms. Proceedings of FLAIRS-35."),
    ("Towers et al. 2024", "Towers, M., et al. (2024). Gymnasium: A standard interface for reinforcement "
                           "learning environments. arXiv:2407.17032."),
]


def cite(key: str) -> str:
    assert any(k == key for k, _ in REFERENCES), key
    return f"({key})"
