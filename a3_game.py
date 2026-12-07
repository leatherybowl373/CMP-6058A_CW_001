"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

@aim : To implement the game of Hinger, 
a two-player game played on a 5x5 grid, 
where players take turns to place their pieces on the board. 
The goal is to create regions of connected pieces and 
to maximize the number of regions while minimizing the opponent's regions.
@author: B13 (100430639, 100432516, 100463712, and 100463800)
@date:   04/12/2026

The Tkinter GUI from a3_game.py is built into this file: a human player can
still click a cell, or give a move with a hand sign from the webcam or a
stored image.
"""

import random
import tkinter as tk
from tkinter import ttk

from a1_state import State
from a2_agent import Agent

START_BOARD = [
    [1, 0, 0, 0, 1],
    [1, 1, 0, 0, 0],
    [0, 0, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [1, 1, 1, 0, 1],
]

CELL = 70
BG = "#1e1e2e"
DEAD = "#2a2a3a"
LIVE = "#89b4fa"
HINGE = "#f9e2af"
TEXT = "#cdd6f4"


def letter(row, col):
    return chr(65 + row * 5 + col)


def to_pos(move):
    idx = ord(move.upper()) - 65
    return idx // 5, idx % 5


def random_board(density=0.4, max_value=1):
    """
    Random 5x5 board. Each cell is active with probability `density`,
    with a value from 1 to max_value. Always has at least 3 active cells.
    """
    while True:
        board = [
            [random.randint(1, max_value) if random.random() < density else 0
             for _ in range(5)]
            for _ in range(5)
        ]
        if sum(1 for row in board for v in row if v > 0) >= 3:
            return board


class GameUI:
    def __init__(self, root):
        self.root = root
        root.title("Hinger")
        root.configure(bg=BG)

        self.state = None
        self.turn = 0
        self.scores = {"A": 100, "B": 100}
        self.game_over = False
        self.agents = {"A": None, "B": None}

        self.build_controls()
        self.build_boards()
        self.build_info()
        self.new_game()

    # ---------- layout ----------
    def build_controls(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(padx=10, pady=8, fill="x")

        self.kind = {}
        for i, label in enumerate(["A", "B"]):
            tk.Label(bar, text=f"Player {label}:", bg=BG, fg=TEXT).grid(row=0, column=i * 2, padx=(8, 2))
            var = tk.StringVar(value="Human" if label == "A" else "Agent")
            ttk.Combobox(bar, textvariable=var, values=["Human", "Agent"],
                         width=8, state="readonly").grid(row=0, column=i * 2 + 1)
            self.kind[label] = var

        tk.Label(bar, text="Mode:", bg=BG, fg=TEXT).grid(row=0, column=4, padx=(12, 2))
        self.mode = tk.StringVar(value="minimax")
        ttk.Combobox(bar, textvariable=self.mode, values=["minimax", "alphabeta"],
                     width=10, state="readonly").grid(row=0, column=5)

        ttk.Button(bar, text="New Game", command=self.new_game).grid(row=0, column=6, padx=12)
        self.z_btn = ttk.Button(bar, text="Forfeit (Z)", command=lambda: self.try_move("Z"))
        self.z_btn.grid(row=0, column=7)
        self.start_btn = ttk.Button(bar, text="Start Game", command=self.start_game)
        self.start_btn.grid(row=0, column=8, padx=(12, 0))

        self.random_var = tk.BooleanVar(value=True)
        tk.Checkbutton(bar, text="Random board", variable=self.random_var,
                       bg=BG, fg=TEXT, selectcolor=DEAD, activebackground=BG,
                       activeforeground=TEXT).grid(row=1, column=0, columnspan=2, pady=(6, 0))

        tk.Label(bar, text="Density:", bg=BG, fg=TEXT).grid(row=1, column=2, pady=(6, 0))
        self.density = tk.DoubleVar(value=0.4)
        tk.Scale(bar, variable=self.density, from_=0.1, to=0.9, resolution=0.05,
                 orient="horizontal", length=110, bg=BG, fg=TEXT,
                 highlightthickness=0).grid(row=1, column=3, columnspan=2, pady=(6, 0))

        tk.Label(bar, text="Max value:", bg=BG, fg=TEXT).grid(row=1, column=5, pady=(6, 0))
        self.max_val = tk.IntVar(value=1)
        ttk.Combobox(bar, textvariable=self.max_val, values=[1, 2, 3],
                     width=4, state="readonly").grid(row=1, column=6, pady=(6, 0))

    def build_boards(self):
        frame = tk.Frame(self.root, bg=BG)
        frame.pack(padx=10)

        left = tk.Frame(frame, bg=BG)
        left.grid(row=0, column=0, padx=10)
        tk.Label(left, text="Board (click a cell to play)", bg=BG, fg=TEXT,
                 font=("Helvetica", 11, "bold")).pack()
        self.board = tk.Canvas(left, width=5 * CELL, height=5 * CELL,
                               bg=BG, highlightthickness=0)
        self.board.pack(pady=4)
        self.board.bind("<Button-1>", self.on_click)

        right = tk.Frame(frame, bg=BG)
        right.grid(row=0, column=1, padx=10)
        tk.Label(right, text="Letter key", bg=BG, fg=TEXT,
                 font=("Helvetica", 11, "bold")).pack()
        self.key = tk.Canvas(right, width=5 * CELL, height=5 * CELL,
                             bg=BG, highlightthickness=0)
        self.key.pack(pady=4)

    def build_info(self):
        self.status = tk.Label(self.root, text="", bg=BG, fg=TEXT, font=("Helvetica", 12, "bold"))
        self.status.pack(pady=(8, 0))
        self.score_lbl = tk.Label(self.root, text="", bg=BG, fg=TEXT, font=("Helvetica", 11))
        self.score_lbl.pack()
        tk.Label(self.root, text="Gold = hinger cell (+100 bonus if you pick it)",
                 bg=BG, fg=HINGE).pack()
        self.log = tk.Text(self.root, height=8, width=60, bg=DEAD, fg=TEXT,
                           state="disabled", relief="flat")
        self.log.pack(padx=10, pady=8)

    # ---------- game flow ----------
    def new_game(self):
        if self.random_var.get():
            board = random_board(self.density.get(), int(self.max_val.get()))
        else:
            board = [row[:] for row in START_BOARD]
        self.state = State(board)
        self.turn = 0
        self.scores = {"A": 100, "B": 100}
        self.game_over = False
        self.started = False
        self.agents = {"A": None, "B": None}
        self.start_btn.config(state="normal")
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")
        self.draw()
        self.status.config(text="New board ready. Choose players, then press Start Game")

    def start_game(self):
        if self.started or self.game_over:
            return
        self.started = True
        self.start_btn.config(state="disabled")
        for label in "AB":
            self.agents[label] = Agent("A13") if self.kind[label].get() == "Agent" else None
        self.say("Game started")
        self.next_turn()

    def current(self):
        return "A" if self.turn % 2 == 0 else "B"

    def say(self, msg):
        self.log.config(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def next_turn(self):
        if self.game_over:
            return
        if len(self.state.activeCells()) == 0:
            self.finish()
            return
        label = self.current()
        if self.agents[label] is None:
            self.status.config(text=f"Player {label} (Human): click a cell")
        else:
            self.status.config(text=f"Player {label} (Agent) thinking...")
            self.root.after(100, self.agent_move)

    def agent_move(self):
        if not self.started or self.game_over:
            return
        label = self.current()
        agent = self.agents[label]
        if agent is None:
            return
        move = str(agent.next_move(self.state, self.mode.get())).upper()
        self.say(f"{agent.name} ({label}) chooses {move}")
        self.try_move(move, from_agent=True)

    def on_click(self, event):
        label = self.current()
        if not self.started or self.game_over or self.agents[label] is not None:
            return
        col, row = event.x // CELL, event.y // CELL
        if 0 <= row < 5 and 0 <= col < 5:
            self.try_move(letter(row, col))

    def legal(self, move):
        if move == "Z":
            return True
        if len(move) != 1 or not ("A" <= move <= "Y"):
            return False
        r, c = to_pos(move)
        return self.state.grid[r][c] > 0

    def hinger_letters(self):
        _, cells = self.state.numHingers()
        out = set()
        for c in cells:
            if isinstance(c, str):
                out.add(c.upper())
            elif isinstance(c, int):
                out.add(chr(65 + c))
            else:
                out.add(letter(c[0], c[1]))
        return out

    def try_move(self, move, from_agent=False):
        if not self.started or self.game_over:
            return
        label = self.current()
        other = "B" if label == "A" else "A"

        if move == "Z":
            self.say(f"Player {label} declared Z. Player {other} wins.")
            self.end(f"Game over: Player {other} wins (Z)")
            return

        if not self.legal(move):
            self.say(f"Player {label} made an illegal move ({move}). Player {other} wins.")
            self.end(f"Game over: Player {other} wins (illegal move)")
            return

        r, c = to_pos(move)
        cost = sum(1 for nr, nc in self.state.neighbours(r, c)
                   if self.state.isActive(nr, nc))
        bonus = 100 if move in self.hinger_letters() else 0
        self.state = self.state.move(move)
        self.scores[label] += bonus - cost
        if not from_agent:
            self.say(f"Player {label} plays {move} (cost {cost}, bonus {bonus})")
        elif bonus or cost:
            self.say(f"   cost {cost}, bonus {bonus}")

        self.turn += 1
        self.draw()
        self.next_turn()

    def finish(self):
        a, b = self.scores["A"], self.scores["B"]
        if a > b:
            msg = "Game over: Player A wins"
        elif b > a:
            msg = "Game over: Player B wins"
        else:
            msg = "Game over: draw"
        self.say(f"Final scores - A: {a}, B: {b}")
        self.end(msg)

    def end(self, msg):
        self.game_over = True
        self.status.config(text=msg)
        self.draw()

    # ---------- drawing ----------
    def draw(self):
        hinge = self.hinger_letters() if not self.game_over or self.state.activeCells() else set()
        self.board.delete("all")
        self.key.delete("all")
        for r in range(5):
            for c in range(5):
                x0, y0 = c * CELL, r * CELL
                x1, y1 = x0 + CELL - 4, y0 + CELL - 4
                val = self.state.grid[r][c]
                lt = letter(r, c)
                active = val > 0

                fill = DEAD if not active else (HINGE if lt in hinge else LIVE)
                self.board.create_rectangle(x0, y0, x1, y1, fill=fill, outline="")
                if active:
                    self.board.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=str(val),
                                           font=("Helvetica", 24, "bold"), fill="#11111b")
                self.board.create_text(x0 + 10, y0 + 10, text=lt,
                                       font=("Helvetica", 9), fill="#45475a" if not active else "#313244")

                self.key.create_rectangle(x0, y0, x1, y1, fill=DEAD if not active else "#45475a",
                                          outline="")
                self.key.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=lt,
                                     font=("Helvetica", 22, "bold"),
                                     fill="#6c7086" if not active else TEXT)

        self.score_lbl.config(text=f"Score  A: {self.scores['A']}    B: {self.scores['B']}")

def play():
    root = tk.Tk()
    GameUI(root)
    root.mainloop()

def tester():
    play()

if __name__ == "__main__":
    tester()