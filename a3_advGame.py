"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

@aim : Deploying the best trained classifier in a human-computer interface to play the Hinger
game using hand pose recognition
@author: B13 (100430639, 100432516, 100463712, and 100463800)
@date:   04/12/2026

The Tkinter GUI from a3_game.py is built into this file: a human player can
still click a cell, or give a move with a hand sign from the webcam or a
stored image.
"""

from pathlib import Path
import pickle
import random
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any, Dict, Optional, Union

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from preprocessing import normalise_hand

from a1_state import State
from a2_agent import Agent

# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------

# Define the default location of the MediaPipe hand landmark model
HAND_LANDMARKER_MODEL = (
    Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
)
CLASSIFIER_MODEL = Path(__file__).resolve().parent / "models" / "mlp.pkl"
ASL_ALPHABET_CHART = (
    Path(__file__).resolve().parent / "image" / "asl-alphabet-capitals.png"
)
FEATURE_COLUMNS = [
    f"landmark_{i}_{axis}" for i in range(21) for axis in "xyz"
]

# ---------------------------------------------------------------------------
# Hand Landmark Extraction
# ---------------------------------------------------------------------------

def extract_landmarks(
    image: Union[str, Path, np.ndarray],
    model_path: Union[str, Path] = HAND_LANDMARKER_MODEL,
) -> np.ndarray:
    """Return one hand's 21 MediaPipe (x, y, z) landmarks as a 63-value vector.

    ``image`` may be an image filename or an OpenCV BGR frame (for example,
    one captured from a webcam). Coordinates are kept in MediaPipe's original
    format and order to match the columns in ``hand_landmarks.csv``. The
    hand_landmarker.task file must exist at ``model_path``.
    """
    # If a filename or Path is supplied, load the image using OpenCV
    if isinstance(image, (str, Path)):
        frame = cv2.imread(str(image))
        # Raise an error if OpenCV cannot read the image
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {image}")
    # If a NumPy array is supplied, treat it as an OpenCV BGR frame
    elif isinstance(image, np.ndarray):
        frame = image
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Frame must be a three-channel BGR image")
    # Reject unsupported input types
    else:
        raise TypeError("image must be a filename, Path, or OpenCV BGR frame")

    # Ensure MediaPipe hand landmark model exists at the specified path
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe hand model not found at {model_path}"
        )

    # OpenCV loads images in BGR format, whereas MediaPipe expects RGB
    # Convert the colour channels before passing the image to MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Configure the MediaPipe HandLandmarker
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    # Create the hand landmark detection instance
    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
    try:
        result = landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        )
    finally:
        landmarker.close()

    # Return 63 zeros if no hand landmarks were identified
    if not result.hand_landmarks:
        return np.zeros(63, dtype=np.float64)

    return np.asarray(
        [
            coordinate
            for landmark in result.hand_landmarks[0]
            for coordinate in (landmark.x, landmark.y, landmark.z)
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# ASL Classifier
# ---------------------------------------------------------------------------

def load_classifier(
    model_path: Union[str, Path] = CLASSIFIER_MODEL,
) -> Dict[str, Any]:
    """Load the selected classifier bundle and its fitted training scaler."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Classifier model not found at {model_path}")

    with model_path.open("rb") as model_file:
        model_bundle = pickle.load(model_file)

    required_keys = {"model", "scaler"}
    if not isinstance(model_bundle, dict) or not required_keys.issubset(model_bundle):
        raise ValueError(f"Invalid classifier bundle in {model_path}")
    return model_bundle


def classify_landmarks(
    landmarks: np.ndarray,
    model_bundle: Dict[str, Any],
) -> Optional[str]:
    """Apply training preprocessing and predict the hand's ASL letter.

    Returns ``None`` for the all-zero vector used when no hand is detected.
    """
    features = np.asarray(landmarks, dtype=np.float64)
    if features.shape != (len(FEATURE_COLUMNS),):
        raise ValueError(
            f"Expected {len(FEATURE_COLUMNS)} landmark values, got {features.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError("Landmark features must all be finite numbers")
    if not np.any(features):
        return None

    hand = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    normalised_features = normalise_hand(hand).to_numpy()
    scaled_features = model_bundle["scaler"].transform(normalised_features)
    prediction = model_bundle["model"].predict(scaled_features)
    return str(prediction[0])


# ---------------------------------------------------------------------------
# Human move from a hand sign (Task 8)
# ---------------------------------------------------------------------------

def capture_frame(camera_index=0):
    """Show the webcam until RETURN is pressed, then return that frame.

    Returns None if ESC is pressed or the camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Could not open the webcam.")
        return None

    frame = None
    print("Make the sign, then press RETURN to take a snapshot (ESC to cancel).")
    while True:
        ok, current = cap.read()
        if not ok:
            print("Could not read from the webcam.")
            break
        cv2.imshow("Hinger - show your hand sign", current)
        key = cv2.waitKey(1) & 0xFF
        if key == 13:      # RETURN: keep this frame
            frame = current
            break
        if key == 27:      # ESC: cancel
            break

    cap.release()
    cv2.destroyAllWindows()
    return frame


def get_move(model_bundle, source=None):
    """Return the move letter ('A'-'Z') for a hand sign, or None if no hand.

    model_bundle : the classifier loaded once by load_classifier(), so it
                   stays in memory for the whole game loop.
    source       : a filename of a stored test image, or None to take a
                   snapshot from the webcam.
    """
    if source is None:
        image = capture_frame()
        if image is None:
            return None
    else:
        image = source

    landmarks = extract_landmarks(image)                  # MediaPipe -> 63 values
    letter = classify_landmarks(landmarks, model_bundle)  # same preprocessing as training
    if letter is not None:
        letter = letter.upper()
    return letter


# ---------------------------------------------------------------------------
# Game loop (based on play() from the Week 3 lab and a3_game.py)
# ---------------------------------------------------------------------------

def move_cost(state, move):
    """Cost of a move = number of active neighbours of that cell."""
    index = ord(move) - 65
    row, col = index // 5, index % 5
    return sum(1 for r, c in state.neighbours(row, col) if state.isActive(r, c))


def is_legal(state, move):
    """A legal move is a letter A-Y on a cell that still has a counter."""
    if move is None or len(move) != 1 or not "A" <= move <= "Y":
        return False
    index = ord(move) - 65
    return state.isActive(index // 5, index % 5)


def human_move(model_bundle):
    """Ask the human how to give a move, then read it from a hand sign."""
    print("Type an image filename, or press ENTER to use the webcam:")
    answer = input("> ").strip().strip('"')
    source = answer if answer else None
    try:
        move = get_move(model_bundle, source)
    except FileNotFoundError as error:
        print(error)
        return None
    print("Recognised sign:", move)
    return move


def play(state, agentA, agentB, model_bundle, mode="minimax"):
    """Play Hinger. An agent of None means a human who plays with hand signs.

    Returns the winner's name, or None for a draw.
    """
    players = [("Player A", agentA), ("Player B", agentB)]
    scores = {"Player A": 100, "Player B": 100}
    turn = 0

    while state.activeCells():
        name, agent = players[turn % 2]
        other = players[(turn + 1) % 2][0]
        print(f"\n{name}'s turn   (A: {scores['Player A']}  B: {scores['Player B']})")
        print(state)

        if agent is None:
            move = human_move(model_bundle)
        else:
            move = agent.next_move(state, mode)
            print(f"{name} ({agent.name}) plays {move}")

        # Z means the player concedes and loses
        if move == "Z":
            print(f"{name} played Z and concedes. {other} wins.")
            return other

        # An illegal move (or no hand seen) loses the game, as in the Week 3 lab
        if not is_legal(state, move):
            print(f"{name} made an illegal move ({move}). {other} wins.")
            return other

        hingers = state.numHingers()[1]
        bonus = 100 if move in hingers else 0
        cost = move_cost(state, move)
        scores[name] += bonus - cost
        print(f"{name} plays {move}: cost {cost}, bonus {bonus}")

        state = state.move(move)
        turn += 1

    print("\nAll counters removed.")
    print(f"Final scores  A: {scores['Player A']}  B: {scores['Player B']}")
    if scores["Player A"] > scores["Player B"]:
        print("Player A wins.")
        return "Player A"
    if scores["Player B"] > scores["Player A"]:
        print("Player B wins.")
        return "Player B"
    print("Draw.")
    return None


# ---------------------------------------------------------------------------
# GUI for the Hinger game (from a3_game.py)
# ---------------------------------------------------------------------------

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

        # Load the classifier once and keep it in memory for the whole session
        self.classifier = None
        self.classifier_error = None
        try:
            self.classifier = load_classifier()
        except (FileNotFoundError, ValueError, pickle.UnpicklingError) as error:
            self.classifier_error = str(error)

        self.build_controls()
        self.build_boards()
        self.build_info()
        self.new_game()

        if self.classifier_error:
            self.say(f"Hand signs unavailable: {self.classifier_error}")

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

        reference = tk.Frame(frame, bg=BG)
        reference.grid(row=0, column=2, padx=10)
        tk.Label(reference, text="ASL Alphabet Reference", bg=BG, fg=TEXT,
                 font=("Helvetica", 11, "bold")).pack(pady=(0, 4))
        try:
            self.asl_chart_image = tk.PhotoImage(file=str(ASL_ALPHABET_CHART))
            self.asl_chart_image = self.asl_chart_image.subsample(5, 5)
            tk.Label(reference, image=self.asl_chart_image, bg=BG,
                     highlightthickness=0).pack(pady=4)
        except tk.TclError as error:
            tk.Label(reference, text=f"Could not load ASL chart: {error}",
                     bg=BG, fg="#f38ba8").pack(pady=4)

    def build_info(self):
        self.status = tk.Label(self.root, text="", bg=BG, fg=TEXT, font=("Helvetica", 12, "bold"))
        self.status.pack(pady=(8, 0))
        self.score_lbl = tk.Label(self.root, text="", bg=BG, fg=TEXT, font=("Helvetica", 11))
        self.score_lbl.pack()

        # Hand sign controls for a human player (Task 8)
        sign_bar = tk.Frame(self.root, bg=BG)
        sign_bar.pack(pady=(6, 0))
        self.webcam_btn = ttk.Button(sign_bar, text="Play with webcam sign",
                                     command=self.sign_from_webcam)
        self.webcam_btn.grid(row=0, column=0, padx=4)
        self.image_btn = ttk.Button(sign_bar, text="Play with image file",
                                    command=self.sign_from_image)
        self.image_btn.grid(row=0, column=1, padx=4)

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
            self.agents[label] = Agent("B13") if self.kind[label].get() == "Agent" else None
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
            self.status.config(text=f"Player {label} (Human): click a cell or show a hand sign")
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

    # ---------- human move from a hand sign ----------
    def sign_from_webcam(self):
        """Take a snapshot from the webcam (RETURN to capture, ESC to cancel)."""
        self.sign_move(None)

    def sign_from_image(self):
        """Pick a stored image of a hand sign."""
        path = filedialog.askopenfilename(
            title="Choose a hand sign image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if path:
            self.sign_move(path)

    def sign_move(self, source):
        """Read a move from a hand sign and play it for the current human."""
        label = self.current()
        if not self.started or self.game_over or self.agents[label] is not None:
            return
        if self.classifier is None:
            self.say(f"Hand signs unavailable: {self.classifier_error}")
            return

        try:
            move = get_move(self.classifier, source)
        except (FileNotFoundError, ValueError) as error:
            self.say(str(error))
            return

        # No hand seen (or the webcam was cancelled): let the player try again
        if move is None:
            self.say("No hand sign recognised. Try again.")
            return

        self.say(f"Recognised sign: {move}")
        self.try_move(move)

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

        # Z means the player concedes and loses
        if move == "Z":
            self.say(f"Player {label} declared Z. Player {other} wins.")
            self.end(f"Game over: Player {other} wins (Z)")
            return

        # An illegal move loses the game, as in the Week 3 lab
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


def play_gui():
    """Open the Hinger window (the console game loop above is play())."""
    root = tk.Tk()
    GameUI(root)
    root.mainloop()


def tester():
    """Check get_move() on a stored image, then play a short game."""
    classifier = load_classifier()          # loaded once, kept in memory

    test_image = (Path(__file__).resolve().parent
                  / "AI_CSW_001" / "A" / "100430639_A_2.jpg")
    print("get_move on a stored image:", get_move(classifier, test_image),
          "(expected A)")

    # Small board so the minimax agent answers quickly
    board = [
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    play(State(board), None, Agent("B13"), classifier)


# Test the hand landmark extraction function
#if __name__ == '__main__':
#    # Load once and keep the model bundle in memory for inference.
#    classifier = load_classifier()
#    test_image = (
#        Path(__file__).resolve().parent
#        / "AI_CSW_001"
#        / "A"
#        / "100430639_A_2.jpg"
#    )
#    # Extract the hand landmarks from the test image
#    landmarks = extract_landmarks(test_image)
#    if np.count_nonzero(landmarks) == 0:
#        print(f"No hand detected in {test_image}; returned 63 zeros.")
#    else:
#        print(f"Extracted {landmarks.size} values from {test_image}:")
#        print(landmarks)
#        letter = classify_landmarks(landmarks, classifier)
#        print(f"Predicted ASL letter: {letter}")

if __name__ == '__main__':
    play_gui()