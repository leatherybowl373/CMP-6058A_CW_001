"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

@aim : Deploying the best trained classifier in a human-computer interface to play the Hinger
game using hand pose recognition
@author: B13 (100430639, 100432516, 100463712, and 100463800)
@date:   04/12/2026

"""

from pathlib import Path
import pickle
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
    tester()