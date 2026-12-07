# CMP-6058A Coursework 001

Group B13 project for **CMP-6058A Artificial Intelligence**.

This repository combines an ASL hand-sign recognition pipeline with an implementation of the Hinger board game. The project extracts hand landmarks from photographs, preprocesses them, compares several classifiers, saves trained models, and deploys the best trained model in a graphical Hinger game. Human players can enter moves by clicking the board or by showing ASL hand signs from a webcam or stored image.

## Project overview

The project is organised as a pipeline:

1. The image dataset is processed with MediaPipe to create 21 hand landmarks (x, y, z) for each image in `hand_landmarks.csv`.
2. [data_exploration.py](data_exploration.py) examines the dataset, labels, missing detections, duplicates, and class distribution.
3. [preprocessing.py](preprocessing.py) removes invalid and duplicate samples, normalises hand coordinates, removes outliers, splits the data 70/30, and scales features.
4. [feature_engineering.py](feature_engineering.py) performs optional PCA analysis.
5. [knn.py](knn.py) provides a from-scratch kNN implementation with a scikit-learn-compatible interface.
6. [training_and_optimisation.py](training_and_optimisation.py) cross-validates and tunes kNN, Decision Tree, and MLP classifiers.
7. [a1_state.py](a1_state.py) implements Hinger game states and region calculations.
8. [a2_agent.py](a2_agent.py) implements minimax and alpha-beta search agents.
9. [a3_advGame.py](a3_advGame.py) provides the final human-computer Hinger GUI with webcam and image-based ASL move recognition.

## Repository structure

| Path | Purpose |
| --- | --- |
| `AI_CSW_001/` | Source images, organised by ASL letter and student image number |
| `hand_landmarks.csv` | Generated 63-feature dataset plus image path and derived label |
| `data_exploration.py` | Dataset exploration and class-distribution graph |
| `preprocessing.py` | Cleaning, normalisation, outlier removal, split, and scaling |
| `feature_engineering.py` | PCA experiments and graphs |
| `knn.py` | Custom kNN implementation |
| `training_and_optimisation.py` | Baseline, cross-validation, tuning, retraining, testing, and reporting |
| `a1_state.py` | Hinger state, moves, regions, hingers, and successor states |
| `a2_agent.py` | Hinger evaluation, minimax, and alpha-beta agents |
| `a3_game.py` | Basic Tkinter Hinger GUI |
| `a3_advGame.py` | Final GUI with ASL sign recognition and stored-image/webcam input |
| `models/` | MediaPipe hand model and trained classifier bundles |
| `results/` | Cross-validation and test metric CSV files |
| `figures/` | Training, tuning, comparison, and confusion-matrix graphs |

## Requirements

- Python 3.10 or newer
- A virtual environment is recommended
- Webcam access is optional, but required for live hand-sign moves
- Tkinter must be available in the Python installation

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Dependencies include NumPy, pandas, Matplotlib, scikit-learn, MediaPipe, and OpenCV.

## MediaPipe model setup

The repository may already contain `models/hand_landmarker.task`. If it is missing, download it:

```powershell
curl.exe -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

For the final GUI, the application uses `models/hand_landmarker.task` and `models/mlp.pkl`. Regenerate or retrain the classifier bundle if it is missing or outdated.

## Running the project

Run commands from the repository root.

### 1. Explore the data

```powershell
python data_exploration.py
```

This reports shape, missing samples, duplicates, feature statistics, and letter distribution.

### 2. Check preprocessing

```powershell
python preprocessing.py
```

### 3. Run PCA feature analysis

```powershell
python feature_engineering.py
```

This creates PCA graphs in the repository root:

- `pca_scree.png`
- `pca_2d.png`
- `pca_accuracy.png`

### 4. Train and tune the classifiers

Train all classifiers:

```powershell
python training_and_optimisation.py
```

Train a selected classifier:

```powershell
python training_and_optimisation.py --models knn
python training_and_optimisation.py --models dt
python training_and_optimisation.py --models mlp
```

The training pipeline:

- cleans and normalises the hand landmarks;
- performs a deterministic stratified 70/30 train/test split;
- uses shared stratified five-fold cross-validation;
- compares default and tuned configurations;
- retrains the selected configuration on the full training set;
- evaluates it once on the test set;
- writes trained model bundles and reporting files.

### 5. Test the Hinger state and agent

```powershell
python a1_state.py
python a2_agent.py
python a3_game.py
```

### 6. Run the final ASL-enabled Hinger game

```powershell
python a3_advGame.py
```

The GUI allows Player A and Player B to be set to **Human** or **Agent**, and supports minimax or alpha-beta agent search.

## Hinger rules

- The board is a 5x5 grid.
- Players take turns choosing an active cell, identified by a letter from A to Y.
- Choosing a cell toggles it between active and inactive.
- Hinger (hinge) cells create additional regions and provide a +100 score bonus.
- A move costs 1 point for each active orthogonal or diagonal neighbour.
- Pressing or selecting Z forfeits the game.
- The winner is the player with the highest score when all cells are inactive.
- An illegal move also gives the opponent the win.

## Using hand signs in the game

The advanced GUI can classify ASL letters A-Y. Hinger moves may be entered using:

- **A board click**: select a cell on the 5x5 grid.
- **Stored image**: load a photograph containing one hand sign.
- **Webcam**: capture a live frame and classify the detected hand.

The webcam will only become available if the MediaPipe model and camera are accessible. For reliable recognition, keep the hand clearly visible against a plain background and hold the sign still.

## Generated outputs

Training and optimisation produce:

- `models/dt.pkl`
- `models/knn.pkl`
- `models/mlp.pkl`
- `results/cv_dt.csv`
- `results/cv_knn.csv`
- `results/cv_mlp.csv`
- `results/summary.csv`
- confusion matrices, tuning graphs, and comparison graphs in `figures/`

The existing summary reports MLP as the strongest tuned cross-validation result in the supplied run, with kNN second. MLP is therefore used as the default classifier in `a3_advGame.py`.

## Repository and code conventions

- Python source files must include the group number and student ID in the file header.
- Group: **B13**
- Student IDs: **100430639, 100432516, 100463712, 100463800**
- Generated datasets, models, figures, and CSV reports should be reproducible from the source scripts.
- Do not commit personal virtual-environment folders or temporary Python cache files.

## Troubleshooting

### MediaPipe model not found

Run the model download command above and confirm that this file exists:

```text
models/hand_landmarker.task
```

### No webcam detected

Check that a camera is connected, not being used by another application, and permitted by the operating system.

### Import or package errors

Reinstall dependencies and verify that the virtual environment is active:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Tkinter window does not start

Tkinter is included with many standard Python installations on Windows. If it is unavailable, install or repair a Python distribution that provides Tk/Tcl support.
