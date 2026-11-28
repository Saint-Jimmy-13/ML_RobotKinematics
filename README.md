# Robot Forward Kinematics with Machine Learning

Data-driven learning of **Forward Kinematics (FK)** and **Jacobian approximation** for three MuJoCo-simulated robotic manipulators (**2R**, **3R**, and **5R MARRtino arm**) comparing Feedforward Neural Networks (**NN**), Support Vector Regression (**SVR**), and k-Nearest Neighbors (**KNN**).

---

## Overview

- **Robots & Environments (`envs/`):**
  - **2R (`Reacher-v6`):** 2-DOF planar arm (`envs/assets/reacher.xml`, link lengths `[0.10, 0.11] m`) predicting 2D fingertip position `(ft_x, ft_y)`.
  - **3R (`Reacher3-v6`):** 3-DOF planar arm (`envs/assets/reacher3.xml`, link lengths `[0.10, 0.10, 0.11] m`) predicting 2D fingertip position `(ft_x, ft_y)`.
  - **5R (`MARRtinoArm`):** 5-DOF 3D arm (`envs/assets/marrtino.xml`) predicting 3D fingertip position `(ft_x, ft_y, ft_z)`.
- **Models & Tuning (`robot_kinematics.py`, `notebooks/robot_kinematics.ipynb`):**
  - **Neural Networks (TensorFlow/Keras):** Grid search over hidden layer widths (`[512, 256]`, `[128, 64, 32]`, `[256, 128, 64]`), learning rates (`0.001`, `0.01`), and batch sizes (`16`, `32`) with Adam and `EarlyStopping` (`patience=10`).
  - **SVR (RBF kernel) & KNN:** Tuned with 3-fold `GridSearchCV` via `MultiOutputRegressor`.
- **Jacobian Validation:** Compares TensorFlow automatic-differentiation Jacobians against exact analytical Jacobians for **2R, 3R, and 5R**.
- **Evaluation Protocols:**
  1. **Random split:** Combined & shuffled logs across seeds `1000`, `13`, `42` (64% train / 16% validation / 20% test).
  2. **Cross-seed generalization:** Trained on seeds `1000` and `13`, evaluated on unseen simulation seed `42`.

---

## Repository Structure

```text
.
├── Dockerfile                   # Standalone Python 3.11 + CUDA/MuJoCo image
├── README.md
├── requirements.txt             # Python dependencies (including tensorflow[and-cuda])
├── run.py                       # MuJoCo simulation & CSV trajectory logger
├── robot_kinematics.py          # Training, grid search, Jacobian check, cross-seed eval
├── envs/                        # Gymnasium MuJoCo environments and XML models
│   ├── __init__.py
│   ├── marrtino_arm.py
│   ├── reacher3_v6.py
│   ├── reacher_v6.py
│   └── assets/
├── data/                        # Generated CSV logs (3 seeds per robot)
├── models/                      # Saved best Keras models (.keras)
├── results/                     # JSON metrics & grid search logs
├── figures/                     # Parity, workspace, Jacobian, and comparison plots
├── notebooks/
│   └── robot_kinematics.ipynb   # Executed Jupyter notebook
└── report/
    └── Robot_Kinematics_Report.pdf
```

---

## Setup & Usage

### Option 1: Docker (Recommended, GPU-ready)

Build the standalone Docker image:

```bash
docker build -t robot-kinematics:latest .
```

Run the full ML pipeline (with NVIDIA GPU support):

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/workspace \
  robot-kinematics:latest python robot_kinematics.py
```

Or execute the notebook headlessly:

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/workspace \
  robot-kinematics:latest \
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/robot_kinematics.ipynb
```

For CPU-only execution, omit `--gpus all`. Useful CLI flags on `robot_kinematics.py`:

```bash
python robot_kinematics.py --robots 2R 3R   # Run a subset of robots
python robot_kinematics.py --quick          # Fast smoke test (1 NN config, 10 epochs)
python robot_kinematics.py --skip-svm       # Skip SVR GridSearchCV
```

### Option 2: Local Python Environment (Python 3.10–3.12)

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python robot_kinematics.py
```

### Generating Simulation Data (`run.py`)

```bash
python run.py -env r2 -seed 1000 -steps 350 --log > data/r2_1000_350.csv
python run.py -env r3 -seed 1000 -steps 3500 --log > data/r3_1000_3500.csv
python run.py -env r5 -seed 1000 -steps 35000 --log > data/r5_1000_35000.csv
```

Pass `--render` to open the interactive MuJoCo viewer (press `ESC` or `Ctrl-C` to exit).

---

## Verified Results

Results from executing [notebooks/robot_kinematics.ipynb](notebooks/robot_kinematics.ipynb) in Docker (`RTX 2060` GPU for TensorFlow, 12-core CPU for `scikit-learn`):

### Random Split Test Performance

| Robot | Model | Test MSE | Test MAE | Jacobian MAE | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2R** | NN (`[256, 128, 64]`, lr `0.01`, bs `32`) | `3.81e-5` | `0.00430` | `0.01725` | `4.53` (grid: `74.50`) |
| **2R** | SVM (`C=10.0`, `eps=0.01`) | `5.08e-5` | `0.00628` | — | `2.67` |
| **2R** | KNN (`k=5`, `distance`) | `1.19e-4` | `0.00705` | — | `0.06` |
| **3R** | NN (`[256, 128, 64]`, lr `0.001`, bs `32`) | `1.40e-5` | `0.00286` | `0.01240` | `25.90` (grid: `220.36`) |
| **3R** | SVM (`C=10.0`, `eps=0.01`) | `3.57e-5` | `0.00524` | — | `1.60` |
| **3R** | KNN (`k=7`, `distance`) | `1.31e-4` | `0.00806` | — | `0.08` |
| **5R** | NN (`[256, 128, 64]`, lr `0.001`, bs `32`) | `2.43e-5` | `0.00388` | `0.00970` | `94.38` (grid: `1611.25`) |
| **5R** | SVM (`C=10.0`, `eps=0.01`) | `1.71e-5` | `0.00337` | — | `585.86` |
| **5R** | KNN (`k=7`, `distance`) | `3.34e-4` | `0.01338` | — | `6.22` |

### Cross-Seed Generalization (Train: seeds `1000` + `13`, Test: unseen seed `42`)

| Robot | NN MSE | SVM MSE | KNN MSE |
| :--- | :---: | :---: | :---: |
| **2R** | `8.79e-5` | `4.71e-5` | `3.59e-4` |
| **3R** | `3.07e-5` | `3.85e-5` | `2.80e-4` |
| **5R** | `2.70e-5` | `1.85e-5` | `6.17e-4` |

*(The report in [report/Robot_Kinematics_Report.pdf](report/Robot_Kinematics_Report.pdf) is synchronized with the verified metrics and figures above.)*

---

## License & Third-Party Notices

- **Original code, notebook, report, and artifacts:** Licensed under the [MIT License](LICENSE) (`Copyright (c) 2024-2026 Christian Pizzuti`).
- **Simulation environments (`envs/`, base `run.py`):** Adapted from the Sapienza University of Rome Machine Learning course starter templates and Farama Gymnasium's `Reacher` (`__credits__ = ["Kallinteris-Andreas"]`, MIT License). Upstream starter files that did not specify an open-source license retain their original copyright and are not relicensed under MIT; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
