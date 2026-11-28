import argparse
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils import shuffle
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam, SGD

SEED = 42

ROBOT_CONFIGS = {
    "2R": {
        "files": ["r2_1000_350.csv", "r2_13_350.csv", "r2_42_350.csv"],
        "train_files": ["r2_1000_350.csv", "r2_13_350.csv"],
        "test_file": "r2_42_350.csv",
        "joint_columns": ["j0", "j1"],
        "target_columns": ["ft_x", "ft_y"],
        "link_lengths": [0.1, 0.11],  # From envs/assets/reacher.xml
        "is_3d": False,
        "model_filename": "best_model_r2.keras",
    },
    "3R": {
        "files": ["r3_1000_3500.csv", "r3_13_3500.csv", "r3_42_3500.csv"],
        "train_files": ["r3_1000_3500.csv", "r3_13_3500.csv"],
        "test_file": "r3_42_3500.csv",
        "joint_columns": ["j0", "j1", "j2"],
        "target_columns": ["ft_x", "ft_y"],
        "link_lengths": [0.1, 0.1, 0.11],  # From envs/assets/reacher3.xml
        "is_3d": False,
        "model_filename": "best_model_r3.keras",
    },
    "5R": {
        "files": ["r5_1000_35000.csv", "r5_13_35000.csv", "r5_42_35000.csv"],
        "train_files": ["r5_1000_35000.csv", "r5_13_35000.csv"],
        "test_file": "r5_42_35000.csv",
        "joint_columns": ["j0", "j1", "j2", "j3", "j4"],
        "target_columns": ["ft_x", "ft_y", "ft_z"],
        "link_lengths": [0.045, 0.11, 0.11, 0.115, 0.12],  # From envs/assets/marrtino.xml
        "is_3d": True,
        "model_filename": "best_model_r5.keras",
    },
}

DEFAULT_PARAM_GRID = {
    "hidden_units": [[512, 256], [128, 64, 32], [256, 128, 64]],
    "dropout_rate": [0.0],
    "optimizer": ["adam"],
    "learning_rate": [0.001, 0.01],
    "batch_size": [16, 32],
    "epochs": [100],
}


def set_seeds(seed: int = SEED) -> None:
    tf.random.set_seed(seed)
    np.random.seed(seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def load_and_prepare_data(
    files: list[Path],
    joint_columns: list[str],
    target_columns: list[str],
    normalize: bool = False,
    random_state: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Load, concatenate, shuffle, and optionally standardize CSV datasets."""
    data_frames = []
    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        data_frames.append(pd.read_csv(path, sep=";", header=0))

    combined = pd.concat(data_frames, ignore_index=True)
    combined = shuffle(combined, random_state=random_state)

    X = combined[joint_columns].values.astype(np.float32)
    Y = combined[target_columns].values.astype(np.float32)

    if normalize:
        scaler_x = StandardScaler()
        X = scaler_x.fit_transform(X).astype(np.float32)

    return X, Y


def create_model(
    input_dim: int,
    output_dim: int,
    hidden_units: list[int] = (128, 64),
    dropout_rate: float = 0.0,
    optimizer_type: str = "adam",
    learning_rate: float = 0.001,
) -> Sequential:
    """Create and compile a feedforward neural network for forward kinematics."""
    model = Sequential([Input(shape=(input_dim,))])
    for units in hidden_units:
        model.add(Dense(units, activation="relu"))
        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))
    model.add(Dense(output_dim, activation="linear"))

    if optimizer_type == "adam":
        optimizer = Adam(learning_rate=learning_rate)
    elif optimizer_type == "sgd":
        optimizer = SGD(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")

    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def train_and_evaluate(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    param_grid: dict,
    robot_name: str,
    figures_dir: Path,
    patience: int = 10,
) -> tuple[float, Sequential, dict, list[dict], float, float]:
    """Run grid search over NN hyperparameters and save the best model's loss curve."""
    best_model = None
    best_loss = float("inf")
    best_params = None
    best_history = None
    best_training_time = 0.0
    results = []

    keys = list(param_grid.keys())
    all_combinations = list(itertools.product(*param_grid.values()))
    total_start = time.time()

    for combo in all_combinations:
        param_dict = dict(zip(keys, combo))
        print(f"[{robot_name}] Training NN with {param_dict}")

        model = create_model(
            input_dim=X_train.shape[1],
            output_dim=Y_train.shape[1],
            hidden_units=param_dict["hidden_units"],
            dropout_rate=param_dict["dropout_rate"],
            optimizer_type=param_dict["optimizer"],
            learning_rate=param_dict["learning_rate"],
        )

        callbacks = [EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
        t0 = time.time()
        history = model.fit(
            X_train,
            Y_train,
            validation_data=(X_val, Y_val),
            epochs=param_dict["epochs"],
            batch_size=param_dict["batch_size"],
            verbose=0,
            callbacks=callbacks,
        )
        training_time = time.time() - t0
        val_loss = float(min(history.history["val_loss"]))
        results.append(
            {
                "params": param_dict,
                "val_loss": val_loss,
                "training_time": training_time,
                "epochs_ran": len(history.history["val_loss"]),
            }
        )
        print(f"[{robot_name}]   val_loss={val_loss:.6e}, time={training_time:.2f}s")

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = model
            best_params = param_dict
            best_history = history.history
            best_training_time = training_time

    total_search_time = time.time() - total_start

    if best_history is not None:
        plt.figure(figsize=(8, 6))
        plt.plot(best_history["loss"], label="Train Loss")
        plt.plot(best_history["val_loss"], label="Validation Loss")
        plt.title(f"Best NN Loss Curve ({robot_name}) - {best_params['hidden_units']}, LR={best_params['learning_rate']}")
        plt.xlabel("Epochs")
        plt.ylabel("MSE Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(figures_dir / f"00_NN_loss_{robot_name}.png", dpi=150)
        plt.close()

    return best_loss, best_model, best_params, results, best_training_time, total_search_time


def save_prediction_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    robot_name: str,
    model_label: str,
    figures_dir: Path,
    is_3d: bool = False,
) -> None:
    """Save dimension-wise parity plots, 2D workspace plot, and optional 3D plot."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    output_dim = y_true.shape[1]

    fig, axes = plt.subplots(1, output_dim, figsize=(6 * output_dim, 5))
    if output_dim == 1:
        axes = [axes]
    for i in range(output_dim):
        ax = axes[i]
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.5, s=15)
        lo = min(y_true[:, i].min(), y_pred[:, i].min())
        hi = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=2)
        ax.set_title(f"{model_label} Predictions vs True ({robot_name}) - Dim {i}")
        ax.set_xlabel("True Values")
        ax.set_ylabel("Predicted Values")
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(figures_dir / f"01_{model_label}_{robot_name}.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(y_true[:, 0], y_true[:, 1], label="Ground Truth", alpha=0.5, s=25)
    plt.scatter(y_pred[:, 0], y_pred[:, 1], label="Predictions", alpha=0.5, s=25)
    plt.xlabel("Fingertip X")
    plt.ylabel("Fingertip Y")
    plt.title(f"2D Workspace: GT vs {model_label} ({robot_name})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(figures_dir / f"02_{model_label}_{robot_name}.png", dpi=150)
    plt.close()

    if is_3d:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(y_true[:, 0], y_true[:, 1], y_true[:, 2], alpha=0.4, s=10, label="True values")
        ax.scatter(y_pred[:, 0], y_pred[:, 1], y_pred[:, 2], alpha=0.4, s=10, label="Predicted values")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"3D Workspace: GT vs {model_label} ({robot_name})")
        ax.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / f"03_{model_label}_{robot_name}.png", dpi=150)
        plt.close()


def analytical_jacobian(joint_angles: np.ndarray, robot_type: str, link_lengths: list[float]) -> np.ndarray:
    """Compute the analytical geometric Jacobian for 2R, 3R, or 5R (MARRtino) robots."""
    if robot_type == "2R":
        j0, j1 = joint_angles
        l1, l2 = link_lengths
        return np.array(
            [
                [-l1 * np.sin(j0) - l2 * np.sin(j0 + j1), -l2 * np.sin(j0 + j1)],
                [l1 * np.cos(j0) + l2 * np.cos(j0 + j1), l2 * np.cos(j0 + j1)],
            ]
        )

    if robot_type == "3R":
        j0, j1, j2 = joint_angles
        l1, l2, l3 = link_lengths
        return np.array(
            [
                [
                    -l1 * np.sin(j0) - l2 * np.sin(j0 + j1) - l3 * np.sin(j0 + j1 + j2),
                    -l2 * np.sin(j0 + j1) - l3 * np.sin(j0 + j1 + j2),
                    -l3 * np.sin(j0 + j1 + j2),
                ],
                [
                    l1 * np.cos(j0) + l2 * np.cos(j0 + j1) + l3 * np.cos(j0 + j1 + j2),
                    l2 * np.cos(j0 + j1) + l3 * np.cos(j0 + j1 + j2),
                    l3 * np.cos(j0 + j1 + j2),
                ],
            ]
        )

    if robot_type == "5R":
        j0, j1, j2, j3, j4 = joint_angles
        _, l1, l2, l3, l4 = link_lengths
        a1, a2, a3 = j1, j1 + j2, j1 + j2 + j3
        c0, s0 = np.cos(j0), np.sin(j0)
        c4, s4 = np.cos(j4), np.sin(j4)
        l34 = l3 + l4 * c4
        xl = l1 * np.sin(a1) + l2 * np.sin(a2) + l34 * np.sin(a3)
        yl = -l4 * s4

        dxl_da3 = l34 * np.cos(a3)
        dxl_da2 = l2 * np.cos(a2) + dxl_da3
        dxl_da1 = l1 * np.cos(a1) + dxl_da2
        dxl_dj4 = -l4 * s4 * np.sin(a3)
        dyl_dj4 = -l4 * c4

        dz_da3 = -l34 * np.sin(a3)
        dz_da2 = -l2 * np.sin(a2) + dz_da3
        dz_da1 = -l1 * np.sin(a1) + dz_da2
        dz_dj4 = -l4 * s4 * np.cos(a3)

        return np.array(
            [
                [-s0 * xl - c0 * yl, c0 * dxl_da1, c0 * dxl_da2, c0 * dxl_da3, c0 * dxl_dj4 - s0 * dyl_dj4],
                [c0 * xl - s0 * yl, s0 * dxl_da1, s0 * dxl_da2, s0 * dxl_da3, s0 * dxl_dj4 + c0 * dyl_dj4],
                [0.0, dz_da1, dz_da2, dz_da3, dz_dj4],
            ]
        )

    raise ValueError(f"Unsupported robot type: {robot_type}")


def compute_learned_jacobian(model: Sequential, joint_angles: np.ndarray) -> np.ndarray:
    """Compute the learned Jacobian via TensorFlow automatic differentiation."""
    x = tf.convert_to_tensor(joint_angles, dtype=tf.float32)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        t = tf.reshape(x, shape=(1, -1))
        y = tf.reshape(model(t, training=False), shape=(-1,))
    return tape.jacobian(y, x, experimental_use_pfor=False).numpy()


def compare_jacobians(
    model: Sequential,
    X_test: np.ndarray,
    link_lengths: list[float],
    robot_type: str,
    figures_dir: Path,
    num_samples: int = 5,
) -> float:
    """Compare learned vs. analytical Jacobians on random test samples and save heatmap."""
    rng = np.random.default_rng(SEED)
    n = min(num_samples, len(X_test))
    indices = rng.choice(len(X_test), n, replace=False)
    maes = []

    last_analytical = None
    last_learned = None
    for idx, joint_angles in enumerate(X_test[indices], start=1):
        analytical_jac = analytical_jacobian(joint_angles, robot_type, link_lengths)
        learned_jac = compute_learned_jacobian(model, joint_angles)
        diff = np.abs(analytical_jac - learned_jac)
        maes.append(float(np.mean(diff)))
        last_analytical = analytical_jac
        last_learned = learned_jac
        print(f"[{robot_type}] Sample {idx} angles={np.round(joint_angles, 3)} | Jacobian MAE={maes[-1]:.5f}")

    if last_analytical is not None and last_learned is not None:
        jac_diff = np.abs(last_analytical - last_learned)
        plt.figure(figsize=(15, 4.5))
        plt.subplot(1, 3, 1)
        sns.heatmap(last_learned, annot=True, cmap="viridis", fmt=".3f", cbar=True)
        plt.title(f"Learned Jacobian ({robot_type})")

        plt.subplot(1, 3, 2)
        sns.heatmap(last_analytical, annot=True, cmap="viridis", fmt=".3f", cbar=True)
        plt.title(f"Analytical Jacobian ({robot_type})")

        plt.subplot(1, 3, 3)
        sns.heatmap(jac_diff, annot=True, cmap="coolwarm", fmt=".4f", cbar=True)
        plt.title(f"Abs Difference ({robot_type})")

        plt.tight_layout()
        plt.savefig(figures_dir / f"04_J{robot_type}.png", dpi=150)
        plt.close()

    return float(np.mean(maes))


def sklearn_grid_search(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    model_type: str = "svm",
):
    """Run GridSearchCV for MultiOutput SVR or KNN regression."""
    if model_type == "svm":
        param_grid = {
            "reg__estimator__C": [1.0, 10.0],
            "reg__estimator__epsilon": [0.01, 0.1],
        }
        base_estimator = SVR(kernel="rbf")
    elif model_type == "knn":
        param_grid = {
            "reg__estimator__n_neighbors": [3, 5, 7],
            "reg__estimator__weights": ["uniform", "distance"],
        }
        base_estimator = KNeighborsRegressor()
    else:
        raise ValueError("model_type must be either 'svm' or 'knn'.")

    pipe = Pipeline([("reg", MultiOutputRegressor(base_estimator))])
    gscv = GridSearchCV(pipe, param_grid, scoring="neg_mean_squared_error", cv=3, verbose=0, n_jobs=-1)

    t0 = time.time()
    gscv.fit(X_train, Y_train)
    training_time = time.time() - t0

    best_model = gscv.best_estimator_
    val_pred = best_model.predict(X_val)
    mse = float(mean_squared_error(Y_val, val_pred))
    mae = float(mean_absolute_error(Y_val, val_pred))
    print(f"[{model_type.upper()}] best={gscv.best_params_} | val_mse={mse:.6e} | val_mae={mae:.6f} | time={training_time:.2f}s")
    return best_model, gscv.best_params_, mse, mae, training_time


def run_cross_seed_evaluation(
    robot_name: str,
    cfg: dict,
    data_dir: Path,
    best_nn_params: dict,
    best_svm_params: dict | None,
    best_knn_params: dict | None,
    epochs_override: int | None = None,
    skip_svm: bool = False,
) -> dict:
    """Train on two simulation seeds (1000, 13) and evaluate on an unseen seed (42)."""
    train_paths = [data_dir / f for f in cfg["train_files"]]
    test_path = [data_dir / cfg["test_file"]]

    X_train_full, Y_train_full = load_and_prepare_data(
        train_paths, cfg["joint_columns"], cfg["target_columns"]
    )
    X_test_unseen, Y_test_unseen = load_and_prepare_data(
        test_path, cfg["joint_columns"], cfg["target_columns"]
    )

    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_train_full, Y_train_full, test_size=0.2, random_state=SEED
    )

    epochs = epochs_override if epochs_override is not None else best_nn_params["epochs"]
    nn_model = create_model(
        input_dim=X_tr.shape[1],
        output_dim=Y_tr.shape[1],
        hidden_units=best_nn_params["hidden_units"],
        dropout_rate=best_nn_params["dropout_rate"],
        optimizer_type=best_nn_params["optimizer"],
        learning_rate=best_nn_params["learning_rate"],
    )
    t0 = time.time()
    nn_model.fit(
        X_tr,
        Y_tr,
        validation_data=(X_val, Y_val),
        epochs=epochs,
        batch_size=best_nn_params["batch_size"],
        verbose=0,
        callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
    )
    nn_time = time.time() - t0
    nn_pred = nn_model.predict(X_test_unseen, verbose=0)

    out = {
        "NN": {
            "MSE": float(mean_squared_error(Y_test_unseen, nn_pred)),
            "MAE": float(mean_absolute_error(Y_test_unseen, nn_pred)),
            "Training_Time": nn_time,
        }
    }

    if not skip_svm and best_svm_params is not None:
        svm_model = MultiOutputRegressor(
            SVR(
                kernel="rbf",
                C=best_svm_params["reg__estimator__C"],
                epsilon=best_svm_params["reg__estimator__epsilon"],
            )
        )
        t0 = time.time()
        svm_model.fit(X_tr, Y_tr)
        svm_time = time.time() - t0
        svm_pred = svm_model.predict(X_test_unseen)
        out["SVM"] = {
            "MSE": float(mean_squared_error(Y_test_unseen, svm_pred)),
            "MAE": float(mean_absolute_error(Y_test_unseen, svm_pred)),
            "Training_Time": svm_time,
        }

    if best_knn_params is not None:
        knn_model = MultiOutputRegressor(
            KNeighborsRegressor(
                n_neighbors=best_knn_params["reg__estimator__n_neighbors"],
                weights=best_knn_params["reg__estimator__weights"],
            )
        )
        t0 = time.time()
        knn_model.fit(X_tr, Y_tr)
        knn_time = time.time() - t0
        knn_pred = knn_model.predict(X_test_unseen)
        out["KNN"] = {
            "MSE": float(mean_squared_error(Y_test_unseen, knn_pred)),
            "MAE": float(mean_absolute_error(Y_test_unseen, knn_pred)),
            "Training_Time": knn_time,
        }

    print(f"[{robot_name}] Cross-seed (unseen seed 42) results: {out}")
    return out


def save_comparison_charts(nn_results: dict, svm_knn_results: dict, figures_dir: Path) -> None:
    """Plot MSE, MAE, and Training Time comparisons across robots and models."""
    robots = list(nn_results.keys())
    if not robots:
        return

    metrics = [
        ("MSE", "MSE", "model_comparison_mse.png"),
        ("MAE", "MAE", "model_comparison_mae.png"),
        ("Training_Time", "Training Time (s)", "model_comparison_time.png"),
    ]

    x = np.arange(len(robots))
    width = 0.25

    for key, ylabel, filename in metrics:
        nn_vals = [nn_results[r].get(key, 0.0) for r in robots]
        svm_vals = [svm_knn_results[r].get("SVM", {}).get(key, 0.0) for r in robots]
        knn_vals = [svm_knn_results[r].get("KNN", {}).get(key, 0.0) for r in robots]

        plt.figure(figsize=(9, 5))
        plt.bar(x - width, nn_vals, width, label="NN (best config)")
        plt.bar(x, svm_vals, width, label="SVM (GridSearch)")
        plt.bar(x + width, knn_vals, width, label="KNN (GridSearch)")
        plt.xticks(x, robots)
        plt.ylabel(ylabel)
        plt.title(f"Model Comparison ({ylabel})")
        plt.legend()
        plt.grid(True, axis="y")
        plt.tight_layout()
        plt.savefig(figures_dir / filename, dpi=150)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate forward kinematics models (2R, 3R, 5R).")
    parser.add_argument("--robots", nargs="+", default=["2R", "3R", "5R"], choices=["2R", "3R", "5R"])
    parser.add_argument("--quick", action="store_true", help="Run a fast reduced grid (for smoke testing).")
    parser.add_argument("--skip-svm", action="store_true", help="Skip SVM training (useful on large 5R CPU runs).")
    args = parser.parse_args()

    set_seeds(SEED)

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"
    for d in (models_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.quick:
        param_grid = {
            "hidden_units": [[128, 64]],
            "dropout_rate": [0.0],
            "optimizer": ["adam"],
            "learning_rate": [0.001],
            "batch_size": [32],
            "epochs": [10],
        }
    else:
        param_grid = DEFAULT_PARAM_GRID

    nn_test_results = {}
    svm_knn_results = {}
    cross_seed_results = {}

    for robot_name in args.robots:
        cfg = ROBOT_CONFIGS[robot_name]
        print(f"\n=== Running {robot_name} Robot ===")

        files = [data_dir / f for f in cfg["files"]]
        X, Y = load_and_prepare_data(files, cfg["joint_columns"], cfg["target_columns"])
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=SEED)
        X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=SEED)

        best_loss, best_model, best_params, grid_results, best_time, total_nn_time = train_and_evaluate(
            X_train, Y_train, X_val, Y_val, param_grid, robot_name, figures_dir
        )
        print(f"[{robot_name}] Best NN params={best_params}, val_loss={best_loss:.6e}, best_time={best_time:.2f}s, grid_time={total_nn_time:.2f}s")

        with open(results_dir / f"{robot_name}_results.json", "w") as f:
            json.dump(grid_results, f, indent=2)

        best_model.save(models_dir / cfg["model_filename"])
        Y_pred_nn = best_model.predict(X_test, verbose=0)
        nn_mse = float(mean_squared_error(Y_test, Y_pred_nn))
        nn_mae = float(mean_absolute_error(Y_test, Y_pred_nn))
        print(f"[{robot_name}] NN Test MSE={nn_mse:.6e}, MAE={nn_mae:.6f}")

        save_prediction_plots(Y_test, Y_pred_nn, robot_name, "NN", figures_dir, is_3d=cfg["is_3d"])
        jac_mae = compare_jacobians(best_model, X_test, cfg["link_lengths"], robot_name, figures_dir, num_samples=5)

        nn_test_results[robot_name] = {
            "MSE": nn_mse,
            "MAE": nn_mae,
            "Jacobian_MAE": jac_mae,
            "Best_Params": best_params,
            "Training_Time": best_time,
            "Grid_Search_Time": total_nn_time,
        }

        svm_knn_results[robot_name] = {}
        svm_best_params = None
        if not args.skip_svm:
            svm_model, svm_best_params, _, _, svm_time = sklearn_grid_search(
                X_train, Y_train, X_val, Y_val, model_type="svm"
            )
            Y_pred_svm = svm_model.predict(X_test)
            svm_test_mse = float(mean_squared_error(Y_test, Y_pred_svm))
            svm_test_mae = float(mean_absolute_error(Y_test, Y_pred_svm))
            save_prediction_plots(Y_test, Y_pred_svm, robot_name, "SVM", figures_dir, is_3d=cfg["is_3d"])
            svm_knn_results[robot_name]["SVM"] = {
                "MSE": svm_test_mse,
                "MAE": svm_test_mae,
                "Best_Params": svm_best_params,
                "Training_Time": svm_time,
            }

        knn_model, knn_best_params, _, _, knn_time = sklearn_grid_search(
            X_train, Y_train, X_val, Y_val, model_type="knn"
        )
        Y_pred_knn = knn_model.predict(X_test)
        knn_test_mse = float(mean_squared_error(Y_test, Y_pred_knn))
        knn_test_mae = float(mean_absolute_error(Y_test, Y_pred_knn))
        save_prediction_plots(Y_test, Y_pred_knn, robot_name, "KNN", figures_dir, is_3d=cfg["is_3d"])
        svm_knn_results[robot_name]["KNN"] = {
            "MSE": knn_test_mse,
            "MAE": knn_test_mae,
            "Best_Params": knn_best_params,
            "Training_Time": knn_time,
        }

        cross_seed_results[robot_name] = run_cross_seed_evaluation(
            robot_name,
            cfg,
            data_dir,
            best_params,
            svm_best_params,
            knn_best_params,
            epochs_override=10 if args.quick else None,
            skip_svm=args.skip_svm,
        )

    with open(results_dir / "nn_test_results.json", "w") as f:
        json.dump(nn_test_results, f, indent=2)
    with open(results_dir / "svm_knn_results.json", "w") as f:
        json.dump(svm_knn_results, f, indent=2)
    with open(results_dir / "cross_seed_results.json", "w") as f:
        json.dump(cross_seed_results, f, indent=2)

    save_comparison_charts(nn_test_results, svm_knn_results, figures_dir)
    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()
