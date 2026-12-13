from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "combined_dataset.csv"
OUTPUT_DIR = ROOT / "results_mlp_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
MAX_ITER = 500

FEATURES = [
    "temperature", "humidity", "light",
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "temperature_delta", "humidity_delta", "light_delta",
    "motion_magnitude", "enclosure_open", "flatline_score",
]
LABEL = "label"

# Preserve the original MLP as the reference configuration.
CONFIGURATIONS = [
    {"name": "Original MLP", "hidden_layer_sizes": (24, 12),
     "activation": "relu", "alpha": 0.001, "learning_rate_init": 0.001},
    {"name": "MLP 32-16", "hidden_layer_sizes": (32, 16),
     "activation": "relu", "alpha": 0.001, "learning_rate_init": 0.001},
    {"name": "MLP 64-32", "hidden_layer_sizes": (64, 32),
     "activation": "relu", "alpha": 0.001, "learning_rate_init": 0.001},
    {"name": "MLP 64-32-16", "hidden_layer_sizes": (64, 32, 16),
     "activation": "relu", "alpha": 0.001, "learning_rate_init": 0.001},
    {"name": "MLP 32-16 tanh", "hidden_layer_sizes": (32, 16),
     "activation": "tanh", "alpha": 0.001, "learning_rate_init": 0.001},
    {"name": "MLP 64-32 tanh", "hidden_layer_sizes": (64, 32),
     "activation": "tanh", "alpha": 0.001, "learning_rate_init": 0.001},
    {"name": "MLP 32-16 alpha 0.0001", "hidden_layer_sizes": (32, 16),
     "activation": "relu", "alpha": 0.0001, "learning_rate_init": 0.001},
    {"name": "MLP 32-16 alpha 0.01", "hidden_layer_sizes": (32, 16),
     "activation": "relu", "alpha": 0.01, "learning_rate_init": 0.001},
    {"name": "MLP 32-16 learning rate 0.0005", "hidden_layer_sizes": (32, 16),
     "activation": "relu", "alpha": 0.001, "learning_rate_init": 0.0005},
]

def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the deterministic context and adaptive-trust features."""
    x = frame[FEATURES].copy()

    environmental_change_index = (
        x["temperature_delta"].abs() / 5
        + x["humidity_delta"].abs() / 10
        + x["light_delta"].abs() / 100
    ) / 3
    motion_deviation = (x["motion_magnitude"] - 9.81).abs()
    sensor_integrity_risk = x["flatline_score"].clip(0, 1)
    physical_access_indicator = x["enclosure_open"].clip(0, 1)

    temperature_trust = np.exp(-x["temperature_delta"].abs() / 5)
    humidity_trust = np.exp(-x["humidity_delta"].abs() / 10)
    light_trust = np.exp(-x["light_delta"].abs() / 100)
    motion_trust = np.exp(-motion_deviation / 2)
    integrity_trust = 1 - x["flatline_score"].clip(0, 1)
    enclosure_trust = 1 - 0.5 * x["enclosure_open"].clip(0, 1)

    x["environmental_change_index"] = environmental_change_index
    x["motion_deviation"] = motion_deviation
    x["sensor_integrity_risk"] = sensor_integrity_risk
    x["physical_access_indicator"] = physical_access_indicator

    x["temperature_trust"] = temperature_trust
    x["humidity_trust"] = humidity_trust
    x["light_trust"] = light_trust
    x["motion_trust"] = motion_trust
    x["integrity_trust"] = integrity_trust
    x["enclosure_trust"] = enclosure_trust

    x["trusted_temperature"] = x["temperature"] * temperature_trust
    x["trusted_humidity"] = x["humidity"] * humidity_trust
    x["trusted_light"] = x["light"] * light_trust

    for axis in ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]:
        x[f"trusted_{axis}"] = x[axis] * motion_trust

    return x.replace([np.inf, -np.inf], np.nan)

def false_alarm_and_miss_rates(y_true, y_pred):
    # Label 0 = NORMAL; labels 1 and 2 = attack classes.
    normal_mask = np.asarray(y_true) == 0
    attack_mask = np.asarray(y_true) != 0
    false_alarms = np.sum((np.asarray(y_pred) != 0) & normal_mask)
    missed_attacks = np.sum((np.asarray(y_pred) == 0) & attack_mask)
    far = false_alarms / normal_mask.sum() if normal_mask.sum() else 0.0
    miss = missed_attacks / attack_mask.sum() if attack_mask.sum() else 0.0
    return float(far), float(miss)

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [LABEL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Missing values detected in required columns. Resolve them before CV.")

    X = make_features(df)
    y = df[LABEL].astype(int)

    if X.isna().any().any():
        raise ValueError("Feature engineering produced missing values.")

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X, y))

    print("=" * 62)
    print("SECURESENSE-X: MLP HYPERPARAMETER COMPARISON")
    print("=" * 62)
    print(f"Dataset: {len(df)} rows")
    print(f"Features used: {X.shape[1]}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"Folds: {N_SPLITS} (each validation fold has {len(df) // N_SPLITS} rows)")
    print("Random Forest: untouched")
    print("Original dataset: read-only")
    print()

    fold_rows = []
    summary_rows = []
    total_start = time.perf_counter()

    for config_index, config in enumerate(CONFIGURATIONS, start=1):
        print(f"[{config_index}/{len(CONFIGURATIONS)}] {config['name']}")
        config_start = time.perf_counter()
        all_y_true = []
        all_y_pred = []
        fold_metrics = []

        for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(
                    hidden_layer_sizes=config["hidden_layer_sizes"],
                    activation=config["activation"],
                    solver="adam",
                    alpha=config["alpha"],
                    learning_rate_init=config["learning_rate_init"],
                    max_iter=MAX_ITER,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=25,
                    random_state=RANDOM_STATE + fold_number,
                )),
            ])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                model.fit(X.iloc[train_idx], y.iloc[train_idx])

            predictions = model.predict(X.iloc[valid_idx])
            actual = y.iloc[valid_idx].to_numpy()
            far, miss = false_alarm_and_miss_rates(actual, predictions)

            metrics = {
                "accuracy": accuracy_score(actual, predictions),
                "precision_macro": precision_score(actual, predictions, average="macro", zero_division=0),
                "recall_macro": recall_score(actual, predictions, average="macro", zero_division=0),
                "f1_macro": f1_score(actual, predictions, average="macro", zero_division=0),
                "false_alarm_rate": far,
                "attack_miss_rate": miss,
            }
            fold_metrics.append(metrics)
            all_y_true.extend(actual.tolist())
            all_y_pred.extend(predictions.tolist())

            fold_rows.append({
                "configuration": config["name"],
                "fold": fold_number,
                **metrics,
                "training_iterations": int(model.named_steps["mlp"].n_iter_),
            })

        fold_df = pd.DataFrame(fold_metrics)
        pooled_far, pooled_miss = false_alarm_and_miss_rates(all_y_true, all_y_pred)
        elapsed = time.perf_counter() - config_start

        summary = {
            "configuration": config["name"],
            "hidden_layer_sizes": str(config["hidden_layer_sizes"]),
            "activation": config["activation"],
            "alpha": config["alpha"],
            "learning_rate_init": config["learning_rate_init"],
        }
        for metric in fold_df.columns:
            summary[f"{metric}_mean"] = float(fold_df[metric].mean())
            summary[f"{metric}_std"] = float(fold_df[metric].std(ddof=1))
        summary["pooled_accuracy"] = float(accuracy_score(all_y_true, all_y_pred))
        summary["pooled_macro_f1"] = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))
        summary["pooled_false_alarm_rate"] = pooled_far
        summary["pooled_attack_miss_rate"] = pooled_miss
        summary["elapsed_seconds"] = elapsed
        summary_rows.append(summary)

        print(
            f"  Mean accuracy: {summary['accuracy_mean'] * 100:.4f}% | "
            f"Mean macro F1: {summary['f1_macro_mean'] * 100:.4f}% | "
            f"Mean attack miss: {summary['attack_miss_rate_mean'] * 100:.4f}%"
        )

    fold_results = pd.DataFrame(fold_rows)
    summary_results = pd.DataFrame(summary_rows)
    summary_results = summary_results.sort_values(
        by=["f1_macro_mean", "attack_miss_rate_mean", "accuracy_mean"],
        ascending=[False, True, False],
    ).reset_index(drop=True)

    fold_results.to_csv(OUTPUT_DIR / "optimization_fold_results.csv", index=False)
    summary_results.to_csv(OUTPUT_DIR / "optimization_summary.csv", index=False)

    best = summary_results.iloc[0].to_dict()
    report = {
        "dataset_rows": int(len(df)),
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "folds": N_SPLITS,
        "configurations_tested": len(CONFIGURATIONS),
        "selection_rule": "Highest mean macro F1; ties prefer lower mean attack miss rate, then higher mean accuracy.",
        "best_configuration": best,
        "warning": (
            "The same cross-validation folds were used to compare and select configurations. "
            "The selected score is a model-selection estimate and may be optimistic. "
            "Independent external validation on newly collected data is still required."
        ),
        "hardware_validation": "Not performed; no physical ESP32/sensor validation is included.",
        "energy_measurement": "Not performed.",
        "random_forest": "Not modified or evaluated by this script.",
    }
    with open(OUTPUT_DIR / "optimization_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 62)
    print("OPTIMIZATION COMPARISON COMPLETED")
    print("=" * 62)
    print("\nTop configurations:")
    display_cols = [
        "configuration", "accuracy_mean", "accuracy_std",
        "f1_macro_mean", "f1_macro_std", "attack_miss_rate_mean",
        "false_alarm_rate_mean",
    ]
    print(summary_results[display_cols].head(10).to_string(index=False))
    print("\nBest configuration:", best["configuration"])
    print(f"Total elapsed time: {total_elapsed:.1f} seconds")
    print(f"Results saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
