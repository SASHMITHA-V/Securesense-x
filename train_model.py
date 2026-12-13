from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "temperature", "humidity", "light",
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "temperature_delta", "humidity_delta", "light_delta",
    "motion_magnitude", "enclosure_open", "flatline_score"
]
CLASS_NAMES = ["NORMAL", "TAMPERING", "SPOOFING"]
RANDOM_STATE = 42


def make_dataset(samples_per_class=2500, seed=RANDOM_STATE):
    """Create labelled, controlled sensor scenarios for software development.
    This is simulated data, not a substitute for measured hardware data.
    """
    rng = np.random.default_rng(seed)
    frames = []

    # Normal environmental behaviour
    n = samples_per_class
    temp = rng.normal(27, 4.0, n).clip(16, 40)
    humidity = rng.normal(58, 12, n).clip(20, 95)
    light = rng.normal(480, 180, n).clip(15, 1000)
    ax = rng.normal(0, 0.16, n)
    ay = rng.normal(0, 0.16, n)
    az = rng.normal(9.81, 0.18, n)
    gx, gy, gz = (rng.normal(0, 1.8, n) for _ in range(3))
    td = rng.normal(0, 0.22, n)
    hd = rng.normal(0, 0.9, n)
    ld = rng.normal(0, 12, n)
    enclosure = np.zeros(n)
    flatline = rng.uniform(0, 0.08, n)
    frames.append(pd.DataFrame({
        "temperature": temp, "humidity": humidity, "light": light,
        "accel_x": ax, "accel_y": ay, "accel_z": az,
        "gyro_x": gx, "gyro_y": gy, "gyro_z": gz,
        "temperature_delta": td, "humidity_delta": hd, "light_delta": ld,
        "motion_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "enclosure_open": enclosure, "flatline_score": flatline,
        "label": 0
    }))

    # Physical tampering: enclosure opening and/or unusual physical movement
    temp = rng.normal(27, 4.5, n).clip(15, 42)
    humidity = rng.normal(58, 13, n).clip(15, 96)
    light = rng.normal(480, 200, n).clip(5, 1000)
    ax = rng.normal(0, 1.25, n)
    ay = rng.normal(0, 1.25, n)
    az = rng.normal(9.2, 1.25, n)
    gx, gy, gz = (rng.normal(0, 28, n) for _ in range(3))
    td = rng.normal(0, 0.6, n)
    hd = rng.normal(0, 1.8, n)
    ld = rng.normal(0, 35, n)
    enclosure = (rng.random(n) < 0.72).astype(float)
    flatline = rng.uniform(0, 0.12, n)
    frames.append(pd.DataFrame({
        "temperature": temp, "humidity": humidity, "light": light,
        "accel_x": ax, "accel_y": ay, "accel_z": az,
        "gyro_x": gx, "gyro_y": gy, "gyro_z": gz,
        "temperature_delta": td, "humidity_delta": hd, "light_delta": ld,
        "motion_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "enclosure_open": enclosure, "flatline_score": flatline,
        "label": 1
    }))

    # Sensor spoofing: injected jumps, frozen values, replay-like inconsistency.
    temp = rng.choice([rng.normal(27, 4, n), rng.normal(64, 5, n)], axis=0)
    humidity = rng.normal(58, 12, n).clip(15, 96)
    light = rng.normal(480, 180, n).clip(5, 1000)
    ax = rng.normal(0, 0.18, n)
    ay = rng.normal(0, 0.18, n)
    az = rng.normal(9.81, 0.2, n)
    gx, gy, gz = (rng.normal(0, 2, n) for _ in range(3))
    td = rng.choice([rng.normal(0, 0.25, n), rng.normal(18, 7, n)], p=[0.25, 0.75])
    hd = rng.choice([rng.normal(0, 1, n), rng.normal(13, 5, n)], p=[0.35, 0.65])
    ld = rng.choice([rng.normal(0, 12, n), rng.normal(130, 55, n)], p=[0.35, 0.65])
    enclosure = np.zeros(n)
    flatline = (rng.random(n) < 0.55).astype(float) * rng.uniform(0.75, 1.0, n)
    frames.append(pd.DataFrame({
        "temperature": temp, "humidity": humidity, "light": light,
        "accel_x": ax, "accel_y": ay, "accel_z": az,
        "gyro_x": gx, "gyro_y": gy, "gyro_z": gz,
        "temperature_delta": td, "humidity_delta": hd, "light_delta": ld,
        "motion_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "enclosure_open": enclosure, "flatline_score": flatline,
        "label": 2
    }))

    data = pd.concat(frames, ignore_index=True)
    # Shuffle after generation so the classes are not ordered.
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        )
    }


def train():
    df = make_dataset()
    df.to_csv(DATA_DIR / "combined_dataset.csv", index=False)
    X = df[FEATURES].astype(float)
    y = df["label"].astype(int)

    # Same stratified split for both algorithms; no test-set fitting.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    # Proposed context-fused lightweight neural network candidate.
    proposed = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(24, 12),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=450,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=RANDOM_STATE
        ))
    ])

    # Baseline model.
    baseline = RandomForestClassifier(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    proposed.fit(X_train, y_train)
    baseline.fit(X_train, y_train)

    p_pred = proposed.predict(X_test)
    r_pred = baseline.predict(X_test)

    p_metrics = calculate_metrics(y_test, p_pred)
    r_metrics = calculate_metrics(y_test, r_pred)

    joblib.dump(proposed, MODEL_DIR / "proposed_mlp.joblib")
    joblib.dump(baseline, MODEL_DIR / "random_forest.joblib")

    metrics = {
        "features": FEATURES,
        "class_names": CLASS_NAMES,
        "test_samples": int(len(y_test)),
        "random_state": RANDOM_STATE,
        "proposed": p_metrics,
        "random_forest": r_metrics,
        "note": "Metrics are from the generated simulated dataset. Validate again with real sensor recordings."
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Training completed.")
    print(f"Proposed MLP accuracy: {p_metrics['accuracy']:.4f}")
    print(f"Random Forest accuracy: {r_metrics['accuracy']:.4f}")
    print(f"Test samples: {len(y_test)}")
    print(f"Saved models and metrics in: {MODEL_DIR}")


if __name__ == "__main__":
    train()
