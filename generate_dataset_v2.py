from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "temperature", "humidity", "light",
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "temperature_delta", "humidity_delta", "light_delta",
    "motion_magnitude", "enclosure_open", "flatline_score"
]

def mixed_normal(rng, n, low_mean, low_std,
                 high_mean, high_std, high_probability):
    """Select a scenario independently for every sample."""
    use_high = rng.random(n) < high_probability

    low_values = rng.normal(low_mean, low_std, n)
    high_values = rng.normal(high_mean, high_std, n)

    return np.where(use_high, high_values, low_values)


def make_dataset_v2(samples_per_class=2500, seed=42):
    rng = np.random.default_rng(seed)
    n = samples_per_class
    frames = []

    # NORMAL: original distribution retained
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
        "temperature": temp,
        "humidity": humidity,
        "light": light,
        "accel_x": ax,
        "accel_y": ay,
        "accel_z": az,
        "gyro_x": gx,
        "gyro_y": gy,
        "gyro_z": gz,
        "temperature_delta": td,
        "humidity_delta": hd,
        "light_delta": ld,
        "motion_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "enclosure_open": enclosure,
        "flatline_score": flatline,
        "label": 0
    }))

    # TAMPERING: original distribution retained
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
        "temperature": temp,
        "humidity": humidity,
        "light": light,
        "accel_x": ax,
        "accel_y": ay,
        "accel_z": az,
        "gyro_x": gx,
        "gyro_y": gy,
        "gyro_z": gz,
        "temperature_delta": td,
        "humidity_delta": hd,
        "light_delta": ld,
        "motion_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "enclosure_open": enclosure,
        "flatline_score": flatline,
        "label": 1
    }))

    # SPOOFING: per-sample scenario selection
    temp = mixed_normal(rng, n, 27, 4, 64, 5, 0.50)

    humidity = rng.normal(58, 12, n).clip(15, 96)
    light = rng.normal(480, 180, n).clip(5, 1000)

    ax = rng.normal(0, 0.18, n)
    ay = rng.normal(0, 0.18, n)
    az = rng.normal(9.81, 0.2, n)

    gx, gy, gz = (rng.normal(0, 2, n) for _ in range(3))

    td = mixed_normal(rng, n, 0, 0.25, 18, 7, 0.75)
    hd = mixed_normal(rng, n, 0, 1, 13, 5, 0.65)
    ld = mixed_normal(rng, n, 0, 12, 130, 55, 0.65)

    enclosure = np.zeros(n)
    flatline = (
        (rng.random(n) < 0.55).astype(float)
        * rng.uniform(0.75, 1.0, n)
    )

    frames.append(pd.DataFrame({
        "temperature": temp,
        "humidity": humidity,
        "light": light,
        "accel_x": ax,
        "accel_y": ay,
        "accel_z": az,
        "gyro_x": gx,
        "gyro_y": gy,
        "gyro_z": gz,
        "temperature_delta": td,
        "humidity_delta": hd,
        "light_delta": ld,
        "motion_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "enclosure_open": enclosure,
        "flatline_score": flatline,
        "label": 2
    }))

    data = pd.concat(frames, ignore_index=True)
    data = data.sample(frac=1, random_state=seed).reset_index(drop=True)

    return data


def main():
    datasets = [
        ("data_training_v2", "training_dataset_v2.csv", 42),
        ("data_external_v2", "external_validation_dataset_v2.csv", 2027)
    ]

    for folder, filename, seed in datasets:
        output_dir = Path(folder)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = make_dataset_v2(samples_per_class=2500, seed=seed)

        output_path = output_dir / filename
        df.to_csv(output_path, index=False)

        print("\n" + "=" * 60)
        print(f"Dataset: {output_path}")
        print(f"Seed: {seed}")
        print(f"Rows: {len(df)}")
        print("Class counts:")
        print(df["label"].value_counts().sort_index().to_string())

        spoof = df[df["label"] == 2]

        for col in [
            "temperature", "temperature_delta",
            "humidity_delta", "light_delta"
        ]:
            print(f"\n{col}:")
            print("  Mean:", round(spoof[col].mean(), 4))
            print("  Std:", round(spoof[col].std(), 4))

        print("\nScenario proportions:")
        print(
            "  Temperature > 45:",
            round((spoof["temperature"] > 45).mean() * 100, 2), "%"
        )
        print(
            "  Temperature delta > 8:",
            round((spoof["temperature_delta"] > 8).mean() * 100, 2), "%"
        )
        print(
            "  Humidity delta > 6:",
            round((spoof["humidity_delta"] > 6).mean() * 100, 2), "%"
        )
        print(
            "  Light delta > 60:",
            round((spoof["light_delta"] > 60).mean() * 100, 2), "%"
        )

        assert list(df.columns) == FEATURES + ["label"]
        assert len(df) == 7500
        assert df["label"].value_counts().to_dict() == {
            0: 2500, 1: 2500, 2: 2500
        }

    print("\nVersion 2 dataset generation completed.")
    print("Original datasets were not modified.")


if __name__ == "__main__":
    main()
