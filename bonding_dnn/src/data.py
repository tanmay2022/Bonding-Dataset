from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler


# ============================================================
# Configuration
# ============================================================

SEED = 42

FEATURES = [
    "Velocity",
    "Particle Temperature",
    "Substrate Temperature",
]

TARGETS = [
    "Bonded Area (mm^2)",
    "De-bonded Area (mm^2)",
    "Never Bonded Area (mm^2)",
]


# ============================================================
# Dataset loader
# ============================================================

def load_dataset(csv_path):

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    print(f"Dataset: {csv_path}")
    print(f"Shape: {df.shape}")

    print("\nColumns:")
    for col in df.columns:
        print(f"  {col}")

    if len(df) != 1377:
        print(
            f"\nWARNING: expected 1377 rows, "
            f"found {len(df)}."
        )

    return df


# ============================================================
# Validate columns
# ============================================================

def validate_columns(df):

    required = FEATURES + TARGETS

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(
                f"  - {x}" for x in missing
            )
        )


# ============================================================
# Prepare arrays
# ============================================================

def extract_arrays(df):

    validate_columns(df)

    X = df[FEATURES].to_numpy(
        dtype=np.float64
    )

    y = df[TARGETS].to_numpy(
        dtype=np.float64
    )

    # Convert mm² → μm²
    #
    # 1 mm² = 1,000,000 μm²
    y = y * 1.0e6

    return X, y


# ============================================================
# Train/validation/test split
# ============================================================

def split_indices(
    n_samples,
    seed=SEED
):

    indices = np.arange(n_samples)

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        shuffle=True,
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        shuffle=True,
    )

    return (
        train_idx,
        val_idx,
        test_idx,
    )


# ============================================================
# Prepare complete dataset
# ============================================================

def prepare_data(
    df,
    output_dir="results",
    seed=SEED,
):

    X, y = extract_arrays(df)

    (
        train_idx,
        val_idx,
        test_idx,
    ) = split_indices(
        len(df),
        seed=seed,
    )

    print("\nDataset split:")
    print(f"  Training   : {len(train_idx)}")
    print(f"  Validation : {len(val_idx)}")
    print(f"  Test       : {len(test_idx)}")

    # --------------------------------------------------------
    # Input scaler
    # --------------------------------------------------------

    x_scaler = StandardScaler()

    X_train = x_scaler.fit_transform(
        X[train_idx]
    )

    X_val = x_scaler.transform(
        X[val_idx]
    )

    X_test = x_scaler.transform(
        X[test_idx]
    )

    # --------------------------------------------------------
    # Target scaler
    # --------------------------------------------------------

    y_scaler = MinMaxScaler()

    y_train = y_scaler.fit_transform(
        y[train_idx]
    )

    y_val = y_scaler.transform(
        y[val_idx]
    )

    y_test = y_scaler.transform(
        y[test_idx]
    )

    # --------------------------------------------------------
    # Save reproducibility information
    # --------------------------------------------------------

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        output_dir / "train_indices.npy",
        train_idx,
    )

    np.save(
        output_dir / "validation_indices.npy",
        val_idx,
    )

    np.save(
        output_dir / "test_indices.npy",
        test_idx,
    )

    joblib.dump(
        x_scaler,
        output_dir / "x_scaler.pkl",
    )

    joblib.dump(
        y_scaler,
        output_dir / "y_scaler.pkl",
    )

    return {
        "X": X,
        "y": y,

        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,

        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,

        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,

        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
    }


# ============================================================
# Recover original physical units
# ============================================================

def inverse_transform_targets(
    y_scaled,
    y_scaler,
):

    return y_scaler.inverse_transform(
        y_scaled
    )
