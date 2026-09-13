from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


TARGET_NAMES = [
    "Bonded Area",
    "De-bonded Area",
    "Never-Bonded Area",
]


def calculate_metrics(
    y_true,
    y_pred,
):

    rows = []

    for i, name in enumerate(TARGET_NAMES):

        true = y_true[:, i]
        pred = y_pred[:, i]

        mae = mean_absolute_error(
            true,
            pred,
        )

        rmse = np.sqrt(
            mean_squared_error(
                true,
                pred,
            )
        )

        r2 = r2_score(
            true,
            pred,
        )

        rows.append({
            "Target": name,
            "MAE_um2": mae,
            "RMSE_um2": rmse,
            "R2": r2,
        })

    return pd.DataFrame(rows)


def print_metrics(
    metrics,
    dataset_name,
):

    print(
        f"\n{'=' * 70}"
    )

    print(
        f"{dataset_name.upper()} METRICS"
    )

    print(
        f"{'=' * 70}"
    )

    print(
        metrics.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.5f}"
        )
    )


def save_metrics(
    metrics,
    path,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(
        path,
        index=False,
    )


# ============================================================
# Parity plots
# ============================================================

def parity_plots(
    y_true,
    y_pred,
    output_path,
    title_prefix="Test",
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.8),
    )

    for i, name in enumerate(
        TARGET_NAMES
    ):

        ax = axes[i]

        true = y_true[:, i]
        pred = y_pred[:, i]

        ax.scatter(
            true,
            pred,
            s=28,
            alpha=0.70,
            edgecolors="none",
        )

        low = min(
            true.min(),
            pred.min(),
        )

        high = max(
            true.max(),
            pred.max(),
        )

        ax.plot(
            [low, high],
            [low, high],
            "k--",
            linewidth=1.5,
            label="Perfect prediction",
        )

        r2 = r2_score(
            true,
            pred,
        )

        mae = mean_absolute_error(
            true,
            pred,
        )

        ax.text(
            0.05,
            0.92,
            f"$R^2$ = {r2:.3f}\n"
            f"MAE = {mae:.2f} μm²",
            transform=ax.transAxes,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.8,
            ),
        )

        ax.set_xlabel(
            "FEM / True area (μm²)"
        )

        ax.set_ylabel(
            "ANN / Predicted area (μm²)"
        )

        ax.set_title(name)

        ax.grid(
            alpha=0.25
        )

    fig.suptitle(
        f"{title_prefix}: ANN predictions vs FEM results",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Residual plots
# ============================================================

def residual_plots(
    y_true,
    y_pred,
    output_path,
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.8),
    )

    for i, name in enumerate(
        TARGET_NAMES
    ):

        residual = (
            y_pred[:, i]
            - y_true[:, i]
        )

        axes[i].scatter(
            y_true[:, i],
            residual,
            s=25,
            alpha=0.7,
        )

        axes[i].axhline(
            0,
            color="black",
            linestyle="--",
        )

        axes[i].set_xlabel(
            "True area (μm²)"
        )

        axes[i].set_ylabel(
            "Prediction − True (μm²)"
        )

        axes[i].set_title(
            name
        )

        axes[i].grid(
            alpha=0.25
        )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Training curve
# ============================================================

def training_curve(
    history,
    output_path,
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    history = np.asarray(
        history
    )

    epochs = history[:, 0]
    train = history[:, 1]
    validation = history[:, 2]

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        epochs,
        train,
        label="Training",
    )

    plt.plot(
        epochs,
        validation,
        label="Validation",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "MSE loss"
    )

    plt.yscale(
        "log"
    )

    plt.grid(
        alpha=0.25
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# Save predictions
# ============================================================

def save_predictions(
    X,
    y_true,
    y_pred,
    output_path,
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = pd.DataFrame({
        "Velocity": X[:, 0],
        "Particle Temperature": X[:, 1],
        "Substrate Temperature": X[:, 2],

        "Bonded True (um2)": y_true[:, 0],
        "Bonded Predicted (um2)": y_pred[:, 0],

        "Debonded True (um2)": y_true[:, 1],
        "Debonded Predicted (um2)": y_pred[:, 1],

        "NeverBonded True (um2)": y_true[:, 2],
        "NeverBonded Predicted (um2)": y_pred[:, 2],
    })

    data.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# Combined paper-style evaluation
# ============================================================

def evaluate_all(
    model,
    datasets,
    scalers,
    device,
    results_dir,
):

    model.eval()

    x_scaler = scalers["x_scaler"]
    y_scaler = scalers["y_scaler"]

    results_dir = Path(
        results_dir
    )

    predictions_dir = (
        results_dir / "predictions"
    )

    figures_dir = (
        results_dir / "figures"
    )

    metrics_dir = (
        results_dir / "metrics"
    )

    predictions_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_metrics = []

    for name in [
        "train",
        "validation",
        "test",
    ]:

        X = datasets[
            f"X_{name}"
        ]

        y = datasets[
            f"y_{name}"
        ]

        import torch

        X_tensor = torch.tensor(
            X,
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():

            pred_scaled = (
                model(
                    X_tensor
                )
                .cpu()
                .numpy()
            )

        true = y_scaler.inverse_transform(
            y
        )

        pred = y_scaler.inverse_transform(
            pred_scaled
        )

        metrics = calculate_metrics(
            true,
            pred,
        )

        metrics.insert(
            0,
            "Dataset",
            name,
        )

        all_metrics.append(
            metrics
        )

        save_predictions(
            X=x_scaler.inverse_transform(
                X
            ),
            y_true=true,
            y_pred=pred,
            output_path=(
                predictions_dir
                / f"{name}_predictions.csv"
            ),
        )

        parity_plots(
            true,
            pred,
            figures_dir
            / f"{name}_parity.png",
            title_prefix=name.title(),
        )

        residual_plots(
            true,
            pred,
            figures_dir
            / f"{name}_residuals.png",
        )

        print_metrics(
            metrics,
            name,
        )

    combined = pd.concat(
        all_metrics,
        ignore_index=True,
    )

    combined.to_csv(
        metrics_dir / "all_metrics.csv",
        index=False,
    )

    return combined
