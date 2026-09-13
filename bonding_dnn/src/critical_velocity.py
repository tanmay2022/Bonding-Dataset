from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch


def predict_velocity_sweep(
    model,
    x_scaler,
    y_scaler,
    device,
    velocity_min=300,
    velocity_max=1000,
    velocity_step=1,
    particle_temperature=300,
    substrate_temperature=300,
):

    velocities = np.arange(
        velocity_min,
        velocity_max + velocity_step,
        velocity_step,
        dtype=np.float64,
    )

    X = np.column_stack([
        velocities,

        np.full(
            len(velocities),
            particle_temperature,
        ),

        np.full(
            len(velocities),
            substrate_temperature,
        ),
    ])

    X_scaled = x_scaler.transform(
        X
    )

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32,
        device=device,
    )

    model.eval()

    with torch.no_grad():

        prediction_scaled = (
            model(
                X_tensor
            )
            .cpu()
            .numpy()
        )

    prediction = (
        y_scaler.inverse_transform(
            prediction_scaled
        )
    )

    result = pd.DataFrame({

        "Velocity_m_s": velocities,

        "Bonded_Area_um2":
            prediction[:, 0],

        "Debonded_Area_um2":
            prediction[:, 1],

        "NeverBonded_Area_um2":
            prediction[:, 2],
    })

    return result


def estimate_transition(
    result,
):

    velocity = (
        result["Velocity_m_s"]
        .to_numpy()
    )

    bonded = (
        result["Bonded_Area_um2"]
        .to_numpy()
    )

    derivative = np.gradient(
        bonded,
        velocity,
    )

    index = np.argmax(
        derivative
    )

    return {
        "velocity_m_s":
            velocity[index],

        "bonded_area_um2":
            bonded[index],

        "maximum_dA_dV":
            derivative[index],
    }


def save_velocity_results(
    result,
    output_csv,
):

    output_csv = Path(
        output_csv
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_csv,
        index=False,
    )


def plot_velocity_curve(
    result,
    output_path,
    critical_velocity=None,
):

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    velocity = (
        result["Velocity_m_s"]
    )

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        velocity,
        result["Bonded_Area_um2"],
        linewidth=2.5,
        label="Bonded",
    )

    plt.plot(
        velocity,
        result["Debonded_Area_um2"],
        linewidth=2,
        label="De-bonded",
    )

    plt.plot(
        velocity,
        result["NeverBonded_Area_um2"],
        linewidth=2,
        label="Never-bonded",
    )

    if critical_velocity is not None:

        plt.axvline(
            critical_velocity,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Transition ≈ "
                f"{critical_velocity:.0f} m/s"
            ),
        )

    plt.xlabel(
        "Impact velocity (m/s)"
    )

    plt.ylabel(
        "Predicted interface area (μm²)"
    )

    plt.title(
        "ANN prediction of bonding vs impact velocity"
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
